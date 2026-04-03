// =============================================
// ASL Translator — ESP32-S3 FINAL (U8G2 VERSION)
// =============================================

#include "esp_camera.h"
#include <WiFi.h>
#include <HTTPClient.h>
#include "driver/i2s.h"
#include <Wire.h>
#include <U8g2lib.h>

// ---- WiFi ----
const char* ssid = "MANTHAN";
const char* password = "12345678";
const char* serverIP = "10.88.154.62";
const int serverPort = 5000;

// ---- CAMERA (DO NOT CHANGE) ----
#define PWDN_GPIO_NUM  -1
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM  15
#define SIOD_GPIO_NUM  4
#define SIOC_GPIO_NUM  5
#define Y2_GPIO_NUM    11
#define Y3_GPIO_NUM    9
#define Y4_GPIO_NUM    8
#define Y5_GPIO_NUM    10
#define Y6_GPIO_NUM    12
#define Y7_GPIO_NUM    18
#define Y8_GPIO_NUM    17
#define Y9_GPIO_NUM    16
#define VSYNC_GPIO_NUM 6
#define HREF_GPIO_NUM  7
#define PCLK_GPIO_NUM  13

// ---- I2S ----
#define I2S_BCLK 41
#define I2S_LRC  42
#define I2S_DOUT 2

// ---- BUTTONS ----
#define BTN_CONFIRM 38
#define BTN_SKIP    39
#define BTN_CYCLE   40
#define BTN_PLAY    47

// ---- LED ----
#define LED_PIN 48

// ---- OLED ----
U8G2_SSD1306_128X64_NONAME_F_HW_I2C u8g2(U8G2_R0, U8X8_PIN_NONE);

// ---- SENTENCES ----
const char* SENTENCES[] = {
  "I need water",
  "I am hungry",
  "I am sick",
  "Please help me",
  "Thank you"
};

int currentIndex = 0;
bool oledMode = false;
String currentPrediction = "";

// =============================================
// SETUP I2S
// =============================================
void setupI2S() {
  i2s_config_t cfg = {
    .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_TX),
    .sample_rate = 22050,
    .bits_per_sample = I2S_BITS_PER_SAMPLE_16BIT,
    .channel_format = I2S_CHANNEL_FMT_ONLY_LEFT,
    .communication_format = I2S_COMM_FORMAT_STAND_I2S,
    .dma_buf_count = 8,
    .dma_buf_len = 512,
    .tx_desc_auto_clear = true
  };

  i2s_pin_config_t pins = {
    .bck_io_num = I2S_BCLK,
    .ws_io_num = I2S_LRC,
    .data_out_num = I2S_DOUT
  };

  i2s_driver_install(I2S_NUM_0, &cfg, 0, NULL);
  i2s_set_pin(I2S_NUM_0, &pins);
}

// =============================================
// PLAY AUDIO
// =============================================
void playWav(uint8_t* data, size_t len) {
  if (len < 44) return;
  size_t written;
  i2s_write(I2S_NUM_0, data + 44, len - 44, &written, portMAX_DELAY);
}

// =============================================
// OLED
// =============================================
void setupOLED() {
  Wire.begin(35, 36);
  u8g2.begin();

  u8g2.clearBuffer();
  u8g2.setFont(u8g2_font_6x10_tf);
  u8g2.drawStr(0, 10, "ASL Translator");
  u8g2.sendBuffer();
}

void updateOLED() {
  u8g2.clearBuffer();
  u8g2.setFont(u8g2_font_6x10_tf);

  if (oledMode) {
    u8g2.drawStr(0, 10, "Sentence Mode");
    u8g2.drawStr(0, 30, SENTENCES[currentIndex]);
  } else {
    u8g2.drawStr(0, 10, "Sign Mode");
    u8g2.drawStr(0, 30, currentPrediction.c_str());
  }

  u8g2.sendBuffer();
}

// =============================================
// CAMERA
// =============================================
void setupCamera() {
  camera_config_t config;

  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;

  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;

  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;

  config.pin_sscb_sda = SIOD_GPIO_NUM;
  config.pin_sscb_scl = SIOC_GPIO_NUM;

  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;

  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;
  config.frame_size = FRAMESIZE_QVGA;
  config.jpeg_quality = 6;
  config.fb_count = 2;

  esp_camera_init(&config);
}

// =============================================
// WIFI
// =============================================
void setupWiFi() {
  WiFi.begin(ssid, password);
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
  }
}

// =============================================
// SEND FRAME
// =============================================
void sendFrame() {
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) return;

  HTTPClient http;
  String url = "http://" + String(serverIP) + ":5000/predict";

  http.begin(url);
  http.POST(fb->buf, fb->len);

  if (http.getSize() > 0) {
    int len = http.getSize();
    uint8_t* buf = (uint8_t*)malloc(len);
    http.getStream().readBytes(buf, len);
    playWav(buf, len);
    free(buf);
  }

  http.end();
  esp_camera_fb_return(fb);
}

// =============================================
// BUTTONS
// =============================================
void handleButtons() {
  if (digitalRead(BTN_CONFIRM) == LOW) {
    HTTPClient http;
    http.begin("http://" + String(serverIP) + ":5000/confirm");
    http.POST("");
    http.end();
  }

  if (digitalRead(BTN_SKIP) == LOW) {
    HTTPClient http;
    http.begin("http://" + String(serverIP) + ":5000/skip");
    http.POST("");
    http.end();
  }

  if (digitalRead(BTN_CYCLE) == LOW) {
    oledMode = true;
    currentIndex = (currentIndex + 1) % 5;
    updateOLED();
    delay(200);
  }

  if (digitalRead(BTN_PLAY) == LOW) {
    HTTPClient http;
    http.begin("http://" + String(serverIP) + ":5000/play_predefined?id=" + String(currentIndex));
    http.GET();

    int len = http.getSize();
    uint8_t* buf = (uint8_t*)malloc(len);
    http.getStream().readBytes(buf, len);
    playWav(buf, len);
    free(buf);
    http.end();
  }
}

// =============================================
// SETUP
// =============================================
void setup() {
  Serial.begin(115200);

  pinMode(BTN_CONFIRM, INPUT_PULLUP);
  pinMode(BTN_SKIP, INPUT_PULLUP);
  pinMode(BTN_CYCLE, INPUT_PULLUP);
  pinMode(BTN_PLAY, INPUT_PULLUP);
  pinMode(LED_PIN, OUTPUT);

  setupOLED();
  setupWiFi();
  setupCamera();
  setupI2S();
}

// =============================================
// LOOP
// =============================================
void loop() {
  handleButtons();
  digitalWrite(LED_PIN, HIGH);

  sendFrame();

  delay(10);
}