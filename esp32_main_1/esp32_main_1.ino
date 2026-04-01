#include "esp_camera.h"
#include <WiFi.h>
#include <HTTPClient.h>
#include "driver/i2s.h"

// ---- WiFi & Server ----
const char* ssid       = "motoedgemanthan";
const char* password   = "1234567890";
const char* serverIP   = "10.88.154.62";
const int   serverPort = 5000;

// ---- Camera pins (ESP32-S3-EYE OV3660) ----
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

// ---- I2S pins (MAX98357A) ----
#define I2S_BCLK  41
#define I2S_LRC   42
#define I2S_DOUT  2

// =============================================
// I2S SETUP
// =============================================
void setupI2S() {
  i2s_config_t cfg = {
    .mode                 = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_TX),
    .sample_rate          = 22050,
    .bits_per_sample      = I2S_BITS_PER_SAMPLE_16BIT,
    .channel_format       = I2S_CHANNEL_FMT_ONLY_LEFT,
    .communication_format = I2S_COMM_FORMAT_STAND_I2S,
    .intr_alloc_flags     = ESP_INTR_FLAG_LEVEL1,
    .dma_buf_count        = 8,
    .dma_buf_len          = 512,
    .use_apll             = false,
    .tx_desc_auto_clear   = true
  };

  i2s_pin_config_t pins = {
    .bck_io_num   = I2S_BCLK,
    .ws_io_num    = I2S_LRC,
    .data_out_num = I2S_DOUT,
    .data_in_num  = I2S_PIN_NO_CHANGE
  };

  i2s_driver_install(I2S_NUM_0, &cfg, 0, NULL);
  i2s_set_pin(I2S_NUM_0, &pins);

  Serial.println("I2S ready.");
}

void playWav(uint8_t* data, size_t len) {
  if (len < 44) return;
  size_t written = 0;
  i2s_write(I2S_NUM_0, data + 44, len - 44, &written, portMAX_DELAY);
}

// =============================================
// CAMERA SETUP (OPTIMIZED)
// =============================================
void setupCamera() {
  camera_config_t config;

  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;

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

  config.pin_pwdn  = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;

  // 🔥 QUALITY SETTINGS
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;

  config.frame_size   = FRAMESIZE_QVGA;  // 320x240
  config.jpeg_quality = 6;               // 🔥 sharper image
  config.fb_count     = 3;               // smoother stream
  config.fb_location  = CAMERA_FB_IN_PSRAM; // use PSRAM

  esp_err_t err = esp_camera_init(&config);

  if (err != ESP_OK) {
    Serial.printf("Camera init FAILED: 0x%x\n", err);
    return;
  }

  Serial.println("Camera ready.");

  // =========================================
  // SENSOR TUNING (CRUCIAL FOR QUALITY)
  // =========================================
  sensor_t * s = esp_camera_sensor_get();

  s->set_brightness(s, 1);
  s->set_contrast(s, 1);
  s->set_saturation(s, 1);

  s->set_sharpness(s, 2);   // 🔥 biggest visual improvement
  s->set_denoise(s, 0);

  s->set_gain_ctrl(s, 1);
  s->set_exposure_ctrl(s, 1);
  s->set_whitebal(s, 1);
}

// =============================================
// SEND FRAME
// =============================================
HTTPClient http; // Global to keep socket open!
bool http_initialized = false;

void sendFrame(camera_fb_t* fb) {
  if (!http_initialized) {
    String url = "http://" + String(serverIP) + ":" + String(serverPort) + "/predict";
    http.begin(url);
    http.setReuse(true); // 🔥 This prevents TCP disconnects!
    http.setTimeout(2000);
    http_initialized = true;
  }

  String boundary = "----ESP32Boundary";

  String bodyHead =
    "--" + boundary + "\r\n"
    "Content-Disposition: form-data; name=\"image\"; filename=\"frame.jpg\"\r\n"
    "Content-Type: image/jpeg\r\n\r\n";

  String bodyTail = "\r\n--" + boundary + "--\r\n";

  int totalLen = bodyHead.length() + fb->len + bodyTail.length();

  http.addHeader("Content-Type", "multipart/form-data; boundary=" + boundary);
  http.addHeader("Content-Length", String(totalLen));

  uint8_t* body = (uint8_t*)ps_malloc(totalLen);
  if (!body) body = (uint8_t*)malloc(totalLen);
  if (!body) {
    Serial.println("Memory allocation failed!");
    http.end();
    return;
  }

  int offset = 0;
  memcpy(body + offset, bodyHead.c_str(), bodyHead.length());
  offset += bodyHead.length();

  memcpy(body + offset, fb->buf, fb->len);
  offset += fb->len;

  memcpy(body + offset, bodyTail.c_str(), bodyTail.length());

  int httpCode = http.POST(body, totalLen);
  free(body);

  if (httpCode == 200) {
    int audioLen = http.getSize();

    uint8_t* audioBuf = (uint8_t*)ps_malloc(audioLen);
    if (!audioBuf) audioBuf = (uint8_t*)malloc(audioLen);

    if (audioBuf) {
      http.getStream().readBytes(audioBuf, audioLen);
      playWav(audioBuf, audioLen);
      free(audioBuf);
    }
  } else if (httpCode > 0) {
    // 🔥 MUST read payload if not 200, otherwise the socket breaks for the next frame
    http.getString();
  }

  // http.end(); // DO NOT call this if we want Keep-Alive!
}

// =============================================
// SETUP & LOOP
// =============================================
void setup() {
  Serial.begin(115200);
  delay(500);

  WiFi.begin(ssid, password);
  Serial.print("Connecting");

  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }

  Serial.println("\nConnected: " + WiFi.localIP().toString());

  setupCamera();
  setupI2S();

  Serial.println("System ready.");
}

void loop() {
  if (WiFi.status() != WL_CONNECTED) {
    WiFi.reconnect();
    delay(2000);
    return;
  }

  camera_fb_t* fb = esp_camera_fb_get();

  if (!fb) {
    Serial.println("Capture failed");
    delay(100);
    return;
  }

  sendFrame(fb);
  esp_camera_fb_return(fb);

  delay(10);  // 🔥 Reduced delay for noticeably smoother, faster stream
}