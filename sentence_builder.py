from google import genai
import os

# ---------------------------------------------------------------
# LOCAL TEMPLATES — merged from test_webcam.py + our additions
# Covers all 20 signs: bye, dad, drink, food, go, happy, hello,
# mom, no, now, please, sad, sick, thankyou, wait, water,
# where, who, why, yes
# ---------------------------------------------------------------

# Single word templates
SINGLE = {
    'water'    : "I need water",
    'food'     : "I am hungry",
    'sick'     : "I am sick",
    'happy'    : "I am happy",
    'sad'      : "I am sad",
    'hello'    : "Hello",
    'bye'      : "Goodbye",
    'yes'      : "Yes",
    'no'       : "No",
    'thankyou' : "Thank you",
    'please'   : "Please",
    'mom'      : "Mom",
    'dad'      : "Dad",
    'go'       : "I want to go",
    'wait'     : "Please wait",
    'drink'    : "I want to drink",
    'now'      : "Right now",
    'where'    : "Where",
    'who'      : "Who",
    'why'      : "Why",
    'help'     : "I need help",
}

# Two word templates (both orderings handled)
TWO_WORD = {
    ('water',    'please')   : "Can I have water please",
    ('please',   'water')    : "Can I have water please",
    ('food',     'please')   : "Can I have food please",
    ('please',   'food')     : "Can I have food please",
    ('drink',    'please')   : "Can I have a drink please",
    ('please',   'drink')    : "Can I have a drink please",
    ('water',    'now')      : "I need water right now",
    ('now',      'water')    : "I need water right now",
    ('food',     'now')      : "I need food right now",
    ('now',      'food')     : "I need food right now",
    ('where',    'mom')      : "Where is mom",
    ('mom',      'where')    : "Where is mom",
    ('where',    'dad')      : "Where is dad",
    ('dad',      'where')    : "Where is dad",
    ('where',    'water')    : "Where is the water",
    ('water',    'where')    : "Where is the water",
    ('where',    'food')     : "Where is the food",
    ('food',     'where')    : "Where is the food",
    ('sick',     'help')     : "I am sick and need help",
    ('help',     'sick')     : "I am sick and need help",
    ('help',     'please')   : "Please help me",
    ('please',   'help')     : "Please help me",
    ('sick',     'now')      : "I am sick right now",
    ('now',      'sick')     : "I am sick right now",
    ('happy',    'go')       : "I am happy to go",
    ('go',       'happy')    : "I am happy to go",
    ('go',       'now')      : "I want to go now",
    ('now',      'go')       : "I want to go now",
    ('wait',     'please')   : "Please wait",
    ('please',   'wait')     : "Please wait",
    ('no',       'wait')     : "No please wait",
    ('wait',     'no')       : "No please wait",
    ('yes',      'please')   : "Yes please",
    ('please',   'yes')      : "Yes please",
    ('yes',      'go')       : "Yes let us go",
    ('go',       'yes')      : "Yes let us go",
    ('no',       'go')       : "I do not want to go",
    ('go',       'no')       : "I do not want to go",
    ('yes',      'food')     : "Yes I want food",
    ('food',     'yes')      : "Yes I want food",
    ('yes',      'water')    : "Yes I want water",
    ('water',    'yes')      : "Yes I want water",
    ('no',       'food')     : "I do not want food",
    ('food',     'no')       : "I do not want food",
    ('hello',    'mom')      : "Hello mom",
    ('mom',      'hello')    : "Hello mom",
    ('hello',    'dad')      : "Hello dad",
    ('dad',      'hello')    : "Hello dad",
    ('bye',      'mom')      : "Goodbye mom",
    ('mom',      'bye')      : "Goodbye mom",
    ('bye',      'dad')      : "Goodbye dad",
    ('dad',      'bye')      : "Goodbye dad",
    ('thankyou', 'bye')      : "Thank you goodbye",
    ('bye',      'thankyou') : "Thank you goodbye",
    ('sad',      'why')      : "Why are you sad",
    ('why',      'sad')      : "Why are you sad",
    ('who',      'mom')      : "Is that mom",
    ('mom',      'who')      : "Is that mom",
    ('who',      'dad')      : "Is that dad",
    ('dad',      'who')      : "Is that dad",
    ('drink',    'water')    : "I want to drink water",
    ('water',    'drink')    : "I want to drink water",
    ('sick',     'mom')      : "Mom I am sick",
    ('mom',      'sick')     : "Mom I am sick",
    ('sick',     'dad')      : "Dad I am sick",
    ('dad',      'sick')     : "Dad I am sick",
    ('happy',    'mom')      : "Mom I am happy",
    ('sad',      'mom')      : "Mom I am sad",
    ('sad',      'dad')      : "Dad I am sad",
    ('thankyou', 'mom')      : "Thank you mom",
    ('thankyou', 'dad')      : "Thank you dad",
    ('mom',      'thankyou') : "Thank you mom",
    ('dad',      'thankyou') : "Thank you dad",
    ('go',       'where')    : "Where are you going",
    ('where',    'go')       : "Where are you going",
    ('why',      'no')       : "Why not",
    ('no',       'why')      : "Why not",
    ('yes',      'now')      : "Yes right now",
    ('now',      'yes')      : "Yes right now",
    ('no',       'now')      : "No not now",
    ('now',      'no')       : "No not now",
    ('go',       'mom')      : "Go to mom",
    ('mom',      'go')       : "Go to mom",
    ('go',       'dad')      : "Go to dad",
    ('dad',      'go')       : "Go to dad",
    ('who',   'happy') : "Who is happy",
    ('happy', 'who')   : "Who is happy",
    ('who',   'sad')   : "Who is sad",
    ('sad',   'who')   : "Who is sad",
    ('who',   'sick')  : "Who is sick",
    ('sick',  'who')   : "Who is sick",
    ('go',    'drink') : "I want to go drink",
    ('drink', 'go')    : "I want to go drink",
    ('food',  'drink') : "I need food and water",
    ('drink', 'food')  : "I need food and water",
    ('bye',   'now')   : "I am leaving now",
    ('now',   'bye')   : "I am leaving now",
    ('hello', 'who')   : "Hello who are you",
    ('who',   'hello') : "Hello who are you",
    ('go',    'food')  : "Go get food",
    ('food',  'go')    : "Go get food",
    ('go',    'water') : "Go get water",
    ('water', 'go')    : "Go get water",
    # Extra combos we added
    ('go',       'home')     : "I want to go home",
    ('sick',     'sad')      : "I am sick and sad",
    ('where',    'who')      : "Where is that person",
    ('who',      'where')    : "Where is that person",
    ('water',    'food')     : "I need water and food",
    ('food',     'water')    : "I need water and food",
    ('why',      'wait')     : "Why are we waiting",
    ('wait',     'why')      : "Why are we waiting",
    ('hello',    'please')   : "Hello please help me",
    ('please',   'hello')    : "Hello please help me",
}

# Merge into one flat TEMPLATES dict for compatibility
TEMPLATES = {}
for word, sentence in SINGLE.items():
    TEMPLATES[(word,)] = sentence
for combo, sentence in TWO_WORD.items():
    TEMPLATES[combo] = sentence


# ---------------------------------------------------------------
# SMART FALLBACK — offline contextual string builder
# Used when no exact template match is found and Gemini fails 
# ---------------------------------------------------------------
def _smart_fallback(words: list[str]) -> str:
    """
    Offline fallback that strings words together predictably, 
    applying grammar rules while guaranteeing no words are dropped.
    """
    sentence = []
    
    for i, w in enumerate(words):
        if w == 'thankyou':
            sentence.append("thank you")
        elif w in ['where', 'who', 'why']:
            sentence.append(w)
            # automatically insert 'is' or 'are' if followed by noun
            if i + 1 < len(words) and words[i+1] in ['mom', 'dad', 'water', 'food', 'you']:
                sentence.append("is" if words[i+1] in ['mom', 'dad', 'water', 'food'] else "are")
        elif w in ['water', 'food']:
            # If we haven't established an action verb yet, assume 'I need'
            if not any(v in sentence for v in ['need', 'want', 'drink', 'eat', 'is']):
                sentence.append("I need")
            sentence.append(w)
        elif w in ['sick', 'happy', 'sad']:
            if not any(v in sentence for v in ['am', 'are', 'is']):
                sentence.append("I am")
            sentence.append(w)
        elif w in ['drink', 'go', 'help']:
            if not any(v in sentence for v in ['want to', 'need']):
                sentence.append("I want to" if w in ['go', 'drink'] else "I need")
            sentence.append(w)
        else:
            sentence.append(w)
            
    # Format cleanly and fix double subjects
    result = " ".join(sentence).capitalize()
    
    # Catch weird grammatical overlaps like "I want to I need"
    result = result.replace("I need I need", "I need")
    result = result.replace("I am I am", "I am")
    
    return result


# ---------------------------------------------------------------
# GEMINI SETUP
# Environment variables loaded securely from .env file
# ---------------------------------------------------------------
from dotenv import load_dotenv
load_dotenv()

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
gemini_client  = genai.Client(api_key=GEMINI_API_KEY)


def build_sentence(words: list[str]) -> tuple[str, str]:
    """
    Takes predicted words list, returns (sentence, source).
    source = 'template' | 'smart' | 'gemini' | 'raw'
    """
    if not words:
        return "", "none"

    words_lower = [w.lower().strip() for w in words]
    key = tuple(words_lower)

    # 1. Exact template match
    if key in TEMPLATES:
        print(f"[Template] {key} → '{TEMPLATES[key]}'")
        return TEMPLATES[key], "template"

    # 2. Reversed 2-word match
    if len(key) == 2:
        rev = (key[1], key[0])
        if rev in TEMPLATES:
            print(f"[Template reversed] {rev} → '{TEMPLATES[rev]}'")
            return TEMPLATES[rev], "template"

    # 3. Gemini fallback (needs internet, highly accurate)
    print(f"[Gemini] Building sentence from: {words_lower}")
    gemini_sentence, gemini_source = _gemini_fallback(words_lower)
    if gemini_source == "gemini":
        return gemini_sentence, gemini_source

    # 4. Smart rule-based fallback (offline backup if Gemini fails)
    smart = _smart_fallback(words_lower)
    if smart != ' '.join(words_lower):
        print(f"[Smart] {words_lower} → '{smart}'")
        return smart, "smart"

    # 5. Partial match — longest prefix first
    for r in range(len(words_lower), 0, -1):
        sub = tuple(words_lower[:r])
        if sub in TEMPLATES:
            print(f"[Template partial] {sub} → '{TEMPLATES[sub]}'")
            return TEMPLATES[sub], "template"

    # 6. Single word fallback
    for word in words_lower:
        if (word,) in TEMPLATES:
            print(f"[Template single] ('{word}',) → '{TEMPLATES[(word,)]}'")
            return TEMPLATES[(word,)], "template"

    return gemini_sentence, gemini_source


def _gemini_fallback(words: list[str]) -> tuple[str, str]:
    try:
        prompt = (
            f"Signed words: {', '.join(words)}. "
            "Make one simple English sentence using ONLY these concepts. "
            "Do not add extra information or emotions. "
            "Max 8 words. Return only the sentence."
            )
        response = gemini_client.models.generate_content(
            model="gemini-2.0-flash", contents=prompt
        )
        sentence = response.text.strip().strip('"').strip("'")
        if sentence.endswith('.'):
            sentence = sentence[:-1]
        print(f"[Gemini] → '{sentence}'")
        return sentence, "gemini"
    except Exception as e:
        print(f"[Gemini error] {e}")
        return ' '.join(words), "raw"