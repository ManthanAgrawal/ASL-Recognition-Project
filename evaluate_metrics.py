import time
import os
from groq import Groq

# Optional: pip install python-dotenv and create a .env with GROQ_API_KEY
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ── YOUR TEST CASES ───────────────────────────────────────
# Input = signed words, Reference = ideal expected output
test_cases = [
    {"input": "water please",       "reference": "Can I have some water please"},
    {"input": "where dad",          "reference": "Where is dad"},
    {"input": "sick help",          "reference": "I am sick and need help"},
    {"input": "hello mom",          "reference": "Hello mom"},
    {"input": "thankyou bye",       "reference": "Thank you goodbye"},
    {"input": "food now",           "reference": "I need food right now"},
    {"input": "sad why",            "reference": "Why are you sad"},
    {"input": "go wait",            "reference": "Please wait before going"},
    {"input": "who happy",          "reference": "Who is happy"},
    {"input": "drink water please", "reference": "Can I have some water to drink please"},
]

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise RuntimeError("GROQ_API_KEY is not set. Add it to your environment or .env file.")

client = Groq(api_key=GROQ_API_KEY)

PROMPT_TEMPLATE = """A deaf person signed these words: "{input}"
Convert to one natural English sentence, max 10 words.
Return only the sentence, nothing else."""

# ── COLLECT RESULTS ───────────────────────────────────────
results = []
total_cost = 0
INPUT_PRICE  = 0.05 / 1_000_000   # Groq LLaMA3 per token
OUTPUT_PRICE = 0.08 / 1_000_000

print("Running evaluations...\n")

for tc in test_cases:
    prompt = PROMPT_TEMPLATE.format(input=tc["input"])

    start = time.time()
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        max_tokens=60,
        messages=[{"role": "user", "content": prompt}]
    )
    latency = time.time() - start

    output     = response.choices[0].message.content.strip()
    in_tokens  = response.usage.prompt_tokens
    out_tokens = response.usage.completion_tokens
    cost       = (in_tokens * INPUT_PRICE) + (out_tokens * OUTPUT_PRICE)

    results.append({
        "input"     : tc["input"],
        "reference" : tc["reference"],
        "output"    : output,
        "in_tokens" : in_tokens,
        "out_tokens": out_tokens,
        "cost"      : cost,
        "latency"   : latency,
    })

    print(f"Input     : {tc['input']}")
    print(f"Reference : {tc['reference']}")
    print(f"Output    : {output}")
    print(f"Tokens    : {in_tokens} in / {out_tokens} out")
    print(f"Latency   : {latency:.3f}s")
    print()

# ── CALCULATE METRICS ─────────────────────────────────────
print("\n" + "="*55)
print("METRICS REPORT")
print("="*55)

# 1. BERTScore
try:
    from bert_score import score as bert_score
    preds = [r["output"]    for r in results]
    refs  = [r["reference"] for r in results]
    P, R, F1 = bert_score(preds, refs, lang="en", verbose=False)
    avg_bertscore = F1.mean().item()
    print(f"\n[1] BERTScore (F1)       : {avg_bertscore:.4f}  ({avg_bertscore*100:.1f}%)")
    print("    (1.0 = perfect match, >0.85 = good)")
    for i, r in enumerate(results):
        print(f"    {r['input']:<30} → {F1[i].item():.3f}")
except ImportError:
    print("\n[1] BERTScore            : Install with: pip install bert-score")

# 2. Meaning Accuracy (exact + partial match)
exact  = sum(1 for r in results if r["output"].lower().strip().rstrip('.') ==
             r["reference"].lower().strip().rstrip('.'))
# Keyword overlap
def keyword_overlap(pred, ref):
    pred_words = set(pred.lower().split())
    ref_words  = set(ref.lower().split())
    stopwords  = {'i','a','the','is','are','can','have','some','to','and','you'}
    pred_kw    = pred_words - stopwords
    ref_kw     = ref_words  - stopwords
    if not ref_kw:
        return 1.0
    return len(pred_kw & ref_kw) / len(ref_kw)

kw_scores  = [keyword_overlap(r["output"], r["reference"]) for r in results]
avg_kw     = sum(kw_scores) / len(kw_scores)

print(f"\n[2] Meaning Accuracy")
print(f"    Exact match          : {exact}/{len(results)} ({exact/len(results)*100:.0f}%)")
print(f"    Keyword overlap avg  : {avg_kw:.2%}")
for i, r in enumerate(results):
    print(f"    {r['input']:<30} → {kw_scores[i]:.0%}")

# 3. Hallucination Rate
# Words in output that are NOT in input and NOT common sentence words
def hallucination_score(inp, out):
    inp_words    = set(inp.lower().split())
    out_words    = set(out.lower().split())
    allowed      = {'i','a','the','is','are','can','have','some','to',
                    'and','you','me','my','please','need','want','get',
                    'do','not','right','now','going','where','why','who',
                    'it','be','in','of','at','for','with','let','us','am',
                    'him','her','them','we','they','he','she','your','our'}
    extra        = out_words - inp_words - allowed
    hallucinated = len(extra) / max(len(out_words), 1)
    return hallucinated, extra

hall_scores = []
print(f"\n[3] Hallucination Rate")
for r in results:
    score, extra = hallucination_score(r["input"], r["output"])
    hall_scores.append(score)
    flag = "⚠️" if score > 0.3 else "✅"
    print(f"    {r['input']:<30} → {score:.0%} {flag}  extra={extra}")

avg_hall = sum(hall_scores) / len(hall_scores)
print(f"    Average              : {avg_hall:.2%}  (lower is better)")

# 4. Avg Tokens/Input
avg_in = sum(r["in_tokens"] for r in results) / len(results)
print(f"\n[4] Avg Tokens / Input   : {avg_in:.1f} tokens")

# 5. Avg Tokens/Output
avg_out = sum(r["out_tokens"] for r in results) / len(results)
print(f"\n[5] Avg Tokens / Output  : {avg_out:.1f} tokens")

# 6. Avg Cost/Request
avg_cost = sum(r["cost"] for r in results) / len(results)
print(f"\n[6] Avg Cost / Request   : ${avg_cost:.6f}  (≈ ₹{avg_cost*84:.4f})")
total    = sum(r["cost"] for r in results)
print(f"    Total for {len(results)} requests: ${total:.5f}")

# 7. Avg Latency
avg_lat = sum(r["latency"] for r in results) / len(results)
min_lat = min(r["latency"] for r in results)
max_lat = max(r["latency"] for r in results)
print(f"\n[7] Avg Latency          : {avg_lat:.3f}s")
print(f"    Min                  : {min_lat:.3f}s")
print(f"    Max                  : {max_lat:.3f}s")

print("\n" + "="*55)
print("SUMMARY TABLE")
print("="*55)
print(f"{'Metric':<30} {'Value':>15}")
print("-"*46)
try:
    print(f"{'BERTScore F1':<30} {avg_bertscore:>14.4f}")
except:
    print(f"{'BERTScore F1':<30} {'N/A':>15}")
print(f"{'Exact Match Rate':<30} {exact/len(results):>14.2%}")
print(f"{'Keyword Overlap':<30} {avg_kw:>14.2%}")
print(f"{'Hallucination Rate':<30} {avg_hall:>14.2%}")
print(f"{'Avg Tokens/Input':<30} {avg_in:>14.1f}")
print(f"{'Avg Tokens/Output':<30} {avg_out:>14.1f}")
print(f"{'Avg Cost/Request (USD)':<30} ${avg_cost:>13.6f}")
print(f"{'Avg Latency (s)':<30} {avg_lat:>14.3f}")
print("="*55)