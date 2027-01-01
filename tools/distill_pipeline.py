# ============================================================
#  distill_pipeline.py -- knowledge distillation data generator (v0.13)
#
#  Queries a local open model (via Ollama at localhost:11434) to
#  synthesize African + Coding + Business training pairs, formatted
#  as JSONL: {"prompt": "...", "answer": "...", "domain": "..."}.
#
#  Built-in resume support: re-run and it continues from where it
#  stopped. Requires Ollama running with a teacher model pulled.
#
#  CONSUMER GAP (honest): anaf's Q&A architecture requires a FIXED
#  answer set (one output neuron per answer). Free-form distilled
#  answers need clustering into an answer list before they can train
#  the QA brain -- that converter is a roadmap item. The JSONL is
#  immediately useful for analysis, KB seeding, and the future
#  token-level trainer.
#
#  Run: python tools/distill_pipeline.py
# ============================================================

import os
import json
import urllib.request
from typing import Optional, Dict

OLLAMA_URL = "http://localhost:11434/api/generate"
TEACHER_MODEL = "qwen2.5:3b"  # Or "smollm2:1.7b", "llama3.2:3b"
OUT_DATASET = "data_10m/distilled_100k.jsonl"
TARGET_PAIRS = 100_000

DOMAIN_SEEDS = [
    ("africa_history", "Generate a concise, factual Q&A pair about West African history, Liberia, Monrovia, ECOWAS, or ancient African empires. Format strictly as JSON: {\"prompt\":\"...\",\"answer\":\"...\"}"),
    ("african_langs",  "Generate a practical translation Q&A between English and Liberian Kolokwa, Kpelle, Swahili, Yoruba, or Hausa. Format strictly as JSON: {\"prompt\":\"...\",\"answer\":\"...\"}"),
    ("sme_business",   "Generate a step-by-step small business profit, inventory, solar power, or agriculture math Q&A. Keep answer under 35 words. Format strictly as JSON: {\"prompt\":\"...\",\"answer\":\"...\"}"),
    ("anaf_coding",    "Generate a short C programming or ANAF (.anaf) syntax bug-fix Q&A. Output valid code only in answer. Format strictly as JSON: {\"prompt\":\"...\",\"answer\":\"...\"}"),
    ("honesty_guard",  "Generate an unanswerable or fictional trick question where the only truthful answer is 'I do not know.' Format strictly as JSON: {\"prompt\":\"...\",\"answer\":\"I do not know.\"}")
]

def query_local_teacher(instruction: str) -> Optional[Dict[str, str]]:
    payload = json.dumps({
        "model": TEACHER_MODEL,
        "prompt": instruction,
        "stream": False,
        "options": {"temperature": 0.7, "num_predict": 120}
    }).encode("utf-8")

    req = urllib.request.Request(OLLAMA_URL, data=payload, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            raw = body.get("response", "").strip()
            start = raw.find("{")
            end = raw.rfind("}")
            if start != -1 and end > start:
                parsed = json.loads(raw[start:end + 1])
                if "prompt" in parsed and "answer" in parsed:
                    return {"prompt": parsed["prompt"].strip(), "answer": parsed["answer"].strip()}
    except Exception:
        return None
    return None

def main():
    os.makedirs(os.path.dirname(OUT_DATASET) or ".", exist_ok=True)
    existing = 0
    if os.path.exists(OUT_DATASET):
        with open(OUT_DATASET, "r", encoding="utf-8") as f:
            existing = sum(1 for _ in f)

    print(f"[ANAF Distill] Teacher: {TEACHER_MODEL} | Resuming at {existing:,}/{TARGET_PAIRS:,} pairs")

    with open(OUT_DATASET, "a", encoding="utf-8") as out_f:
        count = existing
        idx = existing
        while count < TARGET_PAIRS:
            domain, prompt_tmpl = DOMAIN_SEEDS[idx % len(DOMAIN_SEEDS)]
            idx += 1

            pair = query_local_teacher(prompt_tmpl)
            if not pair:
                print("[Notice] Local teacher offline at localhost:11434. Start Ollama (`ollama run qwen2.5:3b`) and re-run to resume.")
                break

            pair["domain"] = domain
            out_f.write(json.dumps(pair, ensure_ascii=False) + "\n")
            count += 1

            if count % 50 == 0:
                out_f.flush()
                print(f"  Distilled {count:,} / {TARGET_PAIRS:,} pairs...")

    print(f"[ANAF Distill] done -- {count:,} total pairs in {OUT_DATASET}")

if __name__ == "__main__":
    main()
