# -*- coding: utf-8 -*-
"""
KMMLU Generalization Experiment — GPT-4o Baseline
===================================================
150 KMMLU instruction-following items with GPT-4o.

Requires: OPENAI_API_KEY environment variable
"""
import json, time, sys, os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
DATASET_PATH = ROOT / "1_data" / "kmmlu_150" / "kmmlu_instructions_150.json"
OUTPUT_PATH = ROOT / "4_results" / "generalization_outputs" / "kmmlu_gpt4o_outputs.jsonl"

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")

def call_gpt4o(instruction, input_text=""):
    import openai
    client = openai.OpenAI(api_key=OPENAI_API_KEY)
    if input_text:
        user_msg = f"{instruction}\n\n입력:\n{input_text}"
    else:
        user_msg = instruction

    while True:
        try:
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": "당신은 한국어 전문가 AI 어시스턴트입니다. 지시사항을 정확히 따르고, 요구된 형식과 제약 조건을 반드시 준수하세요."},
                    {"role": "user", "content": user_msg}
                ],
                max_tokens=1024, temperature=0.7,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            if "rate" in str(e).lower() or "429" in str(e):
                print(f"  Rate limit, waiting 30s...", flush=True)
                time.sleep(30)
                continue
            print(f"  GPT-4o error: {e}", flush=True)
            return f"[ERROR: {e}]"

def save_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def main():
    if not OPENAI_API_KEY:
        print("ERROR: Set OPENAI_API_KEY environment variable")
        sys.exit(1)

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    print(f"Dataset: {len(dataset)} items")

    done_ids = set()
    existing = []
    if OUTPUT_PATH.exists():
        with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done_ids.add(rec["id"])
                    existing.append(rec)
        print(f"Resuming: {len(done_ids)} already done")

    remaining = [item for item in dataset if item["id"] not in done_ids]
    if not remaining:
        print("All items completed.")
        return

    print(f"Running {len(remaining)} remaining items...")
    results = list(existing)
    t_start = time.time()

    for i, item in enumerate(remaining):
        output = call_gpt4o(item["instruction"], item.get("input", ""))
        results.append({
            "id": item["id"], "instruction": item["instruction"],
            "input": item.get("input", ""), "output": output,
            "category": item.get("category", ""),
        })
        save_jsonl(OUTPUT_PATH, results)
        elapsed = time.time() - t_start
        avg = elapsed / (i + 1)
        eta = avg * (len(remaining) - i - 1)
        print(f"  [{i+1}/{len(remaining)}] id={item['id']} ({elapsed:.0f}s, ETA {eta:.0f}s)", flush=True)

    print(f"\nDone! {len(results)} items in {time.time()-t_start:.0f}s")

if __name__ == "__main__":
    main()
