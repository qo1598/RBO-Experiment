# -*- coding: utf-8 -*-
"""
IFEval-Ko Generalization Experiment — GPT-4o Baseline
======================================================
150 IFEval-Ko instruction-following items with GPT-4o.

Requires: OPENAI_API_KEY environment variable
"""
import json, time, sys, os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
DATASET_PATH = ROOT / "1_data" / "ifeval_ko_150" / "ifeval_ko_150.json"
OUTPUT_PATH = ROOT / "4_results" / "generalization_outputs" / "ifeval_gpt4o_outputs.jsonl"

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
                time.sleep(30); continue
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

    remaining = [item for item in dataset if item["id"] not in done_ids]
    if not remaining:
        print("All items completed.")
        return

    results = list(existing)
    t_start = time.time()

    for i, item in enumerate(remaining):
        output = call_gpt4o(item["instruction"], item.get("input", ""))
        results.append({
            "id": item["id"], "instruction": item["instruction"],
            "input": item.get("input", ""), "output": output,
        })
        save_jsonl(OUTPUT_PATH, results)
        print(f"  [{i+1}/{len(remaining)}] id={item['id']}", flush=True)

    print(f"\nDone! {len(results)} items in {time.time()-t_start:.0f}s")

if __name__ == "__main__":
    main()
