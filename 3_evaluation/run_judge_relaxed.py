# -*- coding: utf-8 -*-
"""
Phase 2 Judge: RBO-Relaxed vs GPT-4o
Usage: python run_judge_relaxed.py <claude|gemini>

API keys must be set as environment variables:
  export ANTHROPIC_API_KEY="sk-ant-..."
  export GEMINI_API_KEY="AIza..."
"""
import sys, json, time, csv, os
from pathlib import Path

# ============================================================
# CONFIG
# ============================================================
ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "1_data" / "ablation_350" / "instructions_350.json"
CAT_CSV = ROOT / "1_data" / "ablation_350" / "categories_350.csv"
RBO_RELAXED = ROOT / "4_results" / "phase2_3" / "rbo_relaxed_outputs.jsonl"
GPT4O_OUTPUTS = ROOT / "4_results" / "ablation_outputs" / "gpt4o_baseline_outputs.jsonl"
JUDGE_OUT_DIR = ROOT / "4_results" / "phase2_3"

CLAUDE_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

# ============================================================
# LOADERS
# ============================================================
def load_jsonl(p):
    out = []
    with open(p, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out

def load_json(p):
    with open(p, 'r', encoding='utf-8') as f:
        return json.load(f)

def load_categories():
    cats = {}
    with open(CAT_CSV, 'r', encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            cats[int(r['id'])] = r['category']
    return cats

# ============================================================
# JUDGE PROMPT
# ============================================================
def create_judge_prompt(instruction, input_text, answer_a, answer_b):
    if input_text:
        user_prompt = f"{instruction}\n\n입력:\n{input_text}"
    else:
        user_prompt = instruction

    return f"""당신은 두 개의 AI 답변을 공정하게 평가하는 엄격한 심판입니다. 아래의 원본 지시와 두 개의 답변을 읽고, 어느 쪽이 더 지시를 잘 따랐으며, 더 유용(답변이 사용자에게 실질적으로 얼마나 도움이 되는가?)하고, 논리적(글의 흐름이 얼마나 논리적이고 일관적인가?)이고, 완성도(답변이 얼마나 상세하고 깊이가 있는가?) 높고, 창의적(얼마나 독창적이고 새로운 아이디어를 제시하는가?)인 답변인지 종합적으로 판단해주세요.

비교 대상: RBO-Relaxed(A) vs GPT-4o(B)

[원본 지시]
{user_prompt}
---
[답변 A]
{answer_a}
---
[답변 B]
{answer_b}
---
[평가]
어느 답변이 더 뛰어납니까? 당신의 답변은 반드시 '[[승자: A]]', '[[승자: B]]', 또는 '[[승자: 동점]]' 중 하나로 시작해야 합니다. 그 후에, 왜 그렇게 판단했는지에 대한 이유를 간략하게 설명해주세요.
"""

# ============================================================
# JUDGE CLIENTS
# ============================================================
def call_claude(prompt):
    import anthropic
    client = anthropic.Anthropic(api_key=CLAUDE_API_KEY)
    while True:
        try:
            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=1024,
                messages=[{"role": "user", "content": prompt}]
            )
            result_text = response.content[0].text
            winner = parse_winner(result_text)
            return {"winner": winner, "reason": result_text}
        except Exception as e:
            if "rate" in str(e).lower():
                print(f"  Claude rate limit, waiting 60s...", flush=True)
                time.sleep(60)
                continue
            print(f"  Claude error: {e}", flush=True)
            return {"winner": "error", "reason": str(e)}

def call_gemini(prompt):
    import google.generativeai as genai
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel("gemini-2.5-pro")
    while True:
        try:
            response = model.generate_content(prompt)
            result_text = response.text
            winner = parse_winner(result_text)
            return {"winner": winner, "reason": result_text}
        except Exception as e:
            if "rate" in str(e).lower() or "429" in str(e):
                print(f"  Gemini rate limit, waiting 60s...", flush=True)
                time.sleep(60)
                continue
            print(f"  Gemini error: {e}", flush=True)
            return {"winner": "error", "reason": str(e)}

def parse_winner(text):
    if "[[승자: A]]" in text: return "A"
    elif "[[승자: B]]" in text: return "B"
    elif "[[승자: 동점]]" in text: return "Tie"
    return "error"

JUDGE_FUNCS = {"claude": call_claude, "gemini": call_gemini}

# ============================================================
# MAIN
# ============================================================
def main():
    if len(sys.argv) < 2:
        print("Usage: python run_judge_relaxed.py <claude|gemini>")
        sys.exit(1)

    judge_name = sys.argv[1]
    if judge_name not in JUDGE_FUNCS:
        print(f"Unknown judge: {judge_name}. Use: claude, gemini")
        sys.exit(1)

    JUDGE_OUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = load_json(DATASET)
    cat_map = load_categories()
    relaxed_outputs = load_jsonl(RBO_RELAXED)
    gpt4o_outputs = load_jsonl(GPT4O_OUTPUTS)

    relaxed_map = {item["id"]: item.get("answer", "") for item in relaxed_outputs}
    gpt4o_map = {item["id"]: item.get("answer", item.get("output", "")) for item in gpt4o_outputs}
    ds_map = {item["id"]: item for item in dataset}

    outfile = JUDGE_OUT_DIR / f"judge_rbo_relaxed({judge_name})_1차.json"

    existing = []
    done_ids = set()
    if outfile.exists():
        existing = load_json(outfile)
        done_ids = {item["id"] for item in existing}

    results = list(existing)
    all_ids = sorted(set(relaxed_map.keys()) & set(gpt4o_map.keys()))
    remaining = [iid for iid in all_ids if iid not in done_ids]

    print(f"[{judge_name}] RBO-Relaxed vs GPT-4o: {len(done_ids)} done, {len(remaining)} remaining", flush=True)

    judge_func = JUDGE_FUNCS[judge_name]

    for i, iid in enumerate(remaining):
        item = ds_map.get(iid, {})
        instruction = item.get("instruction", "")
        input_text = item.get("input", "")
        relaxed_answer = relaxed_map[iid]
        gpt4o_answer = gpt4o_map[iid]

        prompt = create_judge_prompt(instruction, input_text, relaxed_answer, gpt4o_answer)
        result = judge_func(prompt)
        cat = cat_map.get(iid, "Unknown")

        results.append({
            "id": iid, "category": cat,
            "instruction": instruction, "input": input_text,
            "evaluation": result,
        })

        if (i + 1) % 10 == 0 or (i + 1) == len(remaining):
            with open(outfile, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"  [{judge_name}] {i+1}/{len(remaining)} (id={iid})", flush=True)

    a_wins = sum(1 for r in results if r["evaluation"]["winner"] == "A")
    b_wins = sum(1 for r in results if r["evaluation"]["winner"] == "B")
    ties = sum(1 for r in results if r["evaluation"]["winner"] == "Tie")
    total = a_wins + b_wins + ties
    print(f"\n[{judge_name}] Final: RBO-Relaxed {a_wins}/{total} ({100*a_wins/total:.1f}%) | GPT-4o {b_wins}/{total} ({100*b_wins/total:.1f}%) | Tie {ties}")

if __name__ == "__main__":
    main()
