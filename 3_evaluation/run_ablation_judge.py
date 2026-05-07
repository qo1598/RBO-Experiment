# -*- coding: utf-8 -*-
"""
LLM Judge for Ablation Experiments
====================================
Compares original RBO outputs vs ablation variants (Self-Refine, RBO-SM, RBO-FC)
using 3 judges (Claude, Gemini, Grok) x 2 replications.

API keys must be set as environment variables:
  export ANTHROPIC_API_KEY="sk-ant-..."
  export GEMINI_API_KEY="AIza..."
  export GROK_API_KEY="xai-..."
"""
import json, time, os, sys, re, csv
from pathlib import Path

# ============================================================
# CONFIG
# ============================================================
ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "1_data" / "ablation_350" / "instructions_350.json"
CAT_CSV = ROOT / "1_data" / "ablation_350" / "categories_350.csv"
RBO_OUTPUTS = ROOT / "4_results" / "ablation_outputs" / "rbo_original_outputs.jsonl"
ABLATION_DIR = ROOT / "4_results" / "ablation_outputs"
JUDGE_OUT_DIR = ROOT / "4_results" / "ablation_judge"

CLAUDE_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GROK_API_KEY = os.environ.get("GROK_API_KEY", "")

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
def create_judge_prompt(instruction, input_text, answer_a, answer_b, comparison_target):
    if input_text:
        user_prompt = f"{instruction}\n\n입력:\n{input_text}"
    else:
        user_prompt = instruction

    return f"""당신은 두 개의 AI 답변을 공정하게 평가하는 엄격한 심판입니다. 아래의 원본 지시와 두 개의 답변을 읽고, 어느 쪽이 더 지시를 잘 따랐으며, 더 유용(답변이 사용자에게 실질적으로 얼마나 도움이 되는가?)하고, 논리적(글의 흐름이 얼마나 논리적이고 일관적인가?)이고, 완성도(답변이 얼마나 상세하고 깊이가 있는가?) 높고, 창의적(얼마나 독창적이고 새로운 아이디어를 제시하는가?)인 답변인지 종합적으로 판단해주세요.

비교 대상: {comparison_target}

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
                print(f"  Claude rate limit, waiting 60s...")
                time.sleep(60)
                continue
            print(f"  Claude error: {e}")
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
                print(f"  Gemini rate limit, waiting 60s...")
                time.sleep(60)
                continue
            print(f"  Gemini error: {e}")
            return {"winner": "error", "reason": str(e)}

def call_grok(prompt):
    import requests
    headers = {"Authorization": f"Bearer {GROK_API_KEY}", "Content-Type": "application/json"}
    payload = {
        "model": "grok-4",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1024,
        "temperature": 0.0
    }
    while True:
        try:
            r = requests.post("https://api.x.ai/v1/chat/completions",
                            headers=headers, json=payload, timeout=600)
            if r.status_code == 429:
                print(f"  Grok rate limit, waiting 60s...")
                time.sleep(60)
                continue
            r.raise_for_status()
            result_text = r.json()["choices"][0]["message"]["content"]
            winner = parse_winner(result_text)
            return {"winner": winner, "reason": result_text}
        except Exception as e:
            if "429" in str(e) or "rate" in str(e).lower():
                time.sleep(60)
                continue
            print(f"  Grok error: {e}")
            return {"winner": "error", "reason": str(e)}

def parse_winner(text):
    if "[[승자: A]]" in text: return "A"
    elif "[[승자: B]]" in text: return "B"
    elif "[[승자: 동점]]" in text: return "Tie"
    return "error"

JUDGE_FUNCS = {
    "claude": call_claude,
    "gemini": call_gemini,
    "grok": call_grok,
}

# ============================================================
# MAIN
# ============================================================
def run_judge_comparison(rbo_outputs, ablation_outputs, dataset, cat_map,
                         comparison_name, judge_name, replication):
    judge_func = JUDGE_FUNCS[judge_name]
    outfile = JUDGE_OUT_DIR / f"judge_{comparison_name}({judge_name})_{replication}차.json"

    existing = []
    done_ids = set()
    if outfile.exists():
        existing = load_json(outfile)
        done_ids = {item["id"] for item in existing}

    rbo_map = {item["id"]: item.get("answer", item.get("output", "")) for item in rbo_outputs}
    abl_map = {item["id"]: item.get("output", item.get("answer", "")) for item in ablation_outputs}
    ds_map = {item["id"]: item for item in dataset}

    results = list(existing)
    remaining = [iid for iid in sorted(rbo_map.keys()) if iid in abl_map and iid not in done_ids]

    print(f"\n  [{judge_name} R{replication}] {comparison_name}: "
          f"{len(done_ids)} done, {len(remaining)} remaining")

    for i, iid in enumerate(remaining):
        item = ds_map.get(iid, {})
        instruction = item.get("instruction", "")
        input_text = item.get("input", "")
        rbo_answer = rbo_map[iid]
        abl_answer = abl_map[iid]

        prompt = create_judge_prompt(
            instruction, input_text, rbo_answer, abl_answer,
            f"RBO(A) vs {comparison_name}(B)"
        )

        result = judge_func(prompt)
        cat = cat_map.get(iid, "Unknown")

        results.append({
            "id": iid, "category": cat,
            "instruction": instruction, "input": input_text,
            "evaluation_rbo_vs_ablation": result,
        })

        if (i + 1) % 10 == 0 or (i + 1) == len(remaining):
            with open(outfile, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"    {i+1}/{len(remaining)} (id={iid})")

    return results


def main():
    JUDGE_OUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = load_json(DATASET)
    cat_map = load_categories()
    rbo_outputs = load_jsonl(RBO_OUTPUTS)
    print(f"RBO outputs: {len(rbo_outputs)} items")
    print(f"Dataset: {len(dataset)} items")

    comparisons = []
    for name, filename in [
        ("selfrefine", "selfrefine_outputs.jsonl"),
        ("rbo_sm", "rbo_sm_outputs.jsonl"),
        ("rbo_fc", "rbo_fc_outputs.jsonl"),
    ]:
        fpath = ABLATION_DIR / filename
        if fpath.exists():
            data = load_jsonl(fpath)
            if len(data) >= 340:
                comparisons.append((name, data))
                print(f"  {name}: {len(data)} items")

    if not comparisons:
        print("No ablation outputs ready for judging!")
        sys.exit(1)

    judges = ["claude", "gemini", "grok"]
    replications = [1, 2]

    for comp_name, abl_data in comparisons:
        for judge in judges:
            for rep in replications:
                run_judge_comparison(
                    rbo_outputs, abl_data, dataset, cat_map,
                    comp_name, judge, rep
                )

    print(f"\nAll judge evaluations complete. Results in: {JUDGE_OUT_DIR}")


if __name__ == "__main__":
    main()
