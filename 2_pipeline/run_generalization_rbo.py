# -*- coding: utf-8 -*-
"""
Generalization Experiment — RBO Pipeline on KMMLU / IFEval-Ko
==============================================================
Runs the full RBO pipeline (same as ablation) on held-out benchmarks.

Usage:
  python run_generalization_rbo.py --dataset kmmlu
  python run_generalization_rbo.py --dataset ifeval

Requirements: Ollama running locally with required models.
"""
import os, re, json, time, sys, argparse
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parent.parent

DATASETS = {
    "kmmlu": ROOT / "1_data" / "kmmlu_150" / "kmmlu_instructions_150.json",
    "ifeval": ROOT / "1_data" / "ifeval_ko_150" / "ifeval_ko_150.json",
}
OUTDIR = ROOT / "4_results" / "generalization_outputs"

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
GEN_MODEL = "A.X-4.0-Light-Q5_K_M.gguf"
CRIT_MODEL = "Midm-2.0-Mini-Instruct-Q5_K_M"
REV_MODEL = "hyperclova-3b-Q4_K_M"
TEMP = 0.7
MAX_TOKENS = 1024

class OllamaHTTP:
    def __init__(self, host, temperature=0.7, num_predict=1024):
        self.host = host.rstrip("/")
        self.temperature = temperature
        self.num_predict = num_predict
        self.sess = requests.Session()

    def generate(self, model, prompt):
        payload = {
            "model": model, "prompt": prompt, "stream": False,
            "options": {"temperature": self.temperature, "num_predict": self.num_predict},
            "keep_alive": "10m"
        }
        r = self.sess.post(f"{self.host}/api/generate", json=payload, timeout=600)
        r.raise_for_status()
        return (r.json().get("response") or "").strip()

# Adaptive Controller (same as ablation)
FMT_RE = re.compile(r"(json|표로|테이블|불릿|목록|리스트|yaml|csv|형식|포맷)", re.I)
COUNT_RE = re.compile(r"\b(\d+)\s*(개|가지|문장|단계)\b")
CONC_RE = re.compile(r"(한\s*문장|짧게|간결|정답만|설명\s*하지\s*마)", re.I)
FACT_KEYWORDS_RE = re.compile(r"(법률|조항|통계|화학식|근거|정확히|연도)", re.I)
SIMPLE_VERBS = re.compile(r"(누가|무엇을|언제|어디서|요약|분류|다시 써|바꿔|정의|목록|만들어|생성)", re.I)
COMPLEX_VERBS = re.compile(r"(논거를 구성|이유를 설명|분석하|이야기를 작성|계획을 세워|규칙을 만들어|비교)", re.I)

GENERATOR_USER_TMPL = """[I: 지시문]
{instruction}
[입력(있으면)]
{input}
[모드]
format_strictness={fs}, verbosity={vb}, fact_check={fc}, outfmt={outfmt}, count_N={N}
[과업]
지시를 충족하는 초안 D0를 작성하라. verbosity=brief는 5문장, normal은 10문장 내외로 작성. fact_check=0이면 없는 숫자를 만들지 말 것.
[D0 출력]
"""
CRITIQUER_USER_TMPL = """[I: 지시문]
{instruction}
[D0(초안)]
{draft}
[모드 요약] fs={fs}, vb={vb}, fc={fc}, outfmt={outfmt}, N={N}
[지시]
D0의 문제를 JSON 배열로 출력하라. 형식: [["type", "severity", "reason", "fix"], ...]
type∈{{Missing,Incorrect,Unclear,Style}}; severity∈{{High,Med,Low}}
"""
REVISER_USER_TMPL = """[I: 지시문]
{instruction}
[D0]
{draft}
[Cr(JSON 배열)]
{critique_tuples}
[모드]
fs={fs}, vb={vb}, fc={fc}, outfmt={outfmt}, N={N}
[지시]
Cr의 'fix'를 반영하여 최종 답변 Af를 작성하라. 모든 모드 제약을 반드시 지킬 것. 메타 설명 없이 Af 본문만 출력.
"""

def detect_signals(instruction):
    f_fmt = 1 if (FMT_RE.search(instruction) or COUNT_RE.search(instruction)) else 0
    f_conc = 1 if CONC_RE.search(instruction) else 0
    f_fact = 1 if FACT_KEYWORDS_RE.search(instruction) else 0
    mN = COUNT_RE.search(instruction)
    N = int(mN.group(1)) if mN else None
    if re.search(r"json", instruction, re.I): outfmt = "json"
    elif re.search(r"(불릿|목록|리스트|bullet)", instruction, re.I): outfmt = "bullets"
    else: outfmt = "text"
    return {"f_fmt": f_fmt, "f_conc": f_conc, "f_fact": f_fact, "N": N, "outfmt": outfmt}

def decide_M(signals):
    f_fmt, f_conc, f_fact = signals["f_fmt"], signals["f_conc"], signals["f_fact"]
    fs = "high" if f_fmt else "low"
    if f_fact or f_conc: vb = "answer"
    elif not any([f_fmt, f_conc, f_fact]): vb = "brief"
    else: vb = "normal"
    fc = 1 if f_fact else 0
    return {"fs": fs, "vb": vb, "fc": fc}

def classify_task(instruction, signals):
    score = 0
    if COMPLEX_VERBS.search(instruction): score += 2
    if SIMPLE_VERBS.search(instruction): score -= 1
    if signals.get('f_conc'): score -= 2
    if signals.get('f_fmt') and signals.get('N') is not None and signals['N'] > 3: score += 1
    return ("Complex" if score >= 1 else "Simple"), score

def run_rbo_pipeline(ollama, item):
    instruction = item.get("instruction", "")
    inp = item.get("input", "")
    signals = detect_signals(instruction)
    M = decide_M(signals)
    task_type, _ = classify_task(instruction, signals)

    g_prompt = GENERATOR_USER_TMPL.format(instruction=instruction, input=inp or "", **M, **signals)
    d0 = ollama.generate(GEN_MODEL, g_prompt)

    if task_type == "Complex":
        cr = ollama.generate(CRIT_MODEL, CRITIQUER_USER_TMPL.format(instruction=instruction, draft=d0, **M, **signals))
        af = ollama.generate(REV_MODEL, REVISER_USER_TMPL.format(instruction=instruction, draft=d0, critique_tuples=cr, **M, **signals))
    else:
        cr = "[]"
        af = ollama.generate(REV_MODEL, REVISER_USER_TMPL.format(instruction=instruction, draft=d0, critique_tuples="[]", **M, **signals))

    return {"id": item["id"], "instruction": instruction, "input": inp, "answer": af,
            "d0": d0, "critique": cr, "route": "G-C-R" if task_type == "Complex" else "G-R",
            "task_type": task_type}

def save_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["kmmlu", "ifeval"], required=True)
    args = ap.parse_args()

    dataset_path = DATASETS[args.dataset]
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    print(f"[{args.dataset}] Dataset: {len(dataset)} items")

    ollama = OllamaHTTP(OLLAMA_HOST, temperature=TEMP, num_predict=MAX_TOKENS)
    try:
        requests.get(f"{OLLAMA_HOST}/api/tags", timeout=10)
    except:
        print("ERROR: Ollama not reachable"); sys.exit(1)

    outfile = OUTDIR / f"{args.dataset}_rbo_outputs.jsonl"

    done_ids = set()
    existing = []
    if outfile.exists():
        with open(outfile, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done_ids.add(rec["id"])
                    existing.append(rec)

    remaining = [item for item in dataset if item["id"] not in done_ids]
    if not remaining:
        print("All done."); return

    results = list(existing)
    t_start = time.time()
    for i, item in enumerate(remaining):
        try:
            out = run_rbo_pipeline(ollama, item)
            results.append(out)
        except Exception as e:
            results.append({"id": item["id"], "answer": f"[ERROR: {e}]"})
        save_jsonl(outfile, results)
        elapsed = time.time() - t_start
        print(f"  [{i+1}/{len(remaining)}] id={item['id']} ({elapsed:.0f}s)", flush=True)

    print(f"\nDone! {len(results)} items -> {outfile}")

if __name__ == "__main__":
    main()
