# -*- coding: utf-8 -*-
"""
Ablation Experiments for RBO Paper
===================================
Runs 3 ablation conditions on 350 items:
  1. Self-Refine baseline: single model (Generator) does generate→self-critique→self-revise
  2. RBO-SM (Same Model): Generator model used for all G/C/R roles
  3. RBO-FC (Force Complex): all items routed through G→C→R→V (no Simple path)

Outputs: JSONL files compatible with LLM judge scripts.

Requirements:
  - Ollama running locally (http://127.0.0.1:11434)
  - Models downloaded: A.X-4.0-Light, Midm-2.0-Mini-Instruct, HyperCLOVA-3B
"""
import os, re, json, time, sys
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import requests
from datetime import datetime

# =========================
# ======  CONFIG  =========
# =========================
ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "1_data" / "ablation_350" / "instructions_350.json"
OUTDIR = ROOT / "4_results" / "ablation_outputs"

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
GEN_MODEL = "A.X-4.0-Light-Q5_K_M.gguf"
CRIT_MODEL = "Midm-2.0-Mini-Instruct-Q5_K_M"
REV_MODEL = "hyperclova-3b-Q4_K_M"
TEMP = 0.7
MAX_TOKENS = 1024

# =========================
# ===== OLLAMA CLIENT =====
# =========================
class OllamaHTTP:
    def __init__(self, host, temperature=0.7, num_predict=1024):
        self.host = host.rstrip("/")
        self.temperature = temperature
        self.num_predict = num_predict
        self.sess = requests.Session()

    def generate(self, model: str, prompt: str) -> str:
        url = f"{self.host}/api/generate"
        payload = {
            "model": model, "prompt": prompt, "stream": False,
            "options": {"temperature": self.temperature, "num_predict": self.num_predict},
            "keep_alive": "10m"
        }
        r = self.sess.post(url, json=payload, timeout=600)
        r.raise_for_status()
        return (r.json().get("response") or "").strip()

# =========================
# ======  PROMPTS  ========
# =========================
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

SELFREFINE_CRITIQUE_TMPL = """[I: 지시문]
{instruction}
[입력(있으면)]
{input}
[내가 작성한 초안]
{draft}
[과업]
위 초안을 비판적으로 검토하라. 지시문의 요구사항을 충족하지 못하는 부분, 부정확한 내용, 개선이 필요한 부분을 JSON 배열로 출력하라.
형식: [["type", "severity", "reason", "fix"], ...]
type∈{{Missing,Incorrect,Unclear,Style}}; severity∈{{High,Med,Low}}
"""

SELFREFINE_REVISE_TMPL = """[I: 지시문]
{instruction}
[입력(있으면)]
{input}
[초안]
{draft}
[자기 평가(JSON 배열)]
{critique_tuples}
[과업]
위 자기 평가의 'fix'를 반영하여 최종 답변을 작성하라. 모든 제약을 반드시 지킬 것. 메타 설명 없이 답변 본문만 출력.
"""

# =========================
# === CONTROLLER LOGIC ====
# =========================
FMT_RE = re.compile(r"(json|표로|테이블|불릿|목록|리스트|yaml|csv|형식|포맷)", re.I)
COUNT_RE = re.compile(r"\b(\d+)\s*(개|가지|문장|단계)\b")
CONC_RE = re.compile(r"(한\s*문장|짧게|간결|정답만|설명\s*하지\s*마)", re.I)
FACT_KEYWORDS_RE = re.compile(r"(법률|조항|통계|화학식|근거|정확히|연도)", re.I)
SIMPLE_VERBS = re.compile(r"(누가|무엇을|언제|어디서|요약|분류|다시 써|바꿔|정의|목록|만들어|생성)", re.I)
COMPLEX_VERBS = re.compile(r"(논거를 구성|이유를 설명|분석하|이야기를 작성|계획을 세워|규칙을 만들어|비교)", re.I)

def detect_signals(instruction: str) -> Dict:
    f_fmt = 1 if (FMT_RE.search(instruction) or COUNT_RE.search(instruction)) else 0
    f_conc = 1 if CONC_RE.search(instruction) else 0
    f_fact = 1 if FACT_KEYWORDS_RE.search(instruction) else 0
    mN = COUNT_RE.search(instruction)
    N = int(mN.group(1)) if mN else None
    if re.search(r"json", instruction, re.I):
        outfmt = "json"
    elif re.search(r"(불릿|목록|리스트|bullet)", instruction, re.I):
        outfmt = "bullets"
    else:
        outfmt = "text"
    return {"f_fmt": f_fmt, "f_conc": f_conc, "f_fact": f_fact, "N": N, "outfmt": outfmt}

def decide_M(signals: Dict) -> Dict:
    f_fmt, f_conc, f_fact = signals["f_fmt"], signals["f_conc"], signals["f_fact"]
    fs = "high" if f_fmt else "low"
    if f_fact or f_conc:
        vb = "answer"
    elif not any([f_fmt, f_conc, f_fact]):
        vb = "brief"
    else:
        vb = "normal"
    fc = 1 if f_fact else 0
    if vb == "answer": L = 1
    elif vb == "brief": L = 5
    else: L = 10
    return {"fs": fs, "vb": vb, "fc": fc, "L": L}

def classify_task(instruction: str, signals: Dict) -> Tuple[str, int]:
    score = 0
    if COMPLEX_VERBS.search(instruction): score += 2
    if SIMPLE_VERBS.search(instruction):  score -= 1
    if signals.get('f_conc'):            score -= 2
    if signals.get('f_fmt') and signals.get('N') is not None and signals['N'] > 3: score += 1
    task_type = "Complex" if score >= 1 else "Simple"
    return task_type, score

# =========================
# === EXPERIMENT RUNNERS ==
# =========================

def run_selfrefine(ollama: OllamaHTTP, item: dict, model: str) -> dict:
    instruction = item.get("instruction", "")
    inp = item.get("input", "")
    signals = detect_signals(instruction)
    M = decide_M(signals)

    g_prompt = GENERATOR_USER_TMPL.format(instruction=instruction, input=inp or "", **M, **signals)
    d0 = ollama.generate(model, g_prompt)

    c_prompt = SELFREFINE_CRITIQUE_TMPL.format(
        instruction=instruction, input=inp or "", draft=d0
    )
    critique = ollama.generate(model, c_prompt)

    r_prompt = SELFREFINE_REVISE_TMPL.format(
        instruction=instruction, input=inp or "", draft=d0, critique_tuples=critique
    )
    final = ollama.generate(model, r_prompt)

    return {
        "id": item["id"], "instruction": instruction, "input": inp,
        "output": final, "d0": d0, "critique": critique,
    }


def run_rbo_same_model(ollama: OllamaHTTP, item: dict, model: str) -> dict:
    instruction = item.get("instruction", "")
    inp = item.get("input", "")
    signals = detect_signals(instruction)
    M = decide_M(signals)
    task_type, score = classify_task(instruction, signals)

    g_prompt = GENERATOR_USER_TMPL.format(instruction=instruction, input=inp or "", **M, **signals)
    d0 = ollama.generate(model, g_prompt)

    if task_type == "Complex":
        c_prompt = CRITIQUER_USER_TMPL.format(instruction=instruction, draft=d0, **M, **signals)
        cr_text = ollama.generate(model, c_prompt)
        r_prompt = REVISER_USER_TMPL.format(
            instruction=instruction, draft=d0, critique_tuples=cr_text, **M, **signals
        )
    else:
        cr_text = "[]"
        r_prompt = REVISER_USER_TMPL.format(
            instruction=instruction, draft=d0, critique_tuples="[]", **M, **signals
        )

    af = ollama.generate(model, r_prompt)

    return {
        "id": item["id"], "instruction": instruction, "input": inp,
        "output": af, "route": "G-C-R-V" if task_type == "Complex" else "G-R-V",
        "task_type": task_type,
    }


def run_rbo_force_complex(ollama: OllamaHTTP, item: dict,
                          gen_model: str, crit_model: str, rev_model: str) -> dict:
    instruction = item.get("instruction", "")
    inp = item.get("input", "")
    signals = detect_signals(instruction)
    M = decide_M(signals)

    g_prompt = GENERATOR_USER_TMPL.format(instruction=instruction, input=inp or "", **M, **signals)
    d0 = ollama.generate(gen_model, g_prompt)

    c_prompt = CRITIQUER_USER_TMPL.format(instruction=instruction, draft=d0, **M, **signals)
    cr_text = ollama.generate(crit_model, c_prompt)

    r_prompt = REVISER_USER_TMPL.format(
        instruction=instruction, draft=d0, critique_tuples=cr_text, **M, **signals
    )
    af = ollama.generate(rev_model, r_prompt)

    return {
        "id": item["id"], "instruction": instruction, "input": inp,
        "output": af, "route": "G-C-R-V (forced)",
        "original_task_type": classify_task(instruction, signals)[0],
    }


# =========================
# ======== MAIN ===========
# =========================
def save_jsonl(path: Path, rows: list):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  Saved {len(rows)} items -> {path}")


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)

    with open(DATASET, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    print(f"Dataset loaded: {len(dataset)} items")

    ollama = OllamaHTTP(OLLAMA_HOST, temperature=TEMP, num_predict=MAX_TOKENS)

    try:
        requests.get(f"{OLLAMA_HOST}/api/tags", timeout=10)
        print("Ollama connected.")
    except Exception as e:
        print(f"ERROR: Ollama not reachable: {e}")
        sys.exit(1)

    experiments = [
        ("selfrefine", "Self-Refine baseline"),
        ("rbo_sm", "RBO Same-Model ablation"),
        ("rbo_fc", "RBO Force-Complex ablation"),
    ]

    for exp_key, exp_name in experiments:
        outfile = OUTDIR / f"{exp_key}_outputs.jsonl"

        done_ids = set()
        existing_results = []
        if outfile.exists():
            with open(outfile, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        done_ids.add(rec["id"])
                        existing_results.append(rec)
            print(f"\n[{exp_name}] Resuming: {len(done_ids)} items already done")

        remaining = [item for item in dataset if item["id"] not in done_ids]
        if not remaining:
            print(f"[{exp_name}] All {len(dataset)} items already completed. Skipping.")
            continue

        print(f"\n{'='*60}")
        print(f"[{exp_name}] Running {len(remaining)} items (total {len(dataset)})")
        print(f"{'='*60}")

        results = list(existing_results)
        t_start = time.time()

        for i, item in enumerate(remaining):
            iid = item["id"]
            try:
                if exp_key == "selfrefine":
                    out = run_selfrefine(ollama, item, GEN_MODEL)
                elif exp_key == "rbo_sm":
                    out = run_rbo_same_model(ollama, item, GEN_MODEL)
                elif exp_key == "rbo_fc":
                    out = run_rbo_force_complex(ollama, item, GEN_MODEL, CRIT_MODEL, REV_MODEL)
                else:
                    raise ValueError(f"Unknown experiment: {exp_key}")

                results.append(out)

                elapsed = time.time() - t_start
                avg = elapsed / (i + 1)
                eta = avg * (len(remaining) - i - 1)
                print(f"  [{exp_name}] {i+1}/{len(remaining)} id={iid} "
                      f"({elapsed:.0f}s elapsed, ETA {eta:.0f}s)")

            except Exception as e:
                print(f"  ERROR id={iid}: {e}")
                results.append({
                    "id": iid, "instruction": item.get("instruction", ""),
                    "input": item.get("input", ""), "output": f"[ERROR] {e}",
                })

            if (i + 1) % 10 == 0 or (i + 1) == len(remaining):
                save_jsonl(outfile, results)

        total_time = time.time() - t_start
        print(f"[{exp_name}] DONE in {total_time:.0f}s ({len(results)} items)")

    summary = {
        "timestamp": datetime.now().isoformat(),
        "dataset_size": len(dataset),
        "experiments": [e[0] for e in experiments],
        "models": {"generator": GEN_MODEL, "critiquer": CRIT_MODEL, "reviser": REV_MODEL},
        "params": {"temperature": TEMP, "max_tokens": MAX_TOKENS},
    }
    with open(OUTDIR / "experiment_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nAll experiments complete. Results in: {OUTDIR}")


if __name__ == "__main__":
    main()
