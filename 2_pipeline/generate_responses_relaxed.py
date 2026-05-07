# -*- coding: utf-8 -*-
"""
Phase 2: RBO-Relaxed — Validator with Length/NEI rules disabled.
Schema and Count validation are kept. Runs on 350 items.

Requirements:
  - Ollama running locally
  - Models: A.X-4.0-Light, Midm-2.0-Mini-Instruct, HyperCLOVA-3B
"""
import re, json, argparse, os, time, requests
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from tqdm import tqdm

# -----------------------------
# Paths
# -----------------------------
ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / "1_data" / "ablation_350" / "instructions_350.json"
OUTDIR = ROOT / "4_results" / "phase2_3"

GENERATOR_MODEL = "A.X-4.0-Light-Q5_K_M.gguf"
CRITIQUER_MODEL = "Midm-2.0-Mini-Instruct-Q5_K_M"
REVISER_MODEL   = "hyperclova-3b-Q4_K_M"

# -----------------------------
# Adaptive Controller
# -----------------------------
FMT_RE = re.compile(r"(json|표로|테이블|불릿|목록|리스트|yaml|csv|형식|포맷)", re.I)
COUNT_RE = re.compile(r"\b(\d+)\s*(개|가지|문장|단계)\b")
CONC_RE = re.compile(r"(한\s*문장|짧게|간결|정답만|설명\s*하지\s*마)", re.I)
NUMBER_RE = re.compile(r"[-+]?\d+(?:[.,]\d+)?")
FACT_KEYWORDS_RE = re.compile(r"(법률|조항|통계|화학식|근거|정확히|연도)", re.I)

def detect_signals(instruction: str) -> Dict[str, int]:
    f_fmt = 1 if (FMT_RE.search(instruction) or COUNT_RE.search(instruction)) else 0
    f_conc = 1 if CONC_RE.search(instruction) else 0
    f_fact = 1 if FACT_KEYWORDS_RE.search(instruction) else 0
    mN = COUNT_RE.search(instruction)
    N = int(mN.group(1)) if mN else None
    if re.search(r"json", instruction, re.I): outfmt = "json"
    elif re.search(r"(불릿|목록|리스트|bullet)", instruction, re.I): outfmt = "bullets"
    else: outfmt = "text"
    return {"f_fmt": f_fmt, "f_conc": f_conc, "f_fact": f_fact, "N": N, "outfmt": outfmt}

def decide_M(signals: Dict[str, int]) -> Dict[str, object]:
    f_fmt, f_conc, f_fact = signals["f_fmt"], signals["f_conc"], signals["f_fact"]
    fs = "high" if f_fmt else "low"
    if f_fact or f_conc: vb = "answer"
    elif not any([f_fmt, f_conc, f_fact]): vb = "brief"
    else: vb = "normal"
    fc = 1 if f_fact else 0
    if vb == "answer": L = 1
    elif vb == "brief": L = 5
    else: L = 10
    return {"fs": fs, "vb": vb, "fc": fc, "L": L}

SIMPLE_VERBS = re.compile(r"(누가|무엇을|언제|어디서|요약|분류|다시 써|바꿔|정의|목록|만들어|생성)", re.I)
COMPLEX_VERBS = re.compile(r"(논거를 구성|이유를 설명|분석하|이야기를 작성|계획을 세워|규칙을 만들어|비교)", re.I)

def classify_task(instruction: str, signals: Dict) -> Tuple[str, int]:
    score = 0
    if COMPLEX_VERBS.search(instruction): score += 2
    if SIMPLE_VERBS.search(instruction): score -= 1
    if signals.get('f_conc'): score -= 2
    if signals.get('f_fmt') and signals.get('N') is not None and signals['N'] > 3: score += 1
    task_type = "Complex" if score >= 1 else "Simple"
    return task_type, score

# -----------------------------
# Validator — RELAXED: length and NEI always pass
# -----------------------------
def is_json_like(s: str) -> bool:
    s = s.strip()
    return (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]"))

def count_bullets(s: str) -> int:
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    return sum(1 for ln in lines if re.match(r"^[-*•]\s+", ln))

def val_schema(answer: str, outfmt: str, fs: str) -> bool:
    if fs != "high": return True
    if outfmt == "json": return is_json_like(answer)
    if outfmt == "bullets": return count_bullets(answer) > 0
    return True

def val_count(answer: str, N: Optional[int], outfmt: str) -> bool:
    if N is None: return True
    if outfmt == "bullets": return count_bullets(answer) == N
    tokens = [t for t in re.split(r"[\n;]+", answer) if t.strip()]
    return len(tokens) == N

def val_length(answer: str, L: int, outfmt: str, N: Optional[int]) -> bool:
    return True  # RELAXED

def val_nei(answer: str, input_text: str, fc: int) -> bool:
    return True  # RELAXED

def answer_validator(answer: str, input_text: str, M: Dict, signals: Dict) -> Tuple[bool, Dict]:
    checks = {
        "schema": val_schema(answer, signals["outfmt"], M["fs"]),
        "count":  val_count(answer, signals["N"], signals["outfmt"]),
        "length": val_length(answer, M["L"], signals["outfmt"], signals["N"]),
        "nei":    val_nei(answer, input_text or "", M["fc"]),
    }
    return all(checks.values()), checks

# -----------------------------
# Prompts
# -----------------------------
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
REVISER_RETRY_USER_TMPL = """[I: 지시문]
{instruction}

[실패한 이전 답변(A1)]
{failed_answer}

[실패 사유]
{validation_errors}

[모드]
fs={fs}, vb={vb}, fc={fc}, outfmt={outfmt}, N={N}

[과업]
너의 이전 답변(A1)은 위 '실패 사유' 때문에 검증에 실패했다. 다른 부분은 그대로 유지하되, 이 문제점들만 수정하여 새로운 최종 답변(A2)을 작성하라. 메타 설명 없이 A2 본문만 출력.
"""

# -----------------------------
# Ollama HTTP
# -----------------------------
class OllamaHTTP:
    def __init__(self, host="http://localhost:11434", temperature=0.7, num_predict=1024):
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
        try:
            r = self.sess.post(url, json=payload, timeout=600)
            r.raise_for_status()
            return (r.json().get("response") or "").strip()
        except Exception as e:
            raise RuntimeError(f"Ollama HTTP failed ({model}): {e}")

def read_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def write_jsonl(path: Path, rows: List[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

# -----------------------------
# Pipeline (same structure, Validator relaxed)
# -----------------------------
def lite_workflow(ollama, gen_model, rev_model, instruction, input_text, M, signals):
    d0 = ollama.generate(gen_model, GENERATOR_USER_TMPL.format(
        instruction=instruction, input=input_text or "", **M, **signals
    ))
    af = ollama.generate(rev_model, REVISER_USER_TMPL.format(
        instruction=instruction, draft=d0, critique_tuples="[]", **M, **signals
    ))
    ok, checks = answer_validator(af, input_text, M, signals)
    return {"af": af, "d0": d0, "cr": "LITE_WORKFLOW_SKIPPED", "validator_first": checks, "validated": ok}

def full_workflow(ollama, gen_model, crit_model, rev_model, instruction, input_text, M, signals):
    d0 = ollama.generate(gen_model, GENERATOR_USER_TMPL.format(
        instruction=instruction, input=input_text or "", **M, **signals
    ))
    cr_text = ollama.generate(crit_model, CRITIQUER_USER_TMPL.format(
        instruction=instruction, draft=d0, **M, **signals
    ))
    a1 = ollama.generate(rev_model, REVISER_USER_TMPL.format(
        instruction=instruction, draft=d0, critique_tuples=cr_text, **M, **signals
    ))
    ok1, checks1 = answer_validator(a1, input_text, M, signals)

    if ok1:
        return {"af": a1, "d0": d0, "cr": cr_text, "validator_first": checks1, "validated": True}

    error_str = json.dumps({k: v for k, v in checks1.items() if not v}, ensure_ascii=False)
    a2 = ollama.generate(rev_model, REVISER_RETRY_USER_TMPL.format(
        instruction=instruction, failed_answer=a1, validation_errors=error_str, **M, **signals
    ))
    ok2, checks2 = answer_validator(a2, input_text, M, signals)

    return {
        "af": a2, "d0": d0, "cr": cr_text,
        "a1_failed": a1, "validator_first": checks1,
        "validator_second": checks2, "validated": ok2
    }

def rbc_pipeline(ollama, gen_model, crit_model, rev_model, instruction, input_text):
    signals = detect_signals(instruction)
    M = decide_M(signals)
    task_type, complexity_score = classify_task(instruction, signals)

    if task_type == 'Simple':
        result = lite_workflow(ollama, gen_model, rev_model, instruction, input_text, M, signals)
    else:
        result = full_workflow(ollama, gen_model, crit_model, rev_model, instruction, input_text, M, signals)

    result.update({"signals": signals, "M": M, "task_type": task_type, "complexity_score": complexity_score})
    return result

# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(DATASET_PATH))
    ap.add_argument("--outdir", default=str(OUTDIR))
    args = ap.parse_args()

    ds = read_json(Path(args.dataset))
    ollama = OllamaHTTP(host=os.environ.get("OLLAMA_HOST", "http://localhost:11434"), temperature=0.7)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    outfile = outdir / "rbo_relaxed_outputs.jsonl"
    audit_file = outdir / "rbo_relaxed_audit.jsonl"

    done_ids = set()
    rbc_out, audit_out = [], []
    if outfile.exists():
        with open(outfile, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    rbc_out.append(item)
                    done_ids.add(item["id"])
    if audit_file.exists():
        with open(audit_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    audit_out.append(json.loads(line))

    remaining = [item for item in ds if item.get("id") not in done_ids]
    print(f"[RBO-Relaxed] Total: {len(ds)}, Done: {len(done_ids)}, Remaining: {len(remaining)}")

    for item in tqdm(remaining, desc="RBO-Relaxed (no length/NEI)"):
        iid = item.get("id")
        instruction = item.get("instruction", "")
        inp = item.get("input", "")

        try:
            pipe_result = rbc_pipeline(ollama, GENERATOR_MODEL, CRITIQUER_MODEL, REVISER_MODEL, instruction, inp)
            rbc_out.append({"id": iid, "answer": pipe_result["af"]})
            audit_out.append({"id": iid, **pipe_result})
        except Exception as e:
            rbc_out.append({"id": iid, "answer": f"[ERROR] {e}"})
            audit_out.append({"id": iid, "error": str(e)})

        write_jsonl(outfile, rbc_out)
        write_jsonl(audit_file, audit_out)

    print(f"Done. RBO-Relaxed outputs saved to {outfile}")

if __name__ == "__main__":
    main()
