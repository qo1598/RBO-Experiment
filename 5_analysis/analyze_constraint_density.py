# -*- coding: utf-8 -*-
"""Analyze RBO vs Single sLLM by constraint density."""
import json, glob, os
from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path(__file__).resolve().parent.parent
AUDIT_PATH = ROOT / "4_results" / "ablation_outputs" / "rbo_pipeline_audit.jsonl"
JUDGE_DIR = ROOT / "4_results" / "ablation_judge"

density_map = {}
with open(AUDIT_PATH, "r", encoding="utf-8") as f:
    for line in f:
        obj = json.loads(line)
        sig = obj["signals"]
        density = 0
        if sig.get("f_fmt", 0) > 0: density += 1
        if sig.get("f_conc", 0) > 0: density += 1
        if sig.get("f_fact", 0) > 0: density += 1
        if sig.get("N") is not None and sig["N"] > 1: density += 1
        if sig.get("outfmt", "text") != "text": density += 1
        density_map[obj["id"]] = density

judge_files = sorted(glob.glob(str(JUDGE_DIR / "*.json")))

votes_by_id = defaultdict(list)

for jf in judge_files:
    with open(jf, "r", encoding="utf-8") as f:
        data = json.load(f)
    for item in data[:350]:
        iid = item["id"]
        eval_data = item.get("evaluation_rbo_vs_ablation", item.get("evaluation_pipeline_vs_single_os", {}))
        w = eval_data.get("winner", "")
        if w in ("A", "B", "Tie"):
            votes_by_id[iid].append(w)

def majority(votes):
    c = Counter(votes)
    if c["A"] > c["B"]: return "A"
    if c["B"] > c["A"]: return "B"
    return "Tie"

results_by_density = defaultdict(lambda: {"A": 0, "B": 0, "Tie": 0, "total": 0})

for iid, votes in votes_by_id.items():
    if iid not in density_map: continue
    d = density_map[iid]
    winner = majority(votes)
    results_by_density[d][winner] += 1
    results_by_density[d]["total"] += 1

print("=== RBO vs Baseline by Constraint Density (majority vote) ===")
print(f"{'Density':<10} {'n':<5} {'RBO(A)':<8} {'Baseline(B)':<12} {'Tie':<5} {'RBO%':<8}")
print("-" * 50)
total_a = total_b = total_t = total_n = 0
for d in sorted(results_by_density.keys()):
    r = results_by_density[d]
    n = r["total"]
    a, b, t = r["A"], r["B"], r["Tie"]
    pct = 100 * a / (a + b) if (a + b) > 0 else 0
    print(f"{d:<10} {n:<5} {a:<8} {b:<12} {t:<5} {pct:.1f}%")
    total_a += a; total_b += b; total_t += t; total_n += n

print("-" * 50)
pct_all = 100 * total_a / (total_a + total_b) if (total_a + total_b) > 0 else 0
print(f"{'All':<10} {total_n:<5} {total_a:<8} {total_b:<12} {total_t:<5} {pct_all:.1f}%")

d2plus = {"A": 0, "B": 0, "Tie": 0, "total": 0}
for d in results_by_density:
    if d >= 2:
        for k in ("A", "B", "Tie", "total"):
            d2plus[k] += results_by_density[d][k]
pct_d2 = 100 * d2plus["A"] / (d2plus["A"] + d2plus["B"]) if (d2plus["A"] + d2plus["B"]) > 0 else 0
print(f"\nDensity >= 2: n={d2plus['total']}, RBO={d2plus['A']}, Baseline={d2plus['B']}, Tie={d2plus['Tie']}, RBO%={pct_d2:.1f}%")
