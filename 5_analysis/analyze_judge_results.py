# -*- coding: utf-8 -*-
"""Analyze all 18 judge result files for ablation experiments."""
import json, os
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parent.parent
JUDGE_DIR = ROOT / "4_results" / "ablation_judge"

comparisons = ["selfrefine", "rbo_sm", "rbo_fc"]
judges = ["claude", "gemini", "grok"]
reps = ["1차", "2차"]

results = {}

for comp in comparisons:
    for judge in judges:
        for rep in reps:
            fname = f"judge_{comp}({judge})_{rep}.json"
            fpath = JUDGE_DIR / fname
            if not fpath.exists():
                print(f"MISSING: {fname}")
                continue
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)

            winners = []
            for item in data:
                ev = item.get("evaluation_rbo_vs_ablation", {})
                w = ev.get("winner", "").strip().upper()
                winners.append(w)

            key = (comp, judge, rep)
            results[key] = Counter(winners)

# 1. Per-file summary
print("=" * 80)
print("1. PER-FILE SUMMARY (A=RBO wins, B=Ablation wins, TIE)")
print("=" * 80)
print(f"{'File':<45} {'A(RBO)':>8} {'B(Abl)':>8} {'Tie':>6} {'Total':>6} {'RBO%':>7}")
print("-" * 80)

for comp in comparisons:
    for judge in judges:
        for rep in reps:
            key = (comp, judge, rep)
            if key not in results: continue
            c = results[key]
            a = c.get("A", 0)
            b = c.get("B", 0)
            tie = c.get("TIE", 0)
            total = a + b + tie
            rbo_pct = a / total * 100 if total > 0 else 0
            label = f"judge_{comp}({judge})_{rep}"
            print(f"{label:<45} {a:>8} {b:>8} {tie:>6} {total:>6} {rbo_pct:>6.1f}%")
    print()

# 2. Aggregated by comparison
print("=" * 80)
print("2. AGGREGATED BY COMPARISON (all judges & reps combined)")
print("=" * 80)
print(f"{'Comparison':<20} {'A(RBO)':>8} {'B(Abl)':>8} {'Tie':>6} {'Total':>6} {'RBO%':>7} {'Abl%':>7}")
print("-" * 70)

for comp in comparisons:
    a_total = b_total = tie_total = 0
    for judge in judges:
        for rep in reps:
            key = (comp, judge, rep)
            if key not in results: continue
            c = results[key]
            a_total += c.get("A", 0)
            b_total += c.get("B", 0)
            tie_total += c.get("TIE", 0)
    total = a_total + b_total + tie_total
    rbo_pct = a_total / total * 100 if total > 0 else 0
    abl_pct = b_total / total * 100 if total > 0 else 0
    print(f"{comp:<20} {a_total:>8} {b_total:>8} {tie_total:>6} {total:>6} {rbo_pct:>6.1f}% {abl_pct:>6.1f}%")

# 3. Cross-table: comparison x judge (RBO win %)
print()
print("=" * 80)
print("3. RBO WIN RATE (%) - Comparison x Judge")
print("=" * 80)
print(f"{'Comparison':<20} {'claude':>10} {'gemini':>10} {'grok':>10} {'Average':>10}")
print("-" * 60)

for comp in comparisons:
    row = []
    for judge in judges:
        a_total = b_total = tie_total = 0
        for rep in reps:
            key = (comp, judge, rep)
            if key not in results: continue
            c = results[key]
            a_total += c.get("A", 0)
            b_total += c.get("B", 0)
            tie_total += c.get("TIE", 0)
        total = a_total + b_total + tie_total
        rbo_pct = a_total / total * 100 if total > 0 else 0
        row.append(rbo_pct)
    avg = sum(row) / len(row) if row else 0
    print(f"{comp:<20} {row[0]:>9.1f}% {row[1]:>9.1f}% {row[2]:>9.1f}% {avg:>9.1f}%")

# 4. Per-category breakdown
print()
print("=" * 80)
print("4. PER-CATEGORY BREAKDOWN (all judges & reps)")
print("=" * 80)

for comp in comparisons:
    cat_counts = defaultdict(lambda: {"A": 0, "B": 0, "TIE": 0})
    for judge in judges:
        for rep in reps:
            fname = f"judge_{comp}({judge})_{rep}.json"
            fpath = JUDGE_DIR / fname
            if not fpath.exists(): continue
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            for item in data:
                cat = item.get("category", "Unknown")
                ev = item.get("evaluation_rbo_vs_ablation", {})
                w = ev.get("winner", "").strip().upper()
                if w in ("A", "B", "TIE"):
                    cat_counts[cat][w] += 1

    print(f"\n--- {comp} ---")
    print(f"{'Category':<30} {'A(RBO)':>8} {'B(Abl)':>8} {'Tie':>6} {'Total':>6} {'RBO%':>7}")
    print("-" * 70)
    for cat in sorted(cat_counts.keys()):
        c = cat_counts[cat]
        total = c["A"] + c["B"] + c["TIE"]
        rbo_pct = c["A"] / total * 100 if total > 0 else 0
        print(f"{cat:<30} {c['A']:>8} {c['B']:>8} {c['TIE']:>6} {total:>6} {rbo_pct:>6.1f}%")

# 5. Inter-rep consistency
print()
print("=" * 80)
print("5. INTER-REP CONSISTENCY (1차 vs 2차 agreement rate)")
print("=" * 80)

for comp in comparisons:
    for judge in judges:
        f1 = JUDGE_DIR / f"judge_{comp}({judge})_1차.json"
        f2 = JUDGE_DIR / f"judge_{comp}({judge})_2차.json"
        if not f1.exists() or not f2.exists(): continue
        with open(f1, "r", encoding="utf-8") as f:
            d1 = json.load(f)
        with open(f2, "r", encoding="utf-8") as f:
            d2 = json.load(f)

        agree = 0
        total = min(len(d1), len(d2))
        for i in range(total):
            w1 = d1[i].get("evaluation_rbo_vs_ablation", {}).get("winner", "").strip().upper()
            w2 = d2[i].get("evaluation_rbo_vs_ablation", {}).get("winner", "").strip().upper()
            if w1 == w2:
                agree += 1
        pct = agree / total * 100 if total > 0 else 0
        print(f"  {comp}({judge}): {agree}/{total} = {pct:.1f}%")

print("\nDone.")
