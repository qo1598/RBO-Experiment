# -*- coding: utf-8 -*-
"""
Phase 1 Analysis: Length-Controlled + Compute Normalization + Integrated Ablation Table
"""
import json, os
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent.parent
AUDIT_PATH = ROOT / "4_results" / "ablation_outputs" / "rbo_pipeline_audit.jsonl"
SR_PATH = ROOT / "4_results" / "ablation_outputs" / "selfrefine_outputs.jsonl"
SM_PATH = ROOT / "4_results" / "ablation_outputs" / "rbo_sm_outputs.jsonl"
FC_PATH = ROOT / "4_results" / "ablation_outputs" / "rbo_fc_outputs.jsonl"
JUDGE_DIR = ROOT / "4_results" / "ablation_judge"

def load_jsonl(path):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

print("=" * 70)
print("PHASE 1 ANALYSIS — RBO Paper")
print("=" * 70)

audit = load_jsonl(AUDIT_PATH)
sr_data = load_jsonl(SR_PATH)
sm_data = load_jsonl(SM_PATH)
fc_data = load_jsonl(FC_PATH)

audit_by_id = {item["id"]: item for item in audit}
sr_by_id = {item["id"]: item for item in sr_data}

judge_files = {}
for fname in os.listdir(JUDGE_DIR):
    if fname.endswith(".json"):
        judge_files[fname] = load_json(os.path.join(JUDGE_DIR, fname))

comparisons = {"selfrefine": [], "rbo_sm": [], "rbo_fc": []}
for fname, data in judge_files.items():
    for comp_key in comparisons:
        if comp_key in fname:
            comparisons[comp_key].append((fname, data))
            break

def get_winner_stats(judge_data_list):
    votes_by_id = defaultdict(list)
    for fname, data in judge_data_list:
        for item in data:
            winner = item["evaluation_rbo_vs_ablation"]["winner"]
            votes_by_id[item["id"]].append(winner)
    rbo_wins = ablation_wins = ties = total = 0
    for item_id, votes in votes_by_id.items():
        for v in votes:
            if v == "A": rbo_wins += 1
            elif v == "B": ablation_wins += 1
            else: ties += 1
            total += 1
    return rbo_wins, ablation_wins, ties, total

# SECTION A: LENGTH-CONTROLLED ANALYSIS
print("\n" + "=" * 70)
print("A. LENGTH-CONTROLLED ANALYSIS (RBO vs Self-Refine)")
print("=" * 70)

rbo_lengths = {item["id"]: len(item["af"]) for item in audit}
sr_lengths = {item["id"]: len(item["output"]) for item in sr_data}

sr_votes_by_id = defaultdict(list)
for fname, data in comparisons["selfrefine"]:
    for item in data:
        sr_votes_by_id[item["id"]].append(item["evaluation_rbo_vs_ablation"]["winner"])

def majority_vote(votes):
    a_count = votes.count("A")
    b_count = votes.count("B")
    if a_count > b_count: return "A"
    elif b_count > a_count: return "B"
    return "Tie"

item_majority = {iid: majority_vote(votes) for iid, votes in sr_votes_by_id.items()}

print("\n--- A-1: Win rate by SR output length quintile ---")
items_with_sr_len = [(iid, sr_lengths[iid]) for iid in sr_votes_by_id if iid in sr_lengths]
items_with_sr_len.sort(key=lambda x: x[1])
n = len(items_with_sr_len)
quintile_size = n // 5

for q in range(5):
    start = q * quintile_size
    end = (q + 1) * quintile_size if q < 4 else n
    q_items = items_with_sr_len[start:end]
    q_ids = [x[0] for x in q_items]
    q_lens = [x[1] for x in q_items]
    rbo_w = sum(1 for iid in q_ids if item_majority.get(iid) == "A")
    total_q = len(q_ids)
    rbo_pct = rbo_w / total_q * 100 if total_q > 0 else 0
    abl_w = sum(1 for iid in q_ids if item_majority.get(iid) == "B")
    tie_w = sum(1 for iid in q_ids if item_majority.get(iid) == "Tie")
    print(f"  Q{q+1} (SR len {min(q_lens):>4d}-{max(q_lens):>4d}, n={total_q:>3d}): "
          f"RBO {rbo_pct:5.1f}% | SR {abl_w/total_q*100:5.1f}% | Tie {tie_w/total_q*100:5.1f}%")

# SECTION B: COMPUTE NORMALIZATION
print("\n" + "=" * 70)
print("B. COMPUTE NORMALIZATION ANALYSIS")
print("=" * 70)

rbo_simple_params = 7.0 + 3.0
rbo_complex_params = 7.0 + 2.3 + 3.0
rbo_avg_params = 0.94 * rbo_simple_params + 0.06 * rbo_complex_params
sr_params = 7.0 * 3

print(f"\n--- B-1: Parameter-pass computation ---")
print(f"  RBO weighted average:   {rbo_avg_params:.2f}B params")
print(f"  Self-Refine (3 pass):   {sr_params:.1f}B params")
print(f"  SR/RBO compute ratio:   {sr_params/rbo_avg_params:.2f}x")

rbo_sr_wins, sr_wins, sr_ties, sr_total = get_winner_stats(comparisons["selfrefine"])
sr_rbo_pct = rbo_sr_wins / sr_total * 100
sr_abl_pct = sr_wins / sr_total * 100

rbo_lens_list = [rbo_lengths[iid] for iid in sr_votes_by_id if iid in rbo_lengths]
sr_lens_list = [sr_lengths[iid] for iid in sr_votes_by_id if iid in sr_lengths]

avg_rbo_tokens = sum(rbo_lens_list) / len(rbo_lens_list) / 3.5
avg_sr_tokens = sum(sr_lens_list) / len(sr_lens_list) / 3.5

rbo_flops = 2 * rbo_avg_params * 1e9 * avg_rbo_tokens
sr_flops = 2 * sr_params * 1e9 * avg_sr_tokens

print(f"\n--- B-2: FLOPs estimation ---")
print(f"  SR/RBO FLOPs ratio:     {sr_flops/rbo_flops:.2f}x")

# SECTION C: INTEGRATED ABLATION TABLE
print("\n" + "=" * 70)
print("C. INTEGRATED ABLATION TABLE")
print("=" * 70)

print("\n--- C-1: Aggregated win rates ---")
print(f"{'Comparison':<20s} {'RBO%':>7s} {'Abl%':>7s} {'Tie%':>7s} {'N':>6s}")
print("-" * 50)
for comp_key, label in [("selfrefine", "vs Self-Refine"), ("rbo_sm", "vs RBO-SM"), ("rbo_fc", "vs RBO-FC")]:
    rw, aw, tw, tot = get_winner_stats(comparisons[comp_key])
    print(f"{label:<20s} {rw/tot*100:6.1f}% {aw/tot*100:6.1f}% {tw/tot*100:6.1f}% {tot:>6d}")

print("\n" + "=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)
