# -*- coding: utf-8 -*-
"""Generate publication-quality figures for the RBO paper."""
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIGDIR = ROOT / "figures"
FIGDIR.mkdir(exist_ok=True)

plt.rcParams.update({
    'font.size': 9, 'font.family': 'serif',
    'axes.labelsize': 10, 'axes.titlesize': 10,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'legend.fontsize': 8, 'figure.dpi': 300,
    'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.05,
})

# Figure 1: Ablation Results Bar Chart
fig, ax = plt.subplots(figsize=(5.5, 3.2))
configs = ['RBO vs SR', 'GO vs SR', 'RBO vs SM', 'RBO vs FC', 'REL vs GPT-4o', '7B-R vs GPT-4o']
a_pct = [23.1, 27.6, 46.9, 73.4, 23.7, 39.7]
b_pct = [74.5, 67.9, 46.6, 20.2, 75.0, 57.6]

x = np.arange(len(configs))
width = 0.55
ax.barh(x, a_pct, width, color='#2196F3', label='System A (RBO/GO/REL/7B-R)')
ax.barh(x, [-b for b in b_pct], width, color='#F44336', label='System B (SR/SM/FC/GPT-4o)')
ax.axvline(0, color='black', linewidth=0.8)
for i, (a, b) in enumerate(zip(a_pct, b_pct)):
    ax.text(a + 1.5, i, f'{a:.1f}%', va='center', fontsize=7, color='#1565C0')
    ax.text(-b - 1.5, i, f'{b:.1f}%', va='center', ha='right', fontsize=7, color='#C62828')
ax.set_yticks(x); ax.set_yticklabels(configs)
ax.set_xlabel('Win Rate (%)'); ax.set_xlim(-90, 90)
ax.set_title('Ablation Study: Pairwise Win Rates')
ax.legend(loc='lower right', framealpha=0.9); ax.invert_yaxis()
plt.tight_layout(); plt.savefig(FIGDIR / 'ablation-barplot.png'); plt.close()
print("1/4 ablation-barplot.png done")

# Figure 2: Constraint Density vs Win Rate
fig, ax = plt.subplots(figsize=(4.5, 3.0))
densities = [0, 1, 2, 3]
win_rates = [36.2, 30.0, 48.5, 57.1]
n_items = [292, 12, 39, 7]
colors = ['#90CAF9', '#64B5F6', '#1E88E5', '#0D47A1']
ax.bar(densities, win_rates, color=colors, edgecolor='black', linewidth=0.5, width=0.6)
ax.axhline(50, color='red', linestyle='--', linewidth=1.0, label='Parity ($p=0.5$)')
ax.axhline(38.4, color='gray', linestyle=':', linewidth=1.0, label='Aggregate ($p=0.384$)')
for i, (d, w, n) in enumerate(zip(densities, win_rates, n_items)):
    ax.text(d, w + 1.5, f'{w:.1f}%', ha='center', fontsize=8, fontweight='bold')
    ax.text(d, w - 4, f'n={n}', ha='center', fontsize=7, color='white' if w > 40 else 'black')
ax.set_xlabel('Constraint Density (number of active signals)')
ax.set_ylabel('RBO Win Rate vs GPT-4o (%)')
ax.set_xticks(densities); ax.set_ylim(0, 70)
ax.set_title('Win Rate Increases with Constraint Density')
ax.legend(loc='upper left', framealpha=0.9)
plt.tight_layout(); plt.savefig(FIGDIR / 'constraint-density.png'); plt.close()
print("2/4 constraint-density.png done")

# Figure 3: Length-Controlled Analysis
fig, ax = plt.subplots(figsize=(4.5, 3.0))
quintiles = ['Q1\n(shortest)', 'Q2', 'Q3', 'Q4', 'Q5\n(longest)']
rbo_win = [41.4, 28.6, 22.9, 7.1, 4.3]
x = np.arange(len(quintiles))
bars = ax.bar(x, rbo_win, color='#42A5F5', edgecolor='black', linewidth=0.5, width=0.6)
for bar, val in zip(bars, rbo_win):
    intensity = val / 50.0
    bar.set_facecolor(plt.cm.Blues(0.3 + 0.6 * intensity))
ax.axhline(23.1, color='red', linestyle='--', linewidth=1.0, label='Raw aggregate (23.1%)')
for i, v in enumerate(rbo_win):
    ax.text(i, v + 1.2, f'{v:.1f}%', ha='center', fontsize=8, fontweight='bold')
ax.set_xticks(x); ax.set_xticklabels(quintiles)
ax.set_xlabel('Self-Refine Output Length Quintile')
ax.set_ylabel('RBO Win Rate vs Self-Refine (%)')
ax.set_ylim(0, 52)
ax.set_title('Length-Controlled Analysis:\nVerbosity Bias Inflates SR Advantage')
ax.legend(loc='upper right', framealpha=0.9)
plt.tight_layout(); plt.savefig(FIGDIR / 'length-controlled.png'); plt.close()
print("3/4 length-controlled.png done")

# Figure 4: Category-Level Comparison
fig, ax = plt.subplots(figsize=(5.5, 3.5))
categories = ['Brain-\nstorming', 'Classif.', 'Closed\nQA', 'Gener-\nation', 'Info.\nExtract', 'Open\nQA', 'Summ.']
rbo_vals = [53.3, 32.6, 46.8, 16.7, 38.8, 42.9, 38.3]
rel_vals = [31.0, 20.0, 28.0, 9.0, 25.0, 33.0, 20.0]
sevb_vals = [51.0, 33.0, 47.0, 19.0, 49.0, 38.0, 41.0]
x = np.arange(len(categories)); width = 0.25
ax.bar(x - width, rbo_vals, width, label='RBO (original)', color='#1976D2', edgecolor='black', linewidth=0.4)
ax.bar(x, rel_vals, width, label='Relaxed (no Validator)', color='#E53935', edgecolor='black', linewidth=0.4)
ax.bar(x + width, sevb_vals, width, label='7B-Reviser', color='#43A047', edgecolor='black', linewidth=0.4)
ax.axhline(50, color='gray', linestyle='--', linewidth=0.8, alpha=0.7)
ax.set_xticks(x); ax.set_xticklabels(categories)
ax.set_ylabel('Win Rate vs GPT-4o (%)')
ax.set_ylim(0, 62)
ax.set_title('Ablation Comparison by Category')
ax.legend(loc='upper right', framealpha=0.9, ncol=1)
plt.tight_layout(); plt.savefig(FIGDIR / 'ablation-category.png'); plt.close()
print("4/4 ablation-category.png done")

print("\nAll figures generated successfully!")
