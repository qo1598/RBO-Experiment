# RBO-Experiment

**Data and code for:** *"When Does Role-Based Orchestration Help Small Language Model Agents? A Boundary-Condition Analysis"*

Gukhwan Bae & Youngho Lee — Department of Computer Education, Daegu National University of Education

Submitted to *Applied Intelligence* (Springer, SCIE Q2)

---

## Overview

Role-Based Orchestration (RBO) assigns explicit roles — Generator, Critiquer, Reviser — to heterogeneous small language models (sLLMs; 3–7B parameters) and coordinates them through a rule-based Adaptive Controller and Validator.

This repository contains all data, experiment scripts, evaluation results, and analysis code needed to reproduce every result in the paper.

### Key Findings

| Finding | Detail |
|---------|--------|
| Aggregate vs GPT-4o | RBO does **not** surpass GPT-4o (*p* = 0.384) |
| High-constraint tasks (density ≥ 2) | Approaches parity (*p* = 0.500, *n* = 46) at ~1/10th FLOPs |
| Adaptive routing value | 73.4% win rate over force-complex (RBO-FC) |
| Validator importance | Removing it drops performance by 14.7 pp |
| Capability matching | 7B Reviser improves +16.0 pp over 3B Reviser |

---

## Repository Structure

The directory numbers follow the paper's experimental flow.

```
RBO-Experiment/
│
├── 1_data/                          # §4 Experimental Setup — Datasets
│   ├── ablation_350/                # 350 Korean instruction-following items
│   │   ├── instructions_350.json    #   Task instructions (7 categories)
│   │   └── categories_350.csv       #   Category mapping per item
│   ├── kmmlu_150/                   # KMMLU generalization subset
│   │   ├── kmmlu_instructions_150.json
│   │   └── kmmlu_raw.json           #   Full KMMLU download (15 domains)
│   └── ifeval_ko_150/               # IFEval-Ko generalization subset
│       ├── ifeval_ko_150.json
│       └── ifeval_ko_raw.json
│
├── 2_pipeline/                      # §3 RBO Framework — Core Pipeline
│   ├── run_ablation_experiments.py  #   SR / SM / FC ablation variants
│   ├── generate_responses_relaxed.py #  Phase 2: Relaxed Validator variant
│   ├── run_generalization_rbo.py    #   KMMLU & IFEval-Ko with RBO
│   ├── baselines/
│   │   ├── run_kmmlu_gpt4o.py       #   GPT-4o baseline (KMMLU)
│   │   └── run_ifeval_gpt4o.py      #   GPT-4o baseline (IFEval-Ko)
│   ├── data_preparation/
│   │   └── download_kmmlu.py        #   Download KMMLU from HuggingFace
│   └── notebooks/
│       ├── Phase2_RBO_Relaxed.ipynb  #   Colab: Relaxed Validator (GPU)
│       └── Phase3_RBO_7B_Reviser.ipynb # Colab: 7B Reviser variant (GPU)
│
├── 3_evaluation/                    # §4.3 LLM-as-a-Judge Protocol
│   ├── run_ablation_judge.py        #   3 judges × 3 variants × 2 reps = 18 files
│   └── run_judge_relaxed.py         #   Phase 2/3 judge: RBO-Relaxed vs GPT-4o
│
├── 4_results/                       # §5 Results — All Outputs & Judgments
│   ├── ablation_outputs/            #   RBO original + SR + SM + FC + GO + audit
│   ├── ablation_judge/              #   18 pairwise judgment JSON files
│   ├── generalization_outputs/      #   KMMLU & IFEval: RBO + GPT-4o outputs
│   ├── generalization_judge/        #   KMMLU & IFEval judge results
│   └── phase2_3/                    #   Relaxed + 7B-Reviser outputs & judges
│
├── 5_analysis/                      # §5–6 Analysis Scripts
│   ├── analyze_judge_results.py     #   Ablation win rates (Table 2–3)
│   ├── phase1_analysis.py           #   Length-controlled + compute analysis
│   ├── analyze_constraint_density.py #  Constraint density breakdown (Fig. 3)
│   └── generate_figures.py          #   Publication-quality figures (Fig. 1–4)
│
├── figures/                         #   Pre-generated paper figures
│
├── requirements.txt
├── LICENSE (MIT)
└── README.md
```

---

## Models Used

| Role | Model | Parameters | Source |
|------|-------|-----------|--------|
| Generator | A.X 4.0 Light | 7B | Korean fine-tuned, GGUF |
| Critiquer | Midm 2.0 Mini Instruct | 2.3B | Korean instruction model, GGUF |
| Reviser | HyperCLOVA X | 3B | Naver, GGUF |
| Reviser (Phase 3) | A.X 4.0 Light | 7B | Same as Generator |
| Baseline | GPT-4o | — | OpenAI API |

All local models run via [Ollama](https://ollama.ai/) on a single consumer GPU.

---

## Datasets

| Dataset | Items | Purpose | Section |
|---------|-------|---------|---------|
| Ablation 350 | 350 | Main ablation study (7 categories) | §5.1 |
| KMMLU 150 | 150 | Generalization (15 academic domains) | §5.3 |
| IFEval-Ko 150 | 150 | Generalization (instruction following) | §5.3 |

**Categories** (Ablation 350): Brainstorming, Classification, Closed QA, Generation, Information Extraction, Open QA, Summarization

---

## Experiment Configurations

### Ablation Study (§5.1, 7 configurations)

| Config | Description | Key Result |
|--------|-------------|------------|
| **RBO** (full) | G(7B) → Controller → C(2.3B) → R(3B) → Validator | Baseline |
| **Self-Refine (SR)** | Single 7B model: generate → self-critique → self-revise | SR wins 74.5% |
| **RBO-SM** | Same model (7B) for all G/C/R roles | Tie at 46.9% vs 46.6% |
| **RBO-FC** | Force all items through full G→C→R→V path | RBO wins 73.4% |
| **RBO-GO** | Generator-Only (no orchestration) | SR wins 67.9% |
| **RBO-Relaxed** | Remove Length/NEI validators | GPT-4o wins 75.0% |
| **RBO-7B-Rev** | 7B Reviser instead of 3B | GPT-4o wins 57.6% |

### Evaluation Protocol

- **Judges**: Claude Sonnet 4, Gemini 2.5 Pro, Grok 4
- **Format**: Pairwise comparison (A vs B) with Korean judge prompt
- **Replications**: 2 per judge × 3 judges = 6 judgments per item per comparison
- **Total**: 7,700+ pairwise judgments

---

## Reproduction Guide

### Prerequisites

```bash
pip install -r requirements.txt
```

For local model experiments:
- [Ollama](https://ollama.ai/) installed and running
- Models downloaded: `A.X-4.0-Light-Q5_K_M.gguf`, `Midm-2.0-Mini-Instruct-Q5_K_M`, `hyperclova-3b-Q4_K_M`

For judge / baseline experiments, set API keys:
```bash
export ANTHROPIC_API_KEY="sk-ant-..."
export GEMINI_API_KEY="AIza..."
export GROK_API_KEY="xai-..."
export OPENAI_API_KEY="sk-proj-..."
```

### Step-by-step Reproduction

**Step 1: Data** — Datasets are provided in `1_data/`. To re-download KMMLU:
```bash
python 2_pipeline/data_preparation/download_kmmlu.py
```

**Step 2: Run RBO Pipeline** — Generate outputs for all ablation variants:
```bash
python 2_pipeline/run_ablation_experiments.py
```

For Phase 2 (Relaxed Validator):
```bash
python 2_pipeline/generate_responses_relaxed.py
```

For Phase 3 (7B Reviser), use the Colab notebooks in `2_pipeline/notebooks/`.

For generalization experiments:
```bash
python 2_pipeline/run_generalization_rbo.py --dataset kmmlu
python 2_pipeline/run_generalization_rbo.py --dataset ifeval
```

**Step 3: Run Baselines** — GPT-4o outputs:
```bash
python 2_pipeline/baselines/run_kmmlu_gpt4o.py
python 2_pipeline/baselines/run_ifeval_gpt4o.py
```

**Step 4: LLM-as-a-Judge Evaluation**:
```bash
python 3_evaluation/run_ablation_judge.py
python 3_evaluation/run_judge_relaxed.py claude
python 3_evaluation/run_judge_relaxed.py gemini
```

**Step 5: Analysis** — Reproduce all tables and figures:
```bash
python 5_analysis/analyze_judge_results.py      # Table 2-3
python 5_analysis/phase1_analysis.py             # Table 4 + compute
python 5_analysis/analyze_constraint_density.py  # Fig. 3
python 5_analysis/generate_figures.py            # Fig. 1-4
```

### Using Pre-computed Results

All experiment outputs and judge results are included in `4_results/`. You can skip Steps 2–4 and directly run Step 5 to reproduce the analysis.

---

## Citation

```bibtex
@article{bae2025rbo,
  title={When Does Role-Based Orchestration Help Small Language Model Agents? A Boundary-Condition Analysis},
  author={Bae, Gukhwan and Lee, Youngho},
  journal={Applied Intelligence},
  year={2025},
  note={Under review}
}
```

---

## License

MIT License. See [LICENSE](LICENSE) for details.
