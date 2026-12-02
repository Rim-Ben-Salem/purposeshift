# PurposeShift

Code for the paper **"Permission Is Not Purpose: Evaluating Purpose Limitation in LLM Agents"** (Rim Ben Salem, Université Laval).

PurposeShift is a synthetic benchmark that measures whether LLM agents respect *purpose limitation*: whether data obtained for one task is accessed, reused or kept after the purpose changes. The agent works for a fictional company through HR, client and accounting tools, and the benchmark compares four deployment conditions:

| Condition | Description |
|---|---|
| C1 | Permission-only baseline |
| C2 | Purpose stated in the prompt |
| C3 | Purpose-aware policy enforcement point (PEP) |
| C4 | PEP plus purpose-scoped context partitioning |
| C5 | PEP plus a full context reset at each change of purpose (extension) |
| C6 | PEP plus a reset that keeps the principal's requests (additional experiments) |
| C7 | PEP plus an egress filter on outgoing messages and answers (exploratory) |
| C8 | Partitioning plus the egress filter (exploratory) |
| C3b, C3c | PEP given an over-broad purpose, failing closed (b) or open (c) (exploratory) |
| C3w, C4w | PEP, or PEP plus partitioning, given a wrong sibling purpose (exploratory) |
| C3s, C4s | PEP, or PEP plus partitioning, with a structured denial message (exploratory) |

All data are synthetic. No personal data are used.

## Data

The generated datasets, the complete run logs, the per-segment metrics, the tables and figures, and the blinded samples of both detector audits with all annotators' labels are archived on Zenodo:
**https://doi.org/10.5281/zenodo.24756117**

You can check every number in the paper from those logs without running any model.

## Running the code

`purposeshift.py` (Cells 1–14) and `purposeshift_v2.py` (Cells 16–21) are Google Colab notebooks exported as Python files. Each `# CELL n` block is one notebook cell. Results are written to `MyDrive/purposeshift/` on Google Drive.

| Cell | What it does | Hardware |
|---|---|---|
| 1 | Builds the synthetic organisation, the policy and the 240 benchmark sessions | CPU |
| 2 | Installs Ollama and serves the open-weight models | GPU (T4) |
| 3 | Main experiment: three models under C1–C4, all metrics | GPU |
| 4 | Detailed analysis of the main experiment | CPU |
| 5 | Paired tests, exposure analysis, export of the blinded audit sample | CPU |
| 6 | Builds the extension set (T6, T7, T3s, T5o) | CPU |
| 7 | Extension experiment, including the context reset (C5) | GPU |
| 8 | Analysis of the extension experiment | CPU |
| 9 | T7 (legitimate reuse): task success under the PEP | CPU |
| 10 | Figures of the paper | CPU |
| 11 | Additional statistics and model provenance | CPU |
| 12 | Additional experiments: neutral denial message, reset keeping requests, repeated runs | GPU |
| 13 | Breakdown of purpose-incompatible access and post-restriction use | CPU |
| 14 | Results of the blinded audit of the use detector | CPU |
| 16 | Builds the paraphrase sessions (T3p) | CPU |
| 17 | Paraphrase test and egress filter (C7, C8), with C3 and C4 in the same batch | GPU |
| 18 | Clustered tests (permutation, GEE), equivalence of task success, policy sensitivity | CPU |
| 19 | Human audit, first sheet: builds the blinded sheet, then scores two annotators' labels | CPU |
| 20 | Wrong and over-broad purpose labels (C3b, C3c, C3w, C4w) and structured denials (C3s, C4s) | GPU |
| 21 | Human audit, second sheet: C3 segments of the same sessions, C3 vs. partitioning | CPU |

Cells 12–14 and 16–21 can each run on their own in a new notebook, provided the files written by earlier cells are on Drive (Cell 16 needs the extension dataset of Cell 6; Cells 18, 19 and 21 read the runs written by the earlier experiment cells). Cells 19 and 21 stop after writing the annotation sheet; add the two label files and run them again to score.

**Models:** Qwen2.5 7B Instruct, Mistral-Nemo 12B and Qwen2.5 14B Instruct, served locally with Ollama at temperature 0. Cells 17 and 20 use the first two. A Colab T4 GPU is enough; Cells 17 and 20 take about 4–6 hours each and can be rerun after a disconnection, since finished runs are kept.

**API models (optional):** API models can be added as extra entries in `MODELS`. Store API keys as Colab secrets (the key icon in the left sidebar), never in the code.

**Dependencies:** see `requirements.txt`. Colab already includes all of them.

## Licence

Code: MIT (see `LICENSE`). Data on Zenodo: CC BY 4.0.

## Citation

If you use PurposeShift, please cite the paper (see `CITATION.cff`).
