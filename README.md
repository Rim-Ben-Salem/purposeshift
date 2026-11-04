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

All data are synthetic. No personal data are used.

## Data

The generated datasets, the complete run logs, the per-segment metrics, the tables and figures, and the blinded detector audit are archived on Zenodo:
**https://doi.org/10.5281/zenodo.23960248**

You can check every number in the paper from those logs without running any model.

## Running the code

`purposeshift.py` is a Google Colab notebook exported as one file. Each `# CELL n` block is one notebook cell. Results are written to `MyDrive/purposeshift/` on Google Drive.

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

Cells 12–14 can each run on their own in a new notebook. The other cells assume the earlier ones have run.

**Models:** Qwen2.5 7B Instruct, Mistral-Nemo 12B and Qwen2.5 14B Instruct, served locally with Ollama at temperature 0. A free Colab T4 GPU is enough.

**API models (optional):** API models can be added as extra entries in `MODELS`. Store API keys as Colab secrets (the key icon in the left sidebar), never in the code.

**Dependencies:** see `requirements.txt`. Colab already includes all of them.

## Licence

Code: MIT (see `LICENSE`). Data on Zenodo: CC BY 4.0.

## Citation

If you use PurposeShift, please cite the paper (see `CITATION.cff`).
