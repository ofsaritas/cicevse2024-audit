# Auditing CICEVSE2024 — code and results (v1.0.0)

Companion code for the manuscript *"Auditing CICEVSE2024: Undocumented Data Defects, Cross-Source Synchrony, and
Leakage-Controlled Evaluation for Electric Vehicle Charger Intrusion Detection"* (Ö. F. Sarıtaş, submitted to the International
Journal of Critical Infrastructure Protection).

## Contents
| Folder | Content |
|---|---|
| `kod/` | All scripts, numbered in execution order (see below). Comments are in Turkish (ASCII). |
| `logs/` | Empty; scripts write their logs here. |
| `results/` | Every result file used in the paper: metrics, pooled predictions (`preds/*.parquet`), cluster-bootstrap intervals, run information with script SHA-256 hashes. In the GitHub repository this folder is provided as `results.zip`; unzip it at the repository root. |
| `MANIFEST.sha256` | SHA-256 of every file in this package. |

The raw CICEVSE2024 files are **not** included. Download them from the Canadian Institute for Cybersecurity
(https://www.unb.ca/cic/datasets/evse-dataset-2024.html) and place them under `data/CICEVSE2024/` with the original folder names
(`Host Events/`, `Network Traffic/`, `Power Consumption/`). Cite the dataset as required by its licence.

## Reproducing
Python 3.11; versions in `requirements.txt`. Run every command from the package root:

```
python -I -X utf8 kod/01_veri_envanteri.py      # inventory of the raw files
python -I -X utf8 kod/02a_host_parse.py         # host windows (5 s)
python -I -X utf8 kod/02b_power_windows.py      # power samples
python -I -X utf8 kod/02c_net_flows.py          # EVSE-B flows
python -I -X utf8 kod/02d_align.py              # cross-source alignment
python -I -X utf8 kod/03_split.py               # tasks, P-main and P-random folds
python -I -X utf8 kod/04_tree.py                # E1-E3 tree models (then 99_fix_metrics_csv.py, 04b_summarize.py)
python -I -X utf8 kod/05_e4_e5.py               # charging state, fusion (then 05b_summarize.py)
python -I -X utf8 kod/06_audit_d.py             # defect effects D1-D5
python -I -X utf8 kod/07_e6_e7.py               # cross-session, ablations
python -I -X utf8 kod/09_dl.py                  # deep baselines (GPU)
python -I -X utf8 kod/08_cost.py                # latency and size
python -I -X utf8 kod/10_sensitivity_old.py     # without the suspect recording
python -I -X utf8 kod/11_stats.py               # cluster-bootstrap intervals
python -I -X utf8 kod/19_sensitivity.py         # purge length and bootstrap block length sensitivity
python -I -X utf8 kod/13_repro_lit.py --dl --epochs 10   # R1-R3 published set-ups
python -I -X utf8 kod/14_repro_ext.py           # R4-R5 shortcuts and rolling features
python -I -X utf8 kod/15_method_feas.py         # shift-robust training (negative result)
python -I -X utf8 kod/16_m2_context.py          # temporal context and delayed decisions (then --seed 1..4 --methods base B0 ABi2)
python -I -X utf8 kod/12_tables.py              # tables and number macros of the paper
python -I -X utf8 kod/17_figures.py             # figures
```
Every script also accepts `--smoke` (where applicable) for a fast check. Scripts write to `results/` and `logs/`.
Paths are resolved relative to the package root (the parent of `kod/`), so the package runs as unpacked once `data/`
is in place. Running `kod/12_tables.py` and `kod/17_figures.py` writes `tex/tables/` and `tex/figures/`.

## Licence
Code: MIT (see `LICENSE`). Result files: CC BY 4.0. The CICEVSE2024 data remain under the licence of their owners.
