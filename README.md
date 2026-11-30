# F1-SLAM (CS-GY 6643, Fall 2026)

Kaggle: https://www.kaggle.com/competitions/f-1-slam-cs-gy-6643-fall26

From a 5–15 s F1 onboard clip, predict the circuit, where on the lap the clip starts and ends, and the
path the car took. Data: `pxndey/csgy6643-p5` on Hugging Face (288 GB of video; kept on the NYU burst HPC
under `/scratch/ss20288/f1/data`, never in this repo).

## Layout

| Path | Contents |
|---|---|
| `src/metric.py` | Local re-implementation of the official metric |
| `analysis/` | Dataset analysis (EDA passes 1–5, video inspection) |
| `hpc/` | Slurm scripts (dataset download + sha256 check, environment build) |
| `output/research/` | Literature research: shared brief (`CONTEXT.md`), streams A–E, plan review |
| `splits/folds.csv` | Shared CV split: 1,908 laps, 5 group folds + frozen holdout (`fold = -1`) |
| `PLAN.md` | Two-track solution plan (Track A appearance, Track B motion + geometry) |

## Reproduce the analysis

```bash
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python pandas numpy scipy matplotlib pyarrow
curl -L -o data/meta.tar.gz https://huggingface.co/datasets/pxndey/csgy6643-p5/resolve/main/meta.tar.gz
mkdir -p data/meta && tar -xzf data/meta.tar.gz -C data/meta
.venv/bin/python -I analysis/eda5_budget.py data/meta
```
