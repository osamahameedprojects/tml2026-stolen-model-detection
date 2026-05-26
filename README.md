# Stolen Model Detection — Team LXXXVII

Detector for the Stolen Model Detection task (TML 2026, Assignment 2).

## Files

- `detect.py` — main detection script. Loads the target model, iterates over
  all 360 suspect models, computes six similarity signals per suspect, and
  writes `submission.csv` ranking each suspect by stealing confidence.
- `submission.py` — uploads `submission.csv` to the leaderboard server.
  Insert your own API key on the `API_KEY = "..."` line.
- `detect.sub`, `run.sh` — HTCondor submit file and launcher used on the
  Saarland HPC cluster.
- `diagnostics.csv` — per-signal scores produced by the last run, useful for
  inspecting the contribution of each signal.

## Reproducing our best leaderboard result

### 1. Directory layout

Place the following files alongside `detect.py`:
.
├── detect.py
├── submission.py
├── target_model/
│   ├── weights.safetensors
│   └── train_main_idx.json
├── suspect_models/
│   ├── *.safetensors        (360 files)
└── cifar100_data/           (auto-downloaded on first run)

`target_model/` and `suspect_models/` are downloaded from the HuggingFace
dataset `SprintML/tml26_task2`. CIFAR-100 is fetched automatically by
torchvision the first time `detect.py` runs.

### 2. Install dependencies

```bash
pip install torch torchvision safetensors numpy pandas requests
```

### 3. Run the detector

On the Saarland cluster:

```bash
condor_submit detect.sub
```

Locally (with one CUDA GPU available):

```bash
python -u detect.py
```

Runtime: roughly 60–90 minutes on a single Tesla P100. The script writes
`submission.csv` (the leaderboard file) and `diagnostics.csv` (per-signal
scores).

### 4. Submit to the leaderboard

Edit `submission.py`: set `API_KEY` to your team's key and `FILE_PATH` to the
absolute path of `submission.csv`. Then:

```bash
python submission.py
```

## Method summary

The detector combines weight-space and behavior-space evidence using a
max-of-signals fusion: any single strong piece of evidence is enough to flag
a suspect. Six signals are computed per suspect (full layer-set and FC-only
weight cosines; ModelDiff-style error agreement and overfitting-gap match;
biased-crop hard agreement and soft-label KL similarity). See the report for
full details.
