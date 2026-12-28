# AIGCTrustDetect at COLING 2027 | Shared Task 2

**Multilingual detection of LLM-generated archaic text**  
Technical materials for organizer verification. Use the official data only for participation in Shared Task 2. The raw datasets are excluded. Only load trusted checkpoints. The detector uses no external API, pretrained weights, online retrieval or additional corpus. No inference API logs apply.

## Reproduce the results

Use a fresh checkout on Windows with Python 3.14.3, CPU and the pinned dependencies. From the repository root, in PowerShell, supply the organizers' original files at the paths indicated. Keep their original encoding and bytes. Use a regular Git clone, with no line-ending conversion. Run Python without optimization flags.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe check.py selection
.\.venv\Scripts\python.exe check.py predict ..\2_test.json
~~~

The first check reconstructs five blend choices at 32 thresholds for each of four languages using saved out-of-fold model scores and fixed weights. It compares all 640 rows with the original grid and verifies the four decisions. The second check uses the 20 supplied checkpoints, processes one passage at a time and compares the generated JSON byte for byte with evidence/prediction.json. Both checks run in temporary directories.

To retain a fresh output, use a disposable copy of this repository and run the following commands after activating the environment with .\.venv\Scripts\Activate.ps1.

~~~powershell
Copy-Item .\checkpoints\*.joblib .
python evaluate_task2.py ..\2_test.json regenerated
Get-FileHash regenerated\prediction.json
~~~

Expected SHA-256 of prediction.json is
`1c39f898bc2f0f8aec5b301ffb44afb3a212532cd5921763f865179ca9f110a4`.
The frozen checkpoint replay matched all 7,031 predictions byte for byte. The threshold replay matched all 640 rows. These checks are separate from retraining. ZIP timestamps may differ.

## Refit from scratch

In a separate fresh copy with dependencies installed and the virtual environment active, place the official 2_train.json at the repository root. The training script writes model files, configuration and reports in the current directory. The frozen originals are preserved in the original checkout. Keep the test file outside training.

~~~powershell
python -u reproduce.py > refit.log 2>&1
python evaluate_task2.py ..\2_test.json regenerated
python -c "from pathlib import Path as P; assert P('regenerated/prediction.json').read_bytes() == P('evidence/prediction.json').read_bytes()"
~~~

The training pipeline validates the source hash in features.py, constructs features and splits, audits them, fits development models, selects weights and thresholds, evaluates the internal holdout and refits on all training families. verify.py tests independent inference on training texts in both orders. Numerical differences across environments can affect refits. The supplied checkpoints preserve the actual inference state.

## Evidence index

| Files | Purpose |
|---|---|
| METHOD.md | Model, objectives, split and limitations |
| logs/features.log, split.log, audit.log | Original feature counts, fold sizes and gradient checks |
| logs/style.log, sparse.log, risk.log, structure.log | Original development training output by model and fold |
| logs/blend.log, evidence/thresholds.csv, selection.json | Blend diagnostics, complete threshold search and frozen winners |
| logs/blind*.log, report.log, ablate.log | Original internal holdout and ablation runs |
| logs/verify.log, run_task2.log | Original independence checks and prediction execution record |
| logs/replay_*.log | Separate post-submission verification runs |
| evidence/*.npy | Development component outputs and source fold assignments, no raw text |
| evidence/feature_evidence.csv, audit.csv | Training-derived statistics and routing checks |
| evidence/holdout.csv, development.csv, stress.csv, intervals.csv, ablation.csv | Internal diagnostics only |
| checkpoints/, weights.json, router.json | Frozen models, blend coefficients and training-derived language router |
| SHA256SUMS.txt | File integrity manifest, excluding itself |

The original final fit jobs saved checkpoints without emitting console output. Their empty logs are omitted. The training fold logs and saved selection grid provide the execution evidence. No missing training lines have been reconstructed.

