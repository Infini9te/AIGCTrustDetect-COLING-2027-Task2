# Kyutech-Archaic | AIGCTrustDetect at COLING 2027

**Shared Task 2 · Multilingual LLM-generated archaic text detection**

A human passage and its five generated variants share a source. We keep them together during validation, learn from their differences during training, and classify each new passage independently. The detector covers Ancient Greek, Old Arabic, Classical Chinese and Latin.

[Mathematical method](METHOD.md) · [Threshold search](evidence/thresholds.csv) · [Execution logs](logs/) · [Test predictions](evidence/prediction.json) · [Task rules](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track2)

## What reviewers can verify

| Check | Evidence | Result |
|---|---|---|
| Recompute selection from saved development scores and weights | [Selection replay](logs/replay_selection.log) | All 640 evaluations and four chosen configurations matched |
| Repeat single-passage inference with the frozen models | [Prediction replay](logs/replay_prediction.log) | All 7,031 test predictions matched the archived JSON byte for byte |
| Compare with a raw character SVM on the internal holdout | [Full comparison](evidence/holdout.csv) | Pooled macro-F1 rose from 0.97267 to 0.99050 |

**Evaluation scope.** The replay verifies the output file. Official test labels and a verified leaderboard macro-F1 are unavailable here. All performance comparisons below use the official training set only.

## Why the design matters

Randomly separating related passages can reward familiarity with a source. Grouped validation keeps each family intact. A second problem is class balance. A detector tuned to five generations per human might behave differently when both classes are equally frequent. We score five candidate ensembles under both ratios in each of four development blocks. The selection rule rewards average macro-F1 and penalizes weak performance in the worst setting. No test distribution is estimated.

~~~mermaid
flowchart TD
    A[4000 training families] --> B[3243 development families]
    A --> C[757 reserved families]
    B --> D[Four folds of out-of-fold scores]
    D --> E[Select blend and threshold per language]
    E --> F[Internal evaluation]
    C --> F
    E --> G[Refit on all training families]
    G --> H[Frozen models]
    I[One passage] --> J[Letter-based language routing]
    J --> K[15 scores and fixed decision rule]
    H --> K
    K --> L[0 human or 1 generated]
~~~

## Internal results

The holdout contains 757 human passages and 3,785 generations. Each passage contributes once. The pooled row uses a single confusion matrix across languages. The [method](METHOD.md) explains the use of reserved language metadata during router refinement.

| Language | Families | Raw SVM macro-F1 | Selected macro-F1 | Humans flagged | Generations missed |
|---|---:|---:|---:|---:|---:|
| Ancient Greek | 183 | 0.99509 | 1.00000 | 0 | 0 |
| Old Arabic | 199 | 0.97078 | 0.98510 | 2 | 8 |
| Classical Chinese | 200 | 0.93106 | 0.98030 | 9 | 4 |
| Latin | 175 | 0.99485 | 0.99829 | 0 | 1 |
| **Pooled** | **757** | **0.97267** | **0.99050** | **11** | **13** |

The largest change was in Classical Chinese. False positives fell from 42 to 9 while missed generations rose from 0 to 4. Across languages, errors fell from 68 to 24. The pooled macro-F1 gain was **0.01782** with a [95% bootstrap interval](evidence/intervals.csv) of **0.01131 to 0.02407**. We resampled families within each language 2,000 times with fixed predictions. This interval excludes variation from retraining and changes in source distribution.

![Internal holdout macro-F1 under two class ratios](Holdout.png)

[Development scores by component](Development.png) · [Ablation results](evidence/ablation.csv) · [Stress tests](evidence/stress.csv)

## Data and dependencies

Use the official data only for participation in Shared Task 2. The raw datasets are excluded. Only load trusted checkpoints. The detector uses no external API, pretrained weights, online retrieval or additional corpus. No inference API logs apply.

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

