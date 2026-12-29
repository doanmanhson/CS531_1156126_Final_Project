# Joint-Level Health Monitoring for a UR3 Collaborative Robot

Final project for CS531 Data Science, Yuan Ze University (December 2026). It reproduces, tests and extends the
joint-stress index α of Kolvig-Raun, Kjærgaard and Brorsen, "Joint Stress Estimation and Remaining Useful Life
Prediction for Collaborative Robots to Support Predictive Maintenance", *IEEE Robotics and Automation Letters*, 2024.

The work uses the public UR3 CobotOps recording: 7,409 samples, 249 cycles, six joints. It answers four questions:

| RQ | Question | Stage |
|---|---|---|
| RQ1 | Can α and its End-of-Life (EoL) chain be rebuilt from the paper alone? | s2, s3, s6 |
| RQ2 | Does α separate protective-stop cycles from healthy ones, beyond session, temperature and the stop itself? | s4 |
| RQ3 | Is α a better input than raw sensor features? Nine standard models, nested CV, the same folds | s5 |
| RQ4 | Do per-joint, cost-optimal alarm thresholds beat the paper's single threshold Ω? | s7 |

## Pipeline

| Stage | File | What it does |
|---|---|---|
| s1 | `stages/s1_data.m` | Loads and cleans the data, splits it into cycles and draws the EDA figures |
| s2 | `stages/s2_target.m` | Estimates the healthy target current with leave-cycle-out k-NN (compared with OLS) |
| s3 | `stages/s3_alpha.m` + `simulink/ur3_joint_stress.slx` | Computes α (eq. 1–4 of the paper) in Simulink |
| s4 | `stages/s4_stats.m` | H vs PS tests: Mann-Whitney, permutation, bootstrap, within-session and stop checks |
| s5 | `stages/s5_classify.m` → `stages/s5_benchmark.py` | Benchmark of 9 models × 4 feature sets in scikit-learn: nested CV, temporal hold-out, DeLong / Nadeau–Bengio / Holm |
| s6 | `stages/s6_rul.m` | Knowledge-based EoL/RUL model of the paper, with an L10 baseline |
| s7 | `stages/s7_alarm.m` | Per-joint, cost-optimal alarm thresholds on α |

`gui/ur3_condition_monitoring.m` replays a cycle through the model in a condition-monitoring window.

## Requirements

- MATLAB R2024a and Simulink (no other toolbox needed).
- Python 3.11 for stage s5, in a virtual environment inside the project folder. The paths in `ur3_params.m` are
  Windows paths (`.venv\Scripts\python.exe`). Set it up once:

  ```
  python -m venv .venv
  .venv\Scripts\pip install -r requirements.txt
  ```

## Run

In MATLAB, from the project folder:

```matlab
run_project              % s1 -> s7, then opens the Simulink model and the GUI
run_project('nodisplay') % s1 -> s7 only
runtests('tests')        % 18 MATLAB tests, including the Python tests and a SciPy cross-check of s4
```

Results (CSV, MAT files and figures) are written to `results/`. A full run takes about 7 minutes; most of that time
is the s5 benchmark.

## Data

`Dataset/dataset_02052023.csv`: UR3 CobotOps dataset, UCI Machine Learning Repository, recorded on 26 October 2022.
