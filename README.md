# Machine Health Lab

Explore how sensor readings affect a simulated machine's probability of failure over the next 24 hours. Move the alert threshold to see how many faults would be missed and how many inspections would be triggered unnecessarily.

**Synthetic data only** · Python standard library · Offline dashboard · CPU only

![Dashboard generated from the default experiment in Microsoft Edge](preview.png)

## Run locally

Use Python 3.10+ and a modern browser. Tested on Windows with Python 3.15.2.

```powershell
git clone https://github.com/BHP30-svg/machine-health-lab.git
cd machine-health-lab
python run.py
```

The script trains the model and opens the generated `report.html`. If the browser does not open, double-click that file. No server or package installation is required.

```powershell
python run.py --no-open
python -m unittest -v
```

Choose **High stress**, then raise the alert threshold. The sensor panel describes a single hypothetical machine. The table and histogram describe the fixed test fleet.

## Experiment design

1. `health.py` generates one independent snapshot per machine with seed 42. Temperature, vibration, load and service age are uniform integer draws. A nonlinear interaction, hidden noise and a Bernoulli draw determine a future binary label.
2. Shuffle and reserve 400 of 2,000 machines. IDs never enter the model. Estimate means, standard deviations and the constant failure-rate baseline on the 1,600 training rows only.
3. Fit logistic regression with an intercept using 120 full-batch gradient steps of size 0.8 on cross-entropy. The linear model omits the simulator's heat × vibration interaction.
4. `run.py` embeds the fitted parameters and held-out scores into `dashboard.html`. JavaScript runs inference locally using the training statistics.

## Reproduced results

Default threshold 0.30, 45 failures among 400 held-out machines. Brier score is mean squared probability error, so smaller is better.

| Predictor | Brier | Precision | Recall | TP | FP | FN | TN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Training failure rate | 0.1006 | undefined | 0% | 0 | 0 | 45 | 355 |
| Logistic regression | 0.0684 | 50.9% | 64.4% | 29 | 28 | 16 | 327 |

The constant predictor raises no alerts at this threshold. The learned model misses 16 failures and produces almost one false alarm per detected failure.

## Limits

This is a single split from a known simulator. The horizon is a label convention. There are no time series, measured failure times, sensor drift or maintenance interventions. Performance here gives no evidence of real-world reliability. Threshold exploration on test data is illustrative. For threshold selection use separate validation data and evaluate once on untouched machines. Never use this demo for equipment decisions.

[Guide et exercices en français](GUIDE_FR.md)
