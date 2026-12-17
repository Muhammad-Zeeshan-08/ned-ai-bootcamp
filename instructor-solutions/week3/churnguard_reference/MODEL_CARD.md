# ChurnGuard · model card

## Intended use
Classroom simulation of voluntary support outreach. Predict cancellation over the next 30 days.
Never use for pricing, denying service or contacting real people. Scores are uncalibrated.
The model cannot tell us whether an intervention would prevent a cancellation.

## Data and decisions
Synthetic accounts · stratified train / validation / test [6000, 2000, 2000] · seed 42.
Training churn 24.4%. Raw inputs · tenure_months, monthly_pkr, tickets, previous_gb, current_gb, contract, autopay.
Excluded account ID, region, future closure reason and target. Region is used for auditing only.
Model · Forest · settings {'model__max_depth': 10} · review at 30% or higher.
Three-fold training search uses F1 at the classifier default. Select model and threshold on validation.

## Locked test results
Precision 0.461 · recall 0.636 · F1 0.534 · accuracy 0.729.
True positives 311 · false alarms 364 · misses 178 · true negatives 1147.

## Regional checks
- Central · 954 accounts · 229 churners · recall 0.642
- North · 362 accounts · 90 churners · recall 0.589
- South · 684 accounts · 170 churners · recall 0.653

## Limits and monitoring
The generator encodes artificial relationships. A random snapshot cannot establish future performance or fairness.
Compare new contract mix and missing fees with training. Recheck recall and false alarms by region after 30 days.
Investigate sustained shifts and audit comparable cases before retraining. Shuffle importance cannot establish cause.

## Reproduce
Run python train.py --final with {'Python': '3.12.13', 'sklearn': '1.10.0', 'numpy': '2.5.5', 'pandas': '2.3.3', 'joblib': '1.6.0'}.
Input CSV SHA-256 · ea5f8f0cde17fde90ffbf25a85c706a43d1afbbc3d6794ec57d1ad6236d66277
Workshop SHA-256 · 524200ffeb54696e9eefb1dd69a5425ed61121eded5de8753e066394094bde8e
