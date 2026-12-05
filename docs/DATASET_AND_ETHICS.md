# Dataset, scope, and responsible-use notes

## Source and structure

This lab uses the IBM Telco Customer Churn sample CSV from the archived `IBM/telco-customer-churn-on-icp4d` GitHub repository. It contains 7,043 rows and 21 columns. The records describe a fictional telecommunications provider. The label `Churn` records whether a customer left in the source's historical observation window.

The downloader uses the raw GitHub URL and checks the expected SHA-256 digest before placing the file in `data/raw/`. If the upstream file changes, the integrity check fails rather than silently using changed data.

## Important caveats

1. **Temporal ambiguity:** the sample does not supply a clean production scoring timestamp and future outcome window. A random stratified split is used only to teach the mechanics of modeling. A real churn project should create point-in-time feature snapshots and validate on a later period.
2. **Correlation is not intervention impact:** a high score estimates association with the recorded label. It does not prove why someone churned or whether a discount, call, or service change will retain them.
3. **Target leakage:** exclude identifiers and fields that would not exist at prediction time. This project excludes `customerID`; learners must still inspect the feature creation process and confirm each variable's availability timestamp.
4. **Class imbalance:** report precision, recall, F1, ROC-AUC, PR-AUC, and confusion counts. Do not use accuracy alone.
5. **Threshold economics:** the threshold should reflect contact capacity, campaign costs, customer experience, and error costs. The default 0.5 is only a teaching default.
6. **Fairness:** gender and senior-citizen slices are diagnostic examples. Group metric parity by itself does not establish fairness; definitions, context, confidence intervals, legal requirements, and possible harms matter.
7. **Privacy and security:** never expose row-level data, identifiers, access tokens, or customer details in a public repository. Apply minimization, retention controls, access control, and privacy review to any real dataset.
8. **Dataset terms:** verify current upstream license and terms before redistribution. This repository does not repackage or commit the dataset.

## Suggested production validation design

- Define the business decision and intended user before modeling.
- Define a snapshot date `t` and a forward-looking churn label window `(t, t+h]`.
- Build features using records available at or before `t` only.
- Train on earlier snapshots, tune on a later validation period, and test on the most recent untouched period.
- Evaluate performance by time, customer segment, channel, product, and relevant protected groups.
- Assess probability calibration and threshold utility under real intervention costs.
- Run a randomized controlled experiment to estimate incremental retention lift; do not infer causal impact from model metrics.
- Monitor data quality, feature drift, label delay, calibration, performance, and business outcomes after launch.
