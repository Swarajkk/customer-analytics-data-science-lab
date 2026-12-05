# Project Walkthrough — From Business Question to Prediction API

## Phase 1 — Frame the problem

**Question:** which current customers are more likely to have the recorded churn label? The output is a risk score, not a claim about why a customer will leave or whether a specific offer will retain them.

Define the unit as one customer row. Define the target as `Churn`. Clarify that the source has no proper prediction timestamp and no future intervention outcome. That limitation determines how strongly the result can be interpreted.

## Phase 2 — Acquire and validate

Run `python -m churnlab.data`. Read `data.py` and explain:

- why the raw file is kept unchanged;
- why a checksum is checked;
- why a schema contract is enforced;
- why network downloads should have timeouts and fail clearly.

Exercise: add a test that a duplicate customer ID is detected. Decide whether it should fail or whether duplicates need an explicit business rule.

## Phase 3 — Explore the data

Start `jupyter lab`, open `notebooks/01_eda.ipynb`, and profile:

- rows, columns, data types, and target balance;
- missing values and duplicate IDs;
- tenure and charge distributions;
- churn rates across contract and payment-method groups;
- relationships among service features.

Write an observation, a possible explanation, and a validation question for every important chart. Avoid turning a correlation into a causal conclusion.

## Phase 4 — Build the preprocessing pipeline

Read `features.py`.

- `customerID` is an identifier, not a predictive measurement, so it is excluded.
- `Churn` becomes a binary target: No=0, Yes=1.
- `TotalCharges` is converted from text to numeric; blank strings become missing values.
- Numeric features are median-imputed and standardized.
- Categorical features are mode-imputed and one-hot encoded.
- The transformations are fitted within the training pipeline, avoiding holdout leakage.

Exercise: change the numeric imputer to an iterative imputer and compare performance within cross-validation. Do not assume a fancier imputer is better.

## Phase 5 — Train baselines and a neural model

Run `python -m churnlab.train`.

- Logistic regression provides a comparatively interpretable baseline.
- Random forest learns nonlinear rules and interactions with little manual feature scaling sensitivity.
- TensorFlow MLP learns dense nonlinear representations; on a small tabular dataset it may not beat tree ensembles.
- Early stopping watches validation loss; the final test split is kept for evaluation.
- Class weights make positive-class errors matter more during training, but the appropriate weighting depends on the decision costs.

Exercise: add `HistGradientBoostingClassifier` or an external boosting library; compare with the same split and metrics.

## Phase 6 — Evaluate as a decision system

Inspect `artifacts/reports/model_comparison.csv`, `metrics.json`, and the ROC/confusion plots.

Ask:

- How many churners are missed (false negatives)?
- How many customers would receive unnecessary outreach (false positives)?
- Is PR-AUC more informative than ROC-AUC for this prevalence?
- What threshold matches the retention team's capacity and economics?
- Are probabilities calibrated?
- Does performance hold on a later time period?

Do not select a production model based on a single metric or on a test set repeatedly inspected during tuning.

## Phase 7 — Explain and audit

Review permutation importance. It measures how much the chosen score falls when one column is shuffled on this evaluation set. It does not establish causal importance. Correlated features can share or mask importance.

Run `python -m churnlab.audit`. Review subgroup sample sizes and error rates. A group difference is a reason to investigate context and potential harms, not an automatic fairness verdict.

## Phase 8 — Serve predictions

Run `uvicorn churnlab.api:app --reload`. Inspect `/docs`, `/health`, and `/schema`. The predictor enforces the feature schema and uses the same trained preprocessing for inference. Add request-size limits, authentication, rate limits, structured logging, and monitoring before any public deployment.

## Phase 9 — Test, package, and publish

Run `pytest` and `ruff check src tests`. GitHub Actions repeats linting and tests on each push and pull request. The source, documentation, notebook, and tests are committed; downloaded data and generated model artifacts remain local by default.

For a Docker image, first train the model locally, then build the image so the required model artifacts are present in the build context:

```bash
docker build -t telco-churn-api .
docker run --rm -p 8000:8000 telco-churn-api
```

The Dockerfile is a local demonstration. Production images should use pinned and audited dependencies, a non-root user, vulnerability scanning, secrets supplied at runtime, resource limits, and a deliberate artifact-delivery process.

## Suggested next enhancements

1. Add a time-aware train/validation/test split using a real snapshot timestamp.
2. Add calibration plots and threshold utility curves.
3. Track experiments and artifacts with MLflow.
4. Add schema validation with Pandera or an equivalent framework.
5. Add drift monitoring and delayed-label performance reporting.
6. Add a proper retention experiment to estimate incremental treatment effect.

## Expanded framework labs

The project is now notebook-first. Run `notebooks/README.md` in order. The common split helper creates the 70/15/15 train / validation / test split once and saves it under the ignored `data/processed/` folder. The preprocessing transformer is fitted separately inside each model experiment on training data only.

| Library | Project use |
|---|---|
| Polars | Eager / lazy ingestion and aggregations |
| SciPy | Hypothesis tests, distributions, bootstrap and statistical reasoning |
| scikit-learn | Preprocessing, baseline models, pipelines, metrics |
| XGBoost / LightGBM / CatBoost | Gradient-boosted tree comparison |
| Optuna | Cross-validated hyperparameter optimization |
| TensorFlow | Dense neural-network baseline |
| PyTorch | Explicit neural-network training loop and autograd |
| JAX | Functional autodiff, JIT compilation and array transformations |
| Hugging Face Transformers | Separate emotion-text classification fine-tuning task |
| LangChain | Local RAG assistant over project documentation using Ollama + Chroma |

The Transformers task uses a separate public emotion dataset because the churn dataset contains no genuine customer message text. The RAG assistant indexes project documentation, not customer records. These are intentional separate tracks, not synthetic labels added to the churn data.

## Recommended completion order

1. Complete notebooks 00–05 in the core environment.
2. Run TensorFlow, PyTorch, and JAX notebooks one at a time in their isolated environments.
3. Complete the Hugging Face NLP notebook using a small training subset first.
4. Set up Ollama and run the LangChain local RAG notebook.
5. Complete interpretation, calibration, fairness diagnostics, and the API notebook.
6. Publish each notebook with its own Git commit; see `docs/ANACONDA_NAVIGATOR_AND_GITHUB_GUIDE.md`.


The NLP extension uses the Hugging Face `dair-ai/emotion` dataset rather than fabricated churn-related text. Its dataset card describes six emotion labels and restricts use to educational and research purposes; review the card and underlying paper before reuse: https://huggingface.co/datasets/dair-ai/emotion
