# Customer Analytics & Data Science Lab

A **notebook-first, GitHub-ready Data Science project** built around an end-to-end customer churn classification case study. It combines a shared structured-data problem with separate focused labs for NLP and retrieval-augmented generation.

> **Learning objective:** understand the full lifecycle—problem framing, data ingestion, statistics, feature engineering, model training, evaluation, interpretation, deployment, and communication—not just how to call `fit()`.

## Project tracks

| Track | Libraries | What you build |
|---|---|---|
| Data foundations | Python, NumPy, pandas, Polars, SciPy | data validation, EDA, lazy / eager transformations, hypothesis tests |
| Classical ML | scikit-learn | leakage-safe preprocessing and baseline models |
| Gradient boosting | XGBoost, LightGBM, CatBoost | controlled model benchmark on shared partitions |
| Optimization | Optuna | cross-validated hyperparameter tuning |
| Deep learning | TensorFlow / Keras, PyTorch, JAX | equivalent small MLP experiments and autodiff concepts |
| NLP | Hugging Face Transformers | fine-tune DistilBERT on a separate public emotion dataset |
| LLM applications | LangChain, Chroma, Ollama | local documentation-grounded RAG assistant |
| Production | FastAPI, Docker, pytest, Ruff, GitHub Actions | model API, tests, CI, reproducible repository |

## Business problem and dataset

A fictional telecommunications provider wants to estimate which customers are more likely to leave. The core classification task uses IBM's public Telco Customer Churn sample (7,043 rows, 21 columns). The target is `Churn`; `customerID` is excluded from predictors. `TotalCharges` is source text and requires numeric coercion; missing values are handled inside fitted preprocessing.

- Source: https://github.com/IBM/telco-customer-churn-on-icp4d
- Dataset note: `docs/DATASET_AND_ETHICS.md`
- This is an educational benchmark, not a production customer-decision system. The data has no defined prediction timestamp and a random split does not prove future-period performance or causal retention impact.

## Start here: Anaconda Navigator + Jupyter

**Recommended core runtime: Python 3.12.** Use the dedicated `ds-churn-core` Conda environment. Do not install packages in `base`.

1. Extract the repository to a local folder, e.g. `C:\Projects\ds-churn-data-science`.
2. In Anaconda Navigator → Environments → Create, create `ds-churn-core` with Python 3.12, or import `environments/environment-core.yml`.
3. From the project root in Anaconda Prompt:

```powershell
conda env create -f environments/environment-core.yml
conda activate ds-churn-core
pip install -e .
python -m ipykernel install --user --name ds-churn-core --display-name "Python (ds-churn-core)"
```

4. In Navigator Home, choose `ds-churn-core` in the Applications on selector and launch JupyterLab.
5. Open `notebooks/00_anaconda_navigator_setup.ipynb` and verify `sys.executable` points to this environment.

Full GUI steps, optional environment setup, troubleshooting, and one-notebook-at-a-time GitHub publishing are in `docs/ANACONDA_NAVIGATOR_AND_GITHUB_GUIDE.md`.

## Notebook sequence

Run the notebooks in this order; each has objectives, implementation cells, and checkpoints. See `notebooks/README.md` for the full index.

1. Setup and Anaconda Navigator
2. pandas + Polars data ingestion
3. EDA + SciPy statistics
4. scikit-learn preprocessing and baseline models
5. XGBoost + LightGBM + CatBoost benchmark
6. Optuna hyperparameter optimization
7. TensorFlow / Keras MLP
8. PyTorch MLP
9. JAX autodiff / MLP
10. Hugging Face Transformers NLP task
11. LangChain local RAG assistant
12. Interpretability, calibration, and subgroup diagnostics
13. FastAPI model serving and model card

Notebook 03 creates a local stratified 70/15/15 train / validation / test split under `data/processed/`. Model notebooks reuse this split. Each experiment fits its own preprocessing pipeline on training data only.

## Environments and dependencies

The core tabular stack is installed in `requirements.txt` or via `environments/environment-core.yml`. TensorFlow, PyTorch / Transformers, JAX, and LangChain are isolated because their binary and accelerator requirements differ.

```text
requirements.txt                       core tabular + classical ML + API
requirements-dev.txt                   core + Jupyter + tests + lint
requirements-api.txt                   lean FastAPI inference container
requirements-tensorflow.txt            TensorFlow / Keras
requirements-pytorch-transformers.txt  PyTorch-adjacent NLP packages (install PyTorch separately)
requirements-jax.txt                   JAX
requirements-langchain.txt             LangChain + Chroma + Ollama integration
```

**Important platform notes:** use the official PyTorch selector for your exact CPU / CUDA combination. TensorFlow native Windows GPU support is not available in current releases; use CPU or WSL2 for GPU workflows. JAX native Windows CPU support is experimental in its current installation matrix. Check the official docs before GPU installation.

## Repository structure

```text
.
├── .github/workflows/ci.yml
├── artifacts/                       # generated models / reports / figures (ignored)
├── data/                             # source / processed data (ignored)
├── docs/
│   ├── ANACONDA_NAVIGATOR_AND_GITHUB_GUIDE.md
│   ├── DATASET_AND_ETHICS.md
│   ├── DATA_SCIENCE_MASTERY_GUIDE.md
│   ├── FRAMEWORK_SELECTION_MATRIX.md
│   └── PROJECT_WALKTHROUGH.md
├── environments/                    # Conda environment YAML files
├── notebooks/                       # numbered project labs
├── src/churnlab/                    # reusable Python modules
├── tests/
├── requirements*.txt
├── pyproject.toml
└── Dockerfile
```

## CLI workflow (optional)

The notebook workflow is the primary learning path. The existing CLI baseline and API remain available:

```bash
python -m pip install -r requirements-dev.txt
pip install -e .
python -m churnlab.data
python -m churnlab.train --skip-tensorflow
pytest --cov=churnlab
ruff check src tests
uvicorn churnlab.api:app --reload
```

The CLI trainer supports the original scikit-learn models. Use the numbered notebooks for the extended XGBoost / LightGBM / CatBoost, Optuna, TensorFlow, PyTorch, and JAX experiments.

## GitHub publishing

Create an empty GitHub repository, publish the root documentation and setup files first, then add each notebook in its own commit. Exact commands and a recommended commit plan are in `docs/ANACONDA_NAVIGATOR_AND_GITHUB_GUIDE.md`.

Never commit raw datasets, model weights, Hugging Face caches, `chroma_db/`, `.env` files, API keys, or customer data. Keep model artifacts reproducible or link to externally hosted artifacts when genuinely needed.

## Tests and quality

```bash
pytest --cov=churnlab --cov-report=term-missing
ruff check src tests
```

The CI workflow intentionally tests the lightweight core project rather than downloading every deep-learning or LLM framework. Optional framework notebooks should be smoke-tested in their dedicated environments before publishing.

## License and responsible use

Review `docs/DATASET_AND_ETHICS.md` and the original dataset repository's terms before redistribution. This educational project must not be used to automatically determine customer eligibility, pricing, or service access. Any genuine business use requires time-aware validation, privacy / security review, fairness and legal assessment, calibration, monitoring, and controlled evaluation of intervention impact.
