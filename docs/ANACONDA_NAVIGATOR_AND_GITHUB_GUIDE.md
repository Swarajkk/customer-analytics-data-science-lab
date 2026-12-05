# Anaconda Navigator + Jupyter + GitHub: Step-by-Step Workflow

This guide assumes Windows with Anaconda Navigator, but the same Conda commands work on macOS / Linux with minor shell differences.

## 1. Download and extract the project

1. Download `Data_Science_Project_and_Mastery_Guide.zip` from the conversation.
2. Extract it to a short path such as `C:\Projects\ds-churn-data-science` (avoid OneDrive-synced folders while first configuring packages).
3. Open Anaconda Navigator.
4. Do not install packages into the `base` environment.

## 2. Create the core environment in Navigator

### GUI route

1. Open **Environments** in Anaconda Navigator.
2. Select **Create**.
3. Name the environment `ds-churn-core` and select **Python 3.12**.
4. Click **Create** and wait for Conda to finish.
5. Select the new environment. Use its environment actions to open a Terminal / Anaconda Prompt, or launch JupyterLab after installing it.
6. In the terminal, navigate to the extracted project root and install the project requirements:

```powershell
cd C:\Projects\ds-churn-data-science
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
pip install -e .
python -m ipykernel install --user --name ds-churn-core --display-name "Python (ds-churn-core)"
```

### YAML route (recommended for reproducibility)

You can import the YAML through the Navigator GUI using **Environments → Import**, then select `environments/environment-core.yml` and import it. Alternatively, from Anaconda Prompt, run this from the project root:

```powershell
conda env create -f environments/environment-core.yml
conda activate ds-churn-core
python -m pip install -e .
python -m ipykernel install --user --name ds-churn-core --display-name "Python (ds-churn-core)"
```

The YAML uses conda-forge packages for the scientific stack. If a solver issue occurs, create the environment through Navigator first and use the pip requirements above. Avoid mixing `defaults`, `conda-forge`, and many pip packages repeatedly in one environment; create a fresh environment when dependency resolution becomes confused.

## 3. Launch Jupyter from Navigator

1. Return to Navigator **Home**.
2. Select `ds-churn-core` from the Applications on dropdown.
3. Launch **JupyterLab** (or Jupyter Notebook if that is your preference).
4. In the file browser, open the extracted `ds-churn-data-science` folder.
5. Open `notebooks/00_anaconda_navigator_setup.ipynb`.
6. Select **Kernel → Change Kernel → Python (ds-churn-core)** if it is not already selected.
7. Run cells from top to bottom. Use **Restart Kernel and Run All Cells** when validating a notebook from a clean state.

Check `sys.executable` in Notebook 00. It must point to the `ds-churn-core` environment, not `base`.

## 4. Why optional framework environments are separate

TensorFlow, PyTorch, JAX, and LLM tooling have independent binary, accelerator, and dependency requirements. Separate environments reduce package conflicts and make troubleshooting much easier. You do not have to install every optional framework to complete the core project.

You can import any of the optional YAML files through **Environments → Import** in Navigator as well. Create an optional environment from the project root using one of these commands:

```powershell
conda env create -f environments/environment-tensorflow.yml
conda env create -f environments/environment-pytorch-transformers.yml
conda env create -f environments/environment-jax.yml
conda env create -f environments/environment-langchain.yml
```

After creating an environment, activate it, install this repository in editable mode, and register its Jupyter kernel. Repeat for each optional environment:

```powershell
conda activate ds-churn-tensorflow
pip install -e .
python -m ipykernel install --user --name ds-churn-tensorflow --display-name "Python (ds-churn-tensorflow)"
```

Repeat with the actual environment name for each optional environment. In JupyterLab, use **Kernel → Change Kernel** to switch to the matching kernel. You can also select an optional environment in Navigator and launch a separate JupyterLab session from it.

### PyTorch installation

The `environment-pytorch-transformers.yml` file installs the NLP libraries but intentionally does not choose a PyTorch wheel. The PyTorch wheel command depends on OS and CPU / CUDA / ROCm configuration. Activate `ds-churn-pytorch-nlp`, visit the official PyTorch **Start Locally** selector, and copy the command matching your machine. Run that command first. Then install / verify the NLP tools and the repository package:

```powershell
pip install -r requirements-pytorch-transformers.txt
pip install -e .
```

Do not assume that installing a CUDA wheel automatically installs compatible NVIDIA drivers. Verify with `torch.cuda.is_available()`.

### TensorFlow installation

Activate `ds-churn-tensorflow` and run:

```powershell
pip install -r requirements-tensorflow.txt
```

TensorFlow's official installation documentation lists supported Python versions. On native Windows, current TensorFlow releases do not provide CUDA GPU support; use CPU or WSL2 for supported GPU workflows. Check official compatibility information before selecting hardware-specific wheels.

### JAX installation

Activate `ds-churn-jax` and run:

```powershell
pip install -r requirements-jax.txt
```

This installs the CPU-oriented default. For NVIDIA GPU, follow JAX's current installation page and choose the exact CUDA extra. Native Windows CPU support is currently experimental; use a supported Linux / WSL2 configuration for more predictable accelerator work.

### LangChain + local Ollama

Activate `ds-churn-langchain` and install:

```powershell
pip install -r requirements-langchain.txt
```

Install Ollama separately, start its local service, and pull models:

```powershell
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

Then run Notebook 10. The model weights are large and remain outside Git. Use a small model compatible with your available RAM / GPU memory.

## 5. Notebook operating discipline

For every notebook:

1. Read the Markdown objective and expected output first.
2. Run cells in order; do not jump over data preparation cells.
3. Inspect shapes, dtypes, missing values, target balance, and warnings.
4. Add your own comments explaining what each result means.
5. Record important metrics in a concise Markdown summary at the end.
6. Restart and run all cells before publishing.
7. Clear very large outputs, stack traces, secrets, and local paths before committing.

Do not put API keys in notebooks. Use environment variables / local `.env` files and keep `.env` ignored by Git.

## 6. Publish the project to GitHub one stage at a time

### Create the GitHub repository

1. Sign in to GitHub and create an empty repository named `customer-analytics-data-science-lab`.
2. Choose Public only if you are comfortable making the code and project documentation public.
3. Do not add a README, license, or `.gitignore` on GitHub if you already have those files locally; avoid conflicting initial histories.
4. Install GitHub Desktop (GUI option) or Git (command-line option).

### First push: repository foundation

From Anaconda Prompt in the project root:

```powershell
git init -b main
git add README.md LICENSE .gitignore pyproject.toml requirements*.txt environments/ docs/ notebooks/README.md src/ tests/ .github/ Dockerfile
git commit -m "Initialize customer analytics data science lab"
git remote add origin https://github.com/YOUR-USERNAME/customer-analytics-data-science-lab.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username. Never put a personal access token in a command that will be saved in shell history.

### Subsequent pushes: one notebook per commit

After the foundation commit, publish each notebook separately. This gives your repository a visible, understandable learning progression and makes each change reviewable.

```powershell
git add notebooks/00_anaconda_navigator_setup.ipynb
git commit -m "Add Anaconda Navigator and Jupyter setup notebook"
git push

git add notebooks/01_pandas_polars_data_ingestion.ipynb
git commit -m "Add pandas and Polars ingestion notebook"
git push

git add notebooks/02_eda_scipy_statistics.ipynb
git commit -m "Add EDA and SciPy statistics notebook"
git push

git add notebooks/03_sklearn_preprocessing_baseline.ipynb
git commit -m "Add scikit-learn baseline and preprocessing notebook"
git push
```

Continue with the remaining notebooks using these exact commands:

```powershell
git add notebooks/04_boosting_xgb_lightgbm_catboost.ipynb
git commit -m "Add XGBoost LightGBM and CatBoost benchmark"
git push

git add notebooks/05_optuna_hyperparameter_optimization.ipynb
git commit -m "Add Optuna hyperparameter optimization"
git push

git add notebooks/06_tensorflow_keras_mlp.ipynb
git commit -m "Add TensorFlow Keras MLP experiment"
git push

git add notebooks/07_pytorch_mlp.ipynb
git commit -m "Add PyTorch MLP experiment"
git push

git add notebooks/08_jax_mlp_and_autodiff.ipynb
git commit -m "Add JAX autodiff experiment"
git push

git add notebooks/09_huggingface_transformers_emotion.ipynb
git commit -m "Add Hugging Face NLP fine-tuning lab"
git push

git add notebooks/10_langchain_local_rag_assistant.ipynb
git commit -m "Add local LangChain RAG assistant"
git push

git add notebooks/11_interpretability_calibration_fairness.ipynb
git commit -m "Add model interpretation and fairness diagnostics"
git push

git add notebooks/12_fastapi_inference_and_model_card.ipynb
git commit -m "Add FastAPI model serving and model card lab"
git push
```

The foundation commit includes the reusable source modules, tests, CI workflow, and `src/churnlab/notebook_utils.py`, so the notebooks can import the project package once the environment is installed. Each later notebook commit can therefore contain just that notebook (plus any deliberate changes you made). Publish additional source-code changes, tests, and docs in their own commits rather than uploading everything as one opaque change.

### GitHub Desktop route

1. Open GitHub Desktop → **File → Add Local Repository** → select the project root.
2. If it is not a Git repository yet, choose **Create a repository**.
3. Review the changed files. Ensure `data/raw/`, `data/processed/`, model artifacts, `.env`, caches, and `chroma_db/` are not staged.
4. Enter a meaningful summary, click **Commit to main**, then **Publish repository** / **Push origin**.
5. For each notebook, select only that notebook (and any required helper change), commit, and push.

## 7. Suggested commit sequence

| Stage | Files to publish | Suggested commit |
|---:|---|---|
| 1 | README, license, ignore file, requirements, environments, docs, notebook index, source modules, tests, CI, Dockerfile | `Initialize project structure and setup guide` |
| 2 | Notebook 00 | `Add Anaconda and Jupyter setup` |
| 3 | Notebook 01 | `Add pandas and Polars data ingestion` |
| 4 | Notebook 02 | `Add EDA and SciPy statistical analysis` |
| 5 | Notebook 03 | `Add sklearn pipelines and baseline models` |
| 6 | Notebook 04 | `Add XGBoost LightGBM and CatBoost benchmark` |
| 7 | Notebook 05 | `Add Optuna hyperparameter optimization` |
| 8 | Notebook 06 | `Add TensorFlow Keras MLP experiment` |
| 9 | Notebook 07 | `Add PyTorch MLP experiment` |
| 10 | Notebook 08 | `Add JAX autodiff experiment` |
| 11 | Notebook 09 | `Add Hugging Face NLP fine-tuning lab` |
| 12 | Notebook 10 | `Add local LangChain RAG assistant` |
| 13 | Notebook 11 | `Add model interpretation and fairness diagnostics` |
| 14 | Notebook 12 | `Add FastAPI model serving and model card lab` |

## 8. What must stay out of GitHub

- Raw / processed datasets unless the license and size clearly allow redistribution.
- Model weights, checkpoints, `.keras`, `.pt`, `.pth`, `.safetensors`, and large embedding caches.
- `chroma_db/`, Hugging Face cache, local run logs, and generated binary artifacts.
- `.env`, API keys, passwords, private URLs, customer data, or personally identifying data.
- Large notebook outputs that make diffs difficult to review.

Use Git LFS only when you have a clear reason to version large artifacts and understand repository storage / bandwidth limits. For this portfolio, link to model artifacts or document how to regenerate them instead.

## 9. Troubleshooting checklist

- **Wrong kernel:** inspect `sys.executable`; change to the correctly registered environment.
- **Package imports fail:** run `python -m pip show package-name` in the selected kernel's environment; restart the kernel after installation.
- **Jupyter missing in Navigator:** install `jupyterlab` / `notebook` in the selected environment, then refresh Navigator.
- **LightGBM / XGBoost DLL error on Windows:** confirm 64-bit Python and install the Microsoft Visual C++ Redistributable; consider conda-forge packages.
- **CUDA unavailable:** verify driver, toolkit / wheel compatibility, and framework-specific installation command. CPU execution is valid for this learning project.
- **Conda dependency solver conflict:** create a fresh named environment; do not repeatedly install / downgrade packages in `base`.
- **Git rejects large files:** remove generated binaries from staging, confirm `.gitignore`, and recommit without those files. If a secret was committed, rotate it; deleting the file in a later commit does not remove it from repository history.
