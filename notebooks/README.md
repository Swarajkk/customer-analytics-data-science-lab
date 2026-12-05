# Notebook Learning Path

Run these notebooks in order from the repository root. The core sequence uses the `ds-churn-core` kernel. Deep-learning and LLM notebooks use their dedicated kernels as described in `docs/ANACONDA_NAVIGATOR_AND_GITHUB_GUIDE.md`.

| Order | Notebook | Focus | Environment |
|---:|---|---|---|
| 00 | `00_anaconda_navigator_setup.ipynb` | Environment, project root, dataset | core |
| 01 | `01_pandas_polars_data_ingestion.ipynb` | pandas, Polars, eager/lazy execution | core |
| 02 | `02_eda_scipy_statistics.ipynb` | EDA, SciPy, hypothesis testing, bootstrap | core |
| 03 | `03_sklearn_preprocessing_baseline.ipynb` | preprocessing, pipelines, baselines, splits | core |
| 04 | `04_boosting_xgb_lightgbm_catboost.ipynb` | XGBoost, LightGBM, CatBoost | core |
| 05 | `05_optuna_hyperparameter_optimization.ipynb` | Optuna, cross-validation, search | core |
| 06 | `06_tensorflow_keras_mlp.ipynb` | TensorFlow / Keras | tensorflow |
| 07 | `07_pytorch_mlp.ipynb` | PyTorch / autograd | pytorch-nlp |
| 08 | `08_jax_mlp_and_autodiff.ipynb` | JAX, grad, jit | jax |
| 09 | `09_huggingface_transformers_emotion.ipynb` | Transformers, tokenizer, Trainer, NLP | pytorch-nlp |
| 10 | `10_langchain_local_rag_assistant.ipynb` | LangChain, embeddings, vector store, RAG | langchain + Ollama |
| 11 | `11_interpretability_calibration_fairness.ipynb` | Importance, calibration, subgroup checks | core |
| 12 | `12_fastapi_inference_and_model_card.ipynb` | API serving, model documentation | core |

**Important:** Notebook 03 creates a local, reproducible 70/15/15 split file in `data/processed/`. Notebooks 04–08 reuse that split. Do not regenerate it between model comparisons unless you intentionally start a new experiment and record the change.

Do not commit downloaded datasets, model weights, local vector stores, notebook secrets, or `.env` files. Keep notebook outputs compact and clear large outputs before committing.
