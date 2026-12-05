# Framework Selection Matrix

| Tool | Primary abstraction | Strong use case | In this project | Install group |
|---|---|---|---|---|
| NumPy | ndarray / vectorized ops | numerical foundations | array operations | core |
| pandas | Series / DataFrame | analytics ecosystem / ETL | initial ingestion and EDA | core |
| Polars | expressions / lazy plans | fast columnar transforms | eager vs lazy CSV processing | core |
| SciPy | scientific algorithms | statistical tests / optimization | hypothesis tests and bootstrap | core |
| scikit-learn | estimators / transformers / pipelines | classical ML | baseline and preprocessing | core |
| XGBoost | boosted trees | structured prediction | boosted-tree experiment | core |
| LightGBM | histogram boosting | efficient tabular boosting | boosted-tree experiment | core |
| CatBoost | categorical-aware boosting | tabular data with categories | boosted-tree experiment | core |
| Optuna | study / trial / sampler | hyperparameter search | XGBoost CV tuning | core |
| TensorFlow / Keras | tensors / layers / GradientTape | neural networks / production DL | tabular MLP | TensorFlow env |
| PyTorch | tensors / autograd / modules | flexible deep learning | tabular MLP | PyTorch + NLP env |
| JAX | functional arrays / transformations | differentiable numerical computing | small MLP and autodiff | JAX env |
| Hugging Face Transformers | pretrained model / tokenizer | NLP transfer learning | emotion-text classification | PyTorch + NLP env |
| LangChain | components / runnables / retrieval | LLM application orchestration | local RAG on project docs | LangChain env |

## What should share an environment?

**Core environment:** NumPy, pandas, Polars, SciPy, scikit-learn, boosting libraries, Optuna, Matplotlib, Seaborn, Jupyter, FastAPI, tests.

**Separate environments:** TensorFlow; PyTorch + Transformers; JAX; LangChain + Chroma + Ollama integration. Keep accelerator-specific package installation aligned to your OS, Python version, and GPU runtime.

## What not to do

- Do not install all deep-learning frameworks into Anaconda `base`.
- Do not install a random CUDA wheel copied from an unrelated machine.
- Do not compare model scores across different train/test partitions.
- Do not claim Transformers is part of the churn model when it uses a separate NLP dataset.
- Do not treat a LangChain RAG demo as evidence that an LLM's answers are factual; retrieval and generation each require evaluation.
