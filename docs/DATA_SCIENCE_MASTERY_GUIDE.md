# Data Science Mastery Guide — End-to-End Curriculum

This guide is designed as a working syllabus, not a vocabulary list. For every topic, your goal is to learn the concept, explain when it is useful, implement it in Python, identify failure modes, and connect it to a business decision. Use the Telco churn repository as the recurring case study, then repeat the same lifecycle on a time-series, NLP, and computer-vision problem.

---

## 0. The Data Science operating model

Data Science combines statistical reasoning, computation, domain knowledge, and communication to turn data into defensible decisions. Machine Learning is one component of Data Science; a Data Scientist also frames problems, assesses data quality, quantifies uncertainty, communicates limitations, and measures outcomes.

### End-to-end lifecycle

1. **Problem framing:** define the decision, users, constraints, unit of analysis, prediction horizon, and success metric.
2. **Data acquisition:** identify sources, permissions, collection mechanisms, schemas, timestamps, and lineage.
3. **Data understanding:** profile distributions, missingness, duplicates, anomalies, leakage risks, and label quality.
4. **Preparation:** clean, join, transform, encode, engineer, and validate features.
5. **Exploration:** generate hypotheses, visualize patterns, quantify relationships, and separate association from causality.
6. **Modeling:** establish a baseline, train candidate models, tune hyperparameters, and prevent leakage.
7. **Evaluation:** assess generalization, calibration, subgroup performance, uncertainty, and business utility.
8. **Communication:** translate findings into decisions, explain assumptions, and document limitations.
9. **Deployment:** package preprocessing and model together, expose a stable interface, and version artifacts.
10. **Monitoring:** monitor data quality, drift, performance, reliability, fairness, and business impact.
11. **Iteration:** collect feedback, investigate failures, retrain under controlled governance, and retire models when needed.

**Core discipline:** maintain a clear separation between training, validation, and final test data. Fit imputation, scaling, encoding, feature selection, and any learned transformation on training data only. A scikit-learn `Pipeline` helps enforce this rule.

### Frameworks to know

- **CRISP-DM:** business understanding → data understanding → data preparation → modeling → evaluation → deployment.
- **OSEMN:** obtain → scrub → explore → model → interpret.
- **Experiment tracking:** hypothesis, dataset version, split, code revision, parameters, artifacts, metric, and decision.

---

## 1. Python foundations for Data Science

You should be able to write reusable, tested Python—not just notebook cells.

### Language fundamentals

- Variables, primitive types, mutability, identity, equality, truthiness, type conversion.
- Strings, slicing, formatting, regular expressions, Unicode, parsing dates and numbers.
- Lists, tuples, dictionaries, sets, comprehensions, iterators, generators, unpacking.
- Control flow, functions, positional/keyword arguments, defaults, `*args`, `**kwargs`, scope, closures, lambdas.
- Modules, packages, imports, `if __name__ == "__main__"`, virtual environments, dependency management.
- Exceptions, custom exceptions, context managers, file handling, logging.
- Object-oriented programming: classes, composition, inheritance, dataclasses, properties, protocols.
- Type hints, docstrings, code formatting, linting, debugging, profiling, testing.

### Python concepts that matter in analytical workloads

| Concept | Why it matters | Practice |
|---|---|---|
| Iterables and iterators | process records without unnecessary copies | stream a large CSV line by line |
| Generators | reduce memory use | yield validated records from a file |
| Comprehensions | concise transformations | normalize a list of category values |
| `enumerate`, `zip` | pair values with positions or aligned datasets | compare predictions with labels |
| `collections.Counter`, `defaultdict` | frequency and grouping tasks | count rare categorical levels |
| `datetime`, `zoneinfo` | safe time handling | convert event timestamps to UTC |
| `pathlib` | portable file paths | build a data directory structure |
| `logging` | operational diagnostics | log row counts and failed validations |
| `json`, `csv` | interoperable data exchange | create an API request payload |
| `concurrent.futures` | I/O-bound and CPU-bound concurrency patterns | compare threaded file reads with sequential reads |

### Numerical Python

- **NumPy arrays:** homogeneous, n-dimensional data with vectorized operations.
- **Shape and broadcasting:** understand dimensions before applying arithmetic; `(n, 1)` and `(n,)` are not interchangeable in every context.
- **Indexing:** integer, slice, boolean mask, and advanced indexing.
- **Vectorization:** use array operations rather than Python loops when appropriate.
- **Linear algebra:** `dot`, matrix multiplication, transpose, inverse (avoid explicit inverse when solving systems), norms, eigenvalues, singular value decomposition.
- **Randomness:** use `numpy.random.default_rng(seed)` and record seeds for reproducibility.
- **Numerical stability:** floating-point precision, overflow, underflow, rounding, and conditioning.

**Mastery exercise:** implement z-score normalization, min-max scaling, confusion-matrix counts, and a simple gradient-descent loop using NumPy; compare the results with scikit-learn.

---

## 2. Mathematics and statistics foundations

You do not need to become a pure mathematician, but you must understand what model outputs and metrics mean.

### Linear algebra

- Scalars, vectors, matrices, tensors; dimensions and compatible matrix operations.
- Dot products, norms, distance metrics, projections, orthogonality.
- Matrix rank, linear independence, inverse, determinant, eigenvalues/eigenvectors.
- Singular value decomposition (SVD) and low-rank approximation.
- Covariance matrices and positive semidefinite matrices.
- Applications: linear regression, PCA, embeddings, neural-network layers, dimensionality reduction.

### Calculus and optimization

- Functions, limits, derivatives, partial derivatives, chain rule, gradients, Jacobians.
- Gradient descent, stochastic gradient descent, mini-batch optimization.
- Learning rate, momentum, adaptive optimizers (Adam), convergence, local minima, saddle points.
- Convexity and loss surfaces; regularization as a constraint or penalty.
- Backpropagation: efficient application of the chain rule through a computational graph.

### Probability

- Events, sample spaces, conditional probability, independence, Bayes' theorem.
- Random variables, PMF/PDF/CDF, expectation, variance, covariance.
- Common distributions: Bernoulli, Binomial, Geometric, Poisson, Uniform, Normal, Exponential, Gamma, Beta, t, Chi-square, F.
- Law of total probability, law of total expectation, law of large numbers, central limit theorem.
- Sampling, selection bias, survivorship bias, base-rate effects.

### Descriptive and inferential statistics

- Mean, median, mode, range, variance, standard deviation, quantiles, IQR, skewness, kurtosis.
- Population vs sample; sample statistics vs population parameters.
- Sampling distributions, standard errors, confidence intervals, margins of error.
- Hypothesis tests, null/alternative hypotheses, p-values, Type I and Type II errors, statistical power.
- t-tests, z-tests, chi-square tests, ANOVA, non-parametric alternatives, multiple-comparison correction.
- Correlation (Pearson, Spearman), covariance, partial correlation, confounding.
- Effect size and practical significance: a small p-value is not automatically a meaningful business effect.
- Bootstrap and permutation tests for uncertainty when analytic assumptions are awkward.

### Bayesian reasoning

- Prior, likelihood, posterior, conjugate priors, posterior predictive distribution.
- Bayesian updating and credible intervals.
- When Bayesian methods are useful: limited samples, hierarchical data, sequential decisions, explicit prior knowledge.

**Mastery exercise:** calculate confidence intervals for churn rates; compare churn proportions by contract; state assumptions before using a test; explain why association is not causation.

---

## 3. Data acquisition, storage, SQL, and data engineering

A model is only as reliable as the data product that feeds it.

### Data sources and ingestion

- Relational databases, data warehouses, data lakes, lakehouses, APIs, event streams, logs, sensors, surveys, public datasets, web data.
- Batch vs streaming ingestion; micro-batches; CDC (change data capture); event time vs processing time.
- Formats: CSV, TSV, JSON, JSON Lines, XML, Parquet, Avro, ORC, Feather, Arrow.
- Schema-on-read vs schema-on-write; schema evolution; partitioning; compression; columnar vs row-oriented formats.
- API pagination, retries, rate limits, authentication, idempotency, timeouts, backoff.
- Data contracts, metadata, cataloging, lineage, provenance, retention, access control.

### SQL you must master

- `SELECT`, `WHERE`, `CASE`, `GROUP BY`, `HAVING`, `ORDER BY`, `LIMIT`.
- Aggregations, conditional aggregation, `DISTINCT`, null handling, `COALESCE`.
- Joins: inner, left, right, full, semi, anti; join cardinality and duplicate multiplication.
- Set operations: `UNION`, `UNION ALL`, `INTERSECT`, `EXCEPT`.
- CTEs, subqueries, correlated subqueries, recursive CTEs.
- Window functions: `ROW_NUMBER`, `RANK`, `DENSE_RANK`, `LAG`, `LEAD`, running sums, rolling averages, partition frames.
- Date/time functions, string functions, parsing, time zones.
- Data quality SQL: duplicates, null profiling, referential integrity, reconciliation, outlier checks.
- Query plans, indexes, partition pruning, predicate pushdown, statistics, materialized views.
- Transactions, ACID, isolation levels, primary/foreign keys, normalization, slowly changing dimensions.

### pandas and tabular data

- `Series`, `DataFrame`, index alignment, dtypes, nullable types.
- `read_csv`, `read_parquet`, `read_json`, `to_*`; use explicit dtypes and date parsing.
- Selection: `loc`, `iloc`, boolean masks, `query`, `filter`, `select_dtypes`.
- Cleaning: `isna`, `fillna`, `dropna`, `replace`, `astype`, `to_numeric`, `to_datetime`, `duplicated`, `drop_duplicates`.
- Reshaping: `groupby`, `agg`, `transform`, `pivot`, `pivot_table`, `melt`, `stack`, `unstack`, `explode`.
- Combining: `merge`, `join`, `concat`; validate join keys and row counts.
- Time series: `resample`, `rolling`, `expanding`, `shift`, time zones, missing intervals.
- Performance: vectorization, categorical dtype, chunked reads, avoiding row-wise `apply`, memory profiling.

### Data quality controls

Build checks for schema, types, null rate, duplicate key, allowed values, numeric range, timestamp freshness, referential integrity, volume change, distribution shift, and source-to-target reconciliation. Use tools such as Pandera, Great Expectations, or custom pytest checks when appropriate.

**Mastery exercise:** ingest one API dataset and one relational dataset, preserve raw copies, create a curated table, document a data contract, and write SQL checks for row counts, nulls, key uniqueness, and referential integrity.

---

## 4. Exploratory Data Analysis (EDA) and visualization

EDA is structured investigation, not random plotting.

### EDA sequence

1. Confirm dataset shape, grain, units, time span, source, and target definition.
2. Inspect types, cardinality, uniqueness, missingness, duplicates, and impossible values.
3. Analyze univariate distributions and target prevalence.
4. Compare numerical and categorical features against the target.
5. Inspect pairwise relationships, interactions, correlations, and redundancy.
6. Investigate outliers and anomalies with domain context.
7. Form and record hypotheses; distinguish exploratory findings from confirmatory tests.
8. Summarize implications and unresolved questions.

### Visualization toolkit

- Univariate: histogram, KDE, ECDF, box plot, violin plot, count plot.
- Bivariate: scatter, line, grouped bar, box/violin by category, hexbin.
- Multivariate: correlation heatmap, pair plot, facet grid, parallel coordinates.
- Time series: line, seasonal decomposition, autocorrelation plot, rolling statistics.
- Classification: class distribution, ROC, precision-recall, calibration, confusion matrix.
- Communication: titles that state the finding, labeled axes, units, legible scales, color accessibility, uncertainty bands.

### Common EDA traps

- Treating correlation as causation.
- Comparing groups without considering different sample sizes.
- Using a truncated axis that exaggerates small differences.
- Ignoring missing-not-at-random mechanisms.
- Drawing conclusions from multiple comparisons without controlling false discoveries.
- Including post-outcome variables in feature exploration and later leaking them into training.

**Mastery exercise:** produce an EDA report with at least 8 well-chosen plots, 5 quantified observations, 3 hypotheses, and a one-paragraph business summary.

---

## 5. Data preparation and feature engineering

Feature engineering creates model inputs that represent useful information while preserving the time and meaning of the prediction task.

### Missing values

- Diagnose missingness pattern and mechanism: MCAR, MAR, MNAR (conceptual categories, not labels you can prove from a plot alone).
- Numeric imputation: mean, median, constant, KNN, iterative models.
- Categorical imputation: most frequent, explicit `Unknown`, domain-driven category.
- Missingness indicators; when missingness itself carries signal, retain an indicator.
- Fit imputation on training folds only.

### Encoding

- One-hot encoding for nominal categories.
- Ordinal encoding only when ordering is genuine and defensible.
- Binary encoding and frequency encoding for high-cardinality categories, with leakage-safe fit.
- Target encoding with cross-fitting / out-of-fold safeguards.
- Rare category grouping; unknown-category behavior at inference.

### Scaling and transformations

- Standardization (z-score), min-max scaling, robust scaling, max-absolute scaling.
- Log, log1p, Box-Cox, Yeo-Johnson transformations.
- Quantile transforms; discretization/binning; spline features.
- Tree-based models usually do not require scaling; distance-based and gradient-based methods often benefit from it.

### Feature creation

- Domain ratios, counts, recency, frequency, monetary values, tenure groups, interactions, date parts, lags, rolling aggregates.
- Text: token counts, n-grams, TF-IDF, embeddings.
- Time: elapsed time, seasonality, cyclical encoding with sine/cosine.
- Categoricals: interactions and frequency; numerical: ratios and nonlinear transforms.
- Feature selection: variance filter, correlation filtering, mutual information, chi-square, L1, recursive feature elimination, model-based importance.

### Outliers and imbalance

- Outlier detection: IQR, robust z-score, isolation forest, domain rules; decide whether to correct, cap, transform, or retain.
- Class imbalance: class weights, threshold tuning, under/over-sampling, SMOTE variants (apply only within training folds), anomaly framing when appropriate.
- Do not blindly balance the test set; it must reflect the population you expect to score.

### Leakage checklist

- Does every predictor exist at prediction time?
- Was target-derived information used in feature construction?
- Were imputers, encoders, scalers, selectors, or samplers fit using holdout rows?
- Were users or entities split across train and test when they should be grouped?
- Is a random split invalid because observations are temporal?

**Mastery exercise:** add a new tenure feature and a service-count feature to the churn project. Compare performance with and without them using cross-validation; verify that every feature is available at a real scoring timestamp.

---

## 6. Machine Learning foundations

### Learning paradigms

- **Supervised learning:** labeled input-output pairs; regression and classification.
- **Unsupervised learning:** structure without labels; clustering, dimensionality reduction, density estimation.
- **Semi-supervised learning:** small labeled set plus larger unlabeled set.
- **Self-supervised learning:** create learning targets from the data itself, common in language and vision models.
- **Reinforcement learning:** agent, environment, state, action, reward, policy, exploration/exploitation.

### Core supervised algorithms

| Algorithm | Main idea | Strengths | Risks / assumptions |
|---|---|---|---|
| Linear regression | fit a linear conditional mean | interpretable baseline, fast | linearity, influential outliers, collinearity |
| Logistic regression | model log-odds of a class | strong baseline, probabilities, coefficients | linear decision boundary in transformed space |
| k-nearest neighbors | predict from nearby examples | simple, nonlinear | scaling and distance choice matter; slow inference |
| Naive Bayes | apply Bayes with conditional independence assumption | fast, useful for text baselines | independence assumption often unrealistic |
| Decision tree | recursively split feature space | interpretable rules, nonlinear | unstable and prone to overfit |
| Random forest | average decorrelated trees | robust nonlinear baseline | less transparent; can be large |
| Extra Trees | randomized split selection | often fast, variance reduction | interpretability still limited |
| Gradient boosting | sequentially correct residual/errors | high tabular performance | tuning and overfit risk |
| XGBoost / LightGBM / CatBoost | optimized gradient-boosted trees | excellent tabular learners | complex tuning; implementation-specific behavior |
| SVM | find a maximum-margin boundary | effective in moderate dimensions | scaling and kernel choices; probability calibration |
| Neural networks | learn layered nonlinear representations | flexible, representation learning | data and tuning needs; explainability challenges |

### Unsupervised algorithms

- K-means, MiniBatch K-means, Gaussian Mixture Models.
- Hierarchical/agglomerative clustering, DBSCAN, HDBSCAN, OPTICS.
- PCA, Truncated SVD, ICA, NMF, t-SNE, UMAP.
- Isolation Forest, Local Outlier Factor, One-Class SVM for anomaly detection.
- Association rules: support, confidence, lift (Apriori / FP-Growth).

### Model selection and validation

- Baseline first; compare to a simple heuristic.
- Holdout, stratified K-fold, repeated K-fold, group K-fold, leave-one-out, time-series split.
- Cross-validation inside training data; never repeatedly tune against the final test set.
- Nested CV for less biased hyperparameter selection estimates.
- Hyperparameter search: grid, random, successive halving, Bayesian optimization.
- Bias-variance trade-off, underfitting, overfitting, learning curves, regularization.
- Ensembles: bagging, boosting, voting, stacking; stacking requires out-of-fold predictions.

### scikit-learn essentials

- `train_test_split`, `cross_validate`, `cross_val_score`, `GridSearchCV`, `RandomizedSearchCV`.
- `Pipeline`, `ColumnTransformer`, `FeatureUnion`.
- Transformers: `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `OrdinalEncoder`, `PolynomialFeatures`.
- Estimators: `LogisticRegression`, `RandomForestClassifier`, `HistGradientBoostingClassifier`, `RandomForestRegressor`.
- Metrics: `classification_report`, `confusion_matrix`, `roc_auc_score`, `average_precision_score`, `mean_absolute_error`, `root_mean_squared_error`, `r2_score`.
- Model persistence: `joblib`; preserve package versions and feature schema with the artifact.

**Mastery exercise:** implement logistic regression and random forest in a single pipeline, compare cross-validation scores, tune a small parameter grid, and retain a final untouched test set.

---

## 7. Evaluation, thresholds, calibration, and statistical reliability

### Classification metrics

- Confusion matrix: TP, TN, FP, FN.
- Accuracy: correct predictions / all predictions; can mislead with imbalance.
- Precision: TP / (TP + FP); among predicted positives, how many are truly positive?
- Recall / sensitivity: TP / (TP + FN); among actual positives, how many are found?
- Specificity: TN / (TN + FP).
- F1: harmonic mean of precision and recall; F-beta weights recall or precision differently.
- ROC curve and ROC-AUC: ranking behavior across thresholds; may look optimistic on very imbalanced data.
- Precision-recall curve and average precision / PR-AUC: often more revealing when positives are rare.
- Log loss / cross-entropy: penalizes confident wrong probabilities.
- Brier score: mean squared probability error; useful for calibration.
- Balanced accuracy, Matthews correlation coefficient, Cohen's kappa, top-k recall.

### Regression metrics

- MAE, MSE, RMSE, RMSLE, MAPE / sMAPE (understand zero and scale issues), median absolute error.
- R-squared and adjusted R-squared; R-squared can be negative on test data.
- Residual diagnostics: residual vs fitted, normal Q-Q, heteroscedasticity, autocorrelation.
- Prediction intervals and uncertainty estimates.

### Threshold selection

A probability threshold turns a score into an action. The best threshold depends on the cost of false positives, false negatives, available capacity, customer burden, and regulatory risk. Choose it on validation data or via explicit cost/utility analysis; do not optimize it on the final test set.

### Calibration

A calibrated model's predicted probability should correspond to observed frequency over suitable groups of predictions. Use reliability diagrams, calibration curves, Brier score, Platt scaling, or isotonic regression. Calibration can change after deployment as the population changes.

### Confidence and statistical uncertainty

- Bootstrap confidence intervals for metrics.
- Compare models on paired test examples; use appropriate paired tests where justified.
- Report sample size and uncertainty, not only a point estimate.
- Monitor subgroup counts; small groups produce unstable estimates.

**Mastery exercise:** report churn model metrics at two thresholds; explain which business decision each threshold would support and how error costs change the recommendation.

---

## 8. Deep Learning: TensorFlow / Keras, PyTorch, and JAX

### Neural-network foundations

- Neuron, weights, bias, activation, layer, forward pass, loss, gradient, backpropagation.
- Dense layers, ReLU, sigmoid, softmax, tanh, GELU.
- Losses: binary cross-entropy, categorical cross-entropy, sparse categorical cross-entropy, MSE, MAE.
- Optimizers: SGD, momentum, RMSprop, Adam, AdamW.
- Batch size, epoch, learning rate, validation split, early stopping.
- Initialization: Glorot/Xavier, He initialization.
- Regularization: dropout, L1/L2, weight decay, batch normalization, data augmentation.
- Underfitting/overfitting, vanishing/exploding gradients, gradient clipping.

### TensorFlow / Keras workflow

- `tf.data.Dataset`: efficient input pipelines, batching, shuffling, prefetching, caching.
- Keras `Sequential` and Functional API; custom models and custom training loops.
- `model.compile`, `model.fit`, callbacks, `model.evaluate`, `model.predict`.
- Model saving in `.keras` format, loading, inference signatures, reproducibility, TensorBoard.
- GPU/accelerator basics, device placement, mixed precision, distributed training overview.

### Architectures and applications

- **MLP / feed-forward network:** tabular or dense feature inputs; the project uses this.
- **CNN:** local receptive fields and shared kernels; images and spatial signals.
- **RNN, LSTM, GRU:** sequential dependencies; be aware of modern alternatives.
- **Transformers:** attention, positional encodings, encoder/decoder, self-attention; language, vision, multimodal data.
- **Autoencoders:** reconstruction and representation learning; anomaly detection.
- **Embeddings:** learned dense representations for words, users, items, and categories.
- **Transfer learning:** adapt a pretrained model to a downstream task.

### Deep learning cautions for tabular data

A neural network is not automatically superior to boosted trees or logistic regression on small tabular datasets. Compare against strong baselines, use proper validation, account for compute and maintenance cost, and select based on generalization and business utility—not model complexity.

**Mastery exercise:** modify the MLP width, dropout, and learning rate; plot train/validation loss and metrics; describe how early stopping protects against overfitting.

---


## 8A. Framework mastery map: classical ML, deep learning, NLP, and LLM applications

Learn the role of each framework rather than memorizing package APIs. The same data problem can be implemented with different libraries, but they have different abstractions and operational costs.

### scikit-learn
- Core abstraction: estimators with `fit`, `predict`, `predict_proba`, plus transformers and `Pipeline`.
- Master: `ColumnTransformer`, `Pipeline`, cross-validation, `GridSearchCV`, `RandomizedSearchCV`, preprocessing, metrics, calibration, feature selection, clustering, dimensionality reduction, anomaly detection.
- Best fit: classical ML, robust preprocessing, evaluation, and tabular baselines.

### XGBoost, LightGBM, and CatBoost
- **XGBoost:** gradient-boosted trees with regularization, row / column sampling, tree-method choices, and GPU options.
- **LightGBM:** histogram-based tree learning and efficient handling of larger tabular datasets; tune leaf count, depth, minimum child samples, and regularization to control overfitting.
- **CatBoost:** ordered boosting and categorical feature support; learn native categorical handling and when one-hot encoding is unnecessary.
- Master: boosting intuition, bias / variance, learning rate vs number of trees, early stopping, class weights, categorical handling, feature importance caveats, and resource trade-offs.

### TensorFlow / Keras
- Master: tensors, computational graphs, `Sequential` / Functional APIs, Dense layers, activations, loss functions, optimizers, backpropagation, callbacks, `tf.data`, checkpoints, SavedModel / Keras serialization.
- Advanced: CNNs, RNNs / LSTMs, attention, distributed strategies, mixed precision, custom training loops.
- Use when you need a flexible deep-learning ecosystem and production-oriented TensorFlow tooling.

### PyTorch
- Master: tensors and devices, `nn.Module`, `forward`, autograd, `Dataset`, `DataLoader`, loss functions, optimizers, train / eval mode, gradient clipping, schedulers, checkpoints.
- Advanced: transfer learning, CNNs, sequence models, distributed training, mixed precision, TorchScript / export workflows, profiler.
- Be comfortable writing a transparent training loop without hiding all behavior behind a high-level trainer.

### JAX
- Master: `jax.numpy`, immutable-style parameter flow, PRNG keys, `jax.grad`, `jax.value_and_grad`, `jax.jit`, `jax.vmap`, pytree, device placement, and shape-aware compilation.
- Advanced: Flax / Equinox / Haiku ecosystems, Optax optimizers, sharding, parallelism, and accelerator-specific setup.
- JAX is especially useful for composable numerical transformations and high-performance differentiable computing; it has a different programming model from stateful PyTorch / Keras workflows.

### Hugging Face Transformers
- Master: tokenizers, token IDs, attention masks, pretrained checkpoints, Auto classes, model heads, fine-tuning, `Trainer`, evaluation, model / tokenizer save-load, Hub authentication and caching.
- Understand transfer learning, sequence classification, token classification, question answering, text generation, embeddings, and parameter-efficient fine-tuning (LoRA / PEFT).
- Always record model identifier, dataset provenance, tokenizer configuration, maximum sequence length, label mapping, evaluation split, and license.

### LangChain and retrieval-augmented generation
- Master: chat model interface, embeddings, document loaders, text splitters, vector stores, retrievers, prompt templates, output parsers, tool calling, structured outputs, and runnable composition.
- RAG pipeline: ingest → split → embed → index → retrieve → assemble context → generate → evaluate.
- Advanced: metadata filtering, hybrid search, reranking, multi-query retrieval, tool permissions, tracing, prompt-injection controls, observability, and offline evaluation.
- LangChain is orchestration; it is not itself a foundation model or a guarantee of reliable answers. Keep the LLM grounded in retrieved evidence and test retrieval separately from generation.

### SciPy
- Master `scipy.stats` distributions, descriptive statistics, chi-square tests, t-tests, rank tests, correlation, bootstrap support, `scipy.optimize`, sparse matrices, distances, and signal processing.
- Know test assumptions and effect sizes. A p-value alone does not establish practical importance or causality.

### Optuna
- Master `Study`, `Trial`, samplers, pruners, objective functions, search spaces, categorical / integer / log-scale parameters, storage, reproducibility, and trial inspection.
- Tune on training folds; choose an objective that matches the business goal. Do not repeatedly optimize against the final test data.

### Polars
- Master eager DataFrames, expressions, selectors, `select`, `with_columns`, `filter`, `group_by`, joins, lazy scans, query plans, streaming, and Arrow / pandas interoperability.
- Understand when Polars is beneficial and where pandas integration is still more mature. Benchmark memory and execution on representative data.

### Framework comparison exercise
Implement the same structured churn baseline with scikit-learn, XGBoost, LightGBM, CatBoost, TensorFlow, PyTorch, and JAX. Keep identical partitions and evaluation metrics. Compare PR-AUC, recall at a selected precision, calibration, fit time, inference latency, memory use, complexity, and model maintenance cost. Do not rank frameworks on a single metric alone.

---

## 9. Specialization areas to add after core foundations

Do not attempt to master all specializations simultaneously. Learn the common pipeline first, then choose an area based on work or interest.

### Time-series forecasting

- Trend, seasonality, cycles, stationarity, differencing, decomposition.
- ACF/PACF, AR, MA, ARMA, ARIMA, SARIMA, Exponential Smoothing, Prophet-style additive models.
- Lag features, rolling windows, calendar/holiday features, exogenous variables.
- Walk-forward validation, expanding/rolling windows, horizon-specific metrics, prediction intervals.
- Avoid random splits; respect temporal ordering and data availability.

### Natural Language Processing (NLP)

- Tokenization, normalization, stop words, stemming, lemmatization.
- N-grams, bag of words, TF-IDF, sparse linear baselines.
- Word2Vec, GloVe, FastText; contextual embeddings.
- Sequence models, attention, Transformers, BERT-style encoders, generative LLMs.
- Tasks: classification, NER, sentiment, summarization, question answering, retrieval.
- Evaluation: precision/recall/F1, BLEU/ROUGE limitations, human evaluation, hallucination and safety evaluation.

### Computer vision

- Pixels, color spaces, resizing, normalization, augmentation.
- Classification, detection, segmentation, OCR, object tracking.
- CNNs, residual networks, vision transformers, pretrained backbones.
- Data leakage through near-duplicate images; class imbalance; annotation quality.
- Metrics: accuracy, top-k, IoU, Dice, mAP, precision/recall at IoU thresholds.

### Recommender systems

- Popularity and content-based baselines.
- Collaborative filtering, matrix factorization, implicit feedback.
- Candidate generation and ranking; cold start; exploration.
- Offline ranking metrics (Precision@K, Recall@K, MAP, NDCG) and online experiments.

### Causal inference and experimentation

- Potential outcomes, treatment/control, randomization, confounding, selection bias.
- A/B testing, randomization checks, sample-size/power planning, guardrail metrics.
- Difference-in-differences, matching, inverse propensity weighting, regression discontinuity, instrumental variables (learn assumptions carefully).
- Uplift modeling and heterogeneous treatment effects.
- Distinguish prediction (“who is likely to churn?”) from intervention (“who will be retained because of an offer?”).

### Survival analysis

- Censoring, survival function, hazard, Kaplan-Meier, log-rank test, Cox proportional hazards model.
- Time-to-event prediction and censoring-aware evaluation.

### Graph and network analytics

- Nodes, edges, directed/weighted graphs, degree, centrality, communities, link prediction.
- Graph embeddings, graph neural networks; data leakage through graph connectivity.

### Geospatial analytics

- Coordinate reference systems, projections, spatial joins, point-in-polygon, distance calculations.
- Spatial autocorrelation and spatial validation; nearby train/test points may leak geographic context.

### Anomaly detection and rare events

- Statistical control limits, robust distances, Isolation Forest, LOF, One-Class SVM, autoencoders.
- Precision at alert budget, event-level metrics, alert fatigue, delayed labels.

---

## 10. Interpretability, fairness, privacy, and governance

### Interpretability

- Global vs local explanations; model coefficients, permutation importance, partial dependence, ICE, SHAP concepts.
- Correlated features can divide or distort importance; feature importance is not causal attribution.
- Explain the input, model behavior, uncertainty, intended use, and known failure cases.

### Fairness and responsible AI

- Define the harm and protected/relevant groups before choosing a fairness metric.
- Inspect subgroup sample sizes, false-positive and false-negative rates, calibration, and selection rates.
- Metrics may conflict; parity is not one universal definition of fairness.
- Review proxy variables, feedback loops, disparate impact, accessibility, human oversight, contestability.
- Document why a model should or should not be used for a given decision.

### Privacy and security

- Data minimization, purpose limitation, consent/legal basis, retention, de-identification limits.
- Access control, encryption, secrets management, audit trails, secure model endpoints.
- Model inversion, membership inference, data extraction, prompt injection for LLM pipelines.
- Never commit personally identifiable information, private datasets, credentials, or production model artifacts containing sensitive training data.

### Governance artifacts

- Dataset card, data contract, model card, experiment record, model-risk assessment, approval history, monitoring plan, rollback plan.

---

## 11. Deployment, MLOps, and production operation

A useful model must run reliably and remain useful after deployment.

### Model packaging and serving

- Persist preprocessing and model together; version schema and feature order.
- REST APIs, batch scoring, streaming inference, asynchronous tasks.
- FastAPI, Pydantic request validation, response contracts, health checks, readiness checks.
- Docker image, environment variables, secrets, resource limits, logging, tracing.
- Batch vs online inference trade-offs; latency, throughput, cost, availability.

### MLOps building blocks

- Experiment tracking: MLflow, Weights & Biases, or an internal equivalent.
- Model registry and lifecycle stages: candidate, approved, production, archived.
- Data/model versioning: DVC, lakehouse time travel, immutable snapshots.
- Feature store concepts: offline/online consistency, point-in-time joins, freshness.
- CI/CD: lint, unit tests, integration tests, data validation, model validation, build, deploy, rollback.
- Orchestration: Airflow, Prefect, Dagster, cloud-native schedulers.
- Monitoring: request latency, error rate, throughput, feature quality, missingness, drift, prediction distribution, calibration, delayed-label performance, business outcomes.
- Retraining policy: scheduled vs trigger-based; approval gates and reproducibility.

### Drift concepts

- Covariate/data drift: input distribution changes.
- Concept drift: relationship between predictors and target changes.
- Prior/label shift: target prevalence changes.
- Performance drift: predictive quality falls on newly labeled data.
- Drift alerts are not proof that a model is failing; validate against labeled outcomes and business impact.

### Testing levels

- Unit: functions, transforms, metric calculations.
- Data contract: schema, types, nulls, constraints, ranges.
- Integration: data loader → preprocessing → model → API.
- Model validation: baseline comparison, minimum metric, subgroup thresholds, calibration.
- Load and latency tests; security tests; rollback drills.

**Mastery exercise:** package the project API in Docker, add a CI workflow, write a schema contract test, and document monitoring signals plus rollback steps.

---

## 12. Communication, product thinking, and business impact

A strong Data Scientist explains the decision and trade-offs, not only the algorithm.

- Translate vague requests into a measurable target and decision.
- Identify the unit of analysis, prediction horizon, stakeholders, and cost of errors.
- Distinguish leading indicators, lagging indicators, model metrics, and business KPIs.
- Use concise narratives: context → analysis → finding → implication → recommendation → caveat.
- Present a simple baseline and a challenger; justify complexity with measurable improvement.
- Quantify uncertainty, deployment costs, intervention capacity, and opportunity cost.
- Communicate what the model cannot tell you.
- Maintain an experiment log and decision record.

### Suggested project verbal-demo template

1. **Business problem:** what decision needed support?
2. **Data:** source, grain, target definition, scope, quality risks.
3. **Architecture:** ingestion → validation → EDA → preprocessing → training → evaluation → serving.
4. **Personal implementation:** which modules, transformations, models, tests, and endpoints did you build?
5. **Model choice:** why the baseline, why the challenger, and why not a more complex model?
6. **Evaluation:** which metrics and split strategy, and why?
7. **Failure modes:** leakage, imbalance, drift, fairness, calibration, data quality.
8. **Outcome:** only state measured results; never invent business savings or production lift.
9. **Next steps:** time-based validation, experiment design, monitoring, and controlled deployment.

---

## 13. A 16-week project-based mastery plan

Assume 8–12 focused hours weekly. Increase the time if Python, statistics, or SQL is new to you.

| Week | Focus | Deliverable |
|---|---|---|
| 1 | Python foundations, Git, environments, functions, tests | reusable Python package + 10 unit tests |
| 2 | NumPy, pandas, SQL joins and windows | data profiling script + SQL practice notebook |
| 3 | Probability, descriptive statistics, hypothesis testing | statistical analysis report |
| 4 | Data acquisition, contracts, quality validation | reproducible data loader + validation suite |
| 5 | EDA and visualization | EDA notebook with an executive summary |
| 6 | Cleaning, encoding, scaling, feature engineering | reusable preprocessing pipeline |
| 7 | Regression and classification foundations | baseline models with cross-validation |
| 8 | Trees, ensembles, boosting, tuning | model comparison and tuning report |
| 9 | Metrics, imbalance, calibration, thresholds | decision-focused evaluation memo |
| 10 | TensorFlow/Keras and neural networks | trained MLP + training curves |
| 11 | Unsupervised learning and anomaly detection | customer segmentation or anomaly mini-case |
| 12 | Time series or NLP specialization | second project in chosen specialization |
| 13 | Explainability, fairness, privacy, causal reasoning | model card + subgroup review |
| 14 | FastAPI, Docker, model packaging | local inference API and container |
| 15 | CI/CD, experiment tracking, monitoring | automated tests + deployment/monitoring plan |
| 16 | Capstone polish, interview demo, portfolio | GitHub repository, README, demo, presentation |

### Weekly routine

- 25% theory and notes.
- 55% implementation and debugging.
- 10% reviewing mistakes and writing tests.
- 10% explaining the result aloud or in a short technical write-up.

### Mastery checkpoints

You are progressing when you can:

- explain a concept without memorized wording;
- choose a method and explain why alternatives are weaker for the task;
- implement it from a blank file;
- test edge cases and diagnose failure modes;
- explain leakage and validation risks;
- interpret results in business terms;
- reproduce the analysis from a clean environment;
- communicate uncertainty and limitations clearly.

---

## 14. Portfolio projects to prove breadth

Build these in increasing complexity. Use public or synthetic data, document licenses, and keep each project reproducible.

1. **Customer churn classifier:** this repository; supervised classification + serving.
2. **House-price regression:** feature pipelines, residual analysis, regression metrics, quantile uncertainty.
3. **Customer segmentation:** scaling, K-means, hierarchical clustering, PCA, segment profiling.
4. **Fraud / rare-event detection:** imbalance, PR-AUC, threshold economics, anomaly methods.
5. **Sales or demand forecasting:** time-based split, lags, seasonality, forecast intervals.
6. **NLP review classifier:** TF-IDF baseline vs Transformer, error taxonomy.
7. **Image classifier:** transfer learning, augmentation, confusion analysis.
8. **Recommendation system:** implicit feedback, ranking metrics, offline/online evaluation distinction.
9. **A/B test analysis:** power, confidence intervals, guardrails, practical significance.
10. **End-to-end ML operations:** data quality checks, training pipeline, model registry, API, monitoring, rollback.

## 15. Interview preparation checklist

Be ready to answer and implement:

- Difference between Data Science, ML, AI, and Deep Learning.
- Bias vs variance; overfitting vs underfitting; regularization.
- Why split data; stratification vs grouping vs time split.
- Data leakage examples and how pipelines prevent them.
- Missing data strategies and when imputation can bias results.
- One-hot vs ordinal vs target encoding.
- Scaling requirements for linear, distance-based, tree, and neural models.
- Logistic regression assumptions and coefficient interpretation.
- Random forest vs gradient boosting; bagging vs boosting.
- ROC-AUC vs PR-AUC; precision vs recall; threshold trade-offs.
- Imbalanced classification and why accuracy is inadequate.
- Cross-validation, hyperparameter tuning, and untouched test sets.
- Neural-network loss, optimizer, learning rate, epochs, batches, dropout, early stopping.
- Explainability vs causality; feature importance limitations.
- Data drift vs concept drift; monitoring and retraining.
- Model serving, API schema, Docker, CI/CD, experiment tracking.
- Fairness, privacy, consent, and human oversight.
- How model output changes an actual business decision and how impact would be measured.

---

## 16. Recommended reference docs

Use official documentation as the source of truth for APIs and version-specific behavior:

- Python: <https://docs.python.org/3/>
- NumPy: <https://numpy.org/doc/stable/>
- pandas: <https://pandas.pydata.org/docs/>
- SciPy: <https://docs.scipy.org/doc/scipy/>
- Matplotlib: <https://matplotlib.org/stable/>
- Seaborn: <https://seaborn.pydata.org/>
- scikit-learn: <https://scikit-learn.org/stable/user_guide.html>
- TensorFlow: <https://www.tensorflow.org/guide>
- Keras: <https://keras.io/guides/>
- FastAPI: <https://fastapi.tiangolo.com/>
- pytest: <https://docs.pytest.org/>
- GitHub Actions: <https://docs.github.com/actions>
- Docker: <https://docs.docker.com/>
- MLflow: <https://mlflow.org/docs/latest/>

Do not try to memorize every library API. Learn the underlying idea, know where the official reference lives, and practise applying it to a real task.

### Additional official documentation for the expanded project

- PyTorch: https://pytorch.org/get-started/locally/
- JAX: https://docs.jax.dev/en/latest/installation.html
- TensorFlow: https://www.tensorflow.org/install
- Hugging Face Transformers: https://huggingface.co/docs/transformers/en/installation
- LangChain integrations: https://reference.langchain.com/python/integrations/overview
- XGBoost: https://xgboost.readthedocs.io/en/stable/install.html
- LightGBM: https://lightgbm.readthedocs.io/en/stable/Installation-Guide.html
- CatBoost: https://catboost.ai/docs/en/concepts/python-installation
- SciPy: https://docs.scipy.org/doc/scipy/
- Optuna: https://optuna.readthedocs.io/en/stable/installation.html
- Polars: https://docs.pola.rs/user-guide/installation/
