# BBC News Text Classification: A Comparative Evaluation of TF-IDF and Frozen BERT Representations

This repository compares text representations and classifiers for BBC news classification. It uses TF-IDF and frozen BERT embeddings with linear models, tree-based models, nearest neighbours, Naive Bayes and multilayer perceptrons (MLPs).

The study separates model selection from final testing. Articles linked by the near-duplicate rule are kept in the same data partition. Learned preprocessing is fitted within each cross-validation fold. Three representative models and their pairwise comparisons are selected before the final test stage. This stage evaluates 51 primary models; a supplementary analysis compares label formats across paired seeds.

**Status:** one full research-profile run has been completed on a Colab GPU runtime (Python 3.13.16) with [`bbc_news_text_classification.ipynb`](bbc_news_text_classification.ipynb). All results below come from that single run. The detailed discussion is in the notebook's *Findings* cells and *Conclusion*.

## Main findings

1. **TF-IDF is already a very strong baseline.** TF-IDF + LinearSVM and frozen BERT + PCA + one-vs-rest SVM reached almost the same test macro-F1 (98.45% and 98.42%), and each model misclassified 4 of 299 test articles. There is no statistical evidence that frozen BERT is better than TF-IDF on this split, but the result does not prove that the two are equivalent either.
2. **The MLP did not show a clear benefit from its extra complexity.** Its test macro-F1 was 96.75%. The observed gap of about 1.7 percentage points (pp) to both SVM models was not significant after Holm correction. With fixed hyperparameters, its score varied by 1.22 pp across three training seeds (96.75%–97.97%), so a ranking based on one refit needs care.
3. **The effect of dimensionality reduction depends on the classifier.** In the tested configurations, UMAP lowered test macro-F1 for the logistic regression and SVM models by about 2–5.5 pp compared with full embeddings, but raised a single decision tree from 80.78% to 94.75%.
4. **Integer and one-hot labels gave identical predicted classes** in all three paired-seed comparisons. Probability outputs were not compared value by value. This supports consistency between label formats in this run, not a guarantee of identical training in every environment.
5. **Errors concentrate in a few classes.** Sport was classified perfectly by all three representatives. Most test errors involve entertainment and tech. The BERT representatives made more tech errors than TF-IDF, but these class-level scores alone cannot show whether truncation at 512 tokens caused the errors.

## Results

### Data

| Step | Count |
|---|---|
| Kaggle BBC text file | 2,225 |
| After removing exact duplicates | 2,124 (101 removed) |
| Near-duplicate groups | 2,057 (67 groups contain more than one article) |
| Train / validation / test | 1,520 / 305 / 299 |

On the test set, one article is worth about 0.33 pp of accuracy, so many differences between the top models are only one or two articles.

### Pre-selected representatives (test set)

The representatives were chosen before testing: the highest validation macro-F1 for BERT + ML and TF-IDF (ties broken by CV macro-F1), and the lowest validation loss for the MLP.

| Representative | Test accuracy | Test macro-F1 | 95% CI (macro-F1) | Errors |
|---|---|---|---|---|
| BERT + PCA + one-vs-rest SVM (`SVM_OvR__pca`) | 98.66% | 98.42% | 96.67–99.71% | 4 |
| TF-IDF + LinearSVM (`TFIDF_LinearSVM`) | 98.66% | 98.45% | 96.77–99.68% | 4 |
| BERT + MLP, Bayesian Optimization (`MLP_onehot_Bayesian`) | 97.32% | 96.75% | 94.05–98.76% | 8 |

Confidence intervals use 2,000 group-bootstrap resamples, so near-duplicate articles are resampled together. They describe uncertainty for these fitted models on this test population; they do not include variation from retraining or model selection.

### Paired comparisons

Differences are in macro-F1 percentage points (first model minus second model).

| Comparison | Difference | 95% CI | Permutation p | Holm-adjusted p |
|---|---|---|---|---|
| BERT + SVM − TF-IDF + SVM | −0.03 | [−2.28, 2.09] | 0.959 | 0.959 |
| BERT + SVM − BERT + MLP | +1.67 | [0.36, 3.62] | 0.128 | 0.384 |
| TF-IDF + SVM − BERT + MLP | +1.70 | [−0.31, 4.07] | 0.137 | 0.384 |

None of the three planned comparisons is significant at the 0.05 level after Holm correction. In the second row, the bootstrap interval excludes zero while the permutation test does not reject the null hypothesis. Its unadjusted permutation p-value is already 0.128, so Holm correction alone does not explain the difference. The two methods use different resampling distributions, and the intervals are not adjusted for three comparisons. Formal comparisons use the Holm-adjusted permutation p-values, based on 2,000 random group-level permutations per comparison. The result should not be reported as "BERT + SVM is significantly better than the MLP". Exact McNemar was not run because some test groups contain multiple articles.

### Representation effects (test macro-F1)

| Classifier | Full BERT (768-d) | PCA | Unsupervised UMAP | Supervised UMAP |
|---|---|---|---|---|
| SVM | 98.82% | 98.45% | 93.43% | 94.88% |
| Decision tree | 80.78% | 90.93% | 94.75% | 94.26% |
| Gaussian Naive Bayes | 91.75% | 92.06% | 91.84% | 94.92% |

These rows are descriptive and are not part of the planned tests. PCA was searched at 32 and 64 dimensions and UMAP at 2 and 20, so the comparison mixes the reduction method with the amount of compression. After supervised UMAP, several classifiers (OvR and multinomial logistic regression, KNN and OvR SVM) had the same CV macro-F1 when rounded to four decimal places (0.9565). Equal aggregate scores do not show that they made the same errors or that UMAP determined those errors; that would require comparing predictions for individual articles.

### MLP searches

| Search | Labels | Validation loss | Validation macro-F1 | Test macro-F1 |
|---|---|---|---|---|
| Random Search | integer | 0.1076 | 97.60% | 96.73% |
| Random Search | one-hot | 0.1076 | 97.60% | 96.73% |
| Hyperband | one-hot | 0.0888 | 96.94% | 97.51% |
| Bayesian Optimization | one-hot | 0.0864 | 97.61% | 96.75% |

Hyperband scored higher on test, but this was seen only after testing. It is not a reason to change the representative, and it does not show that Hyperband is a better search method.

### Results that must not change the selection

The highest test macro-F1 in the full table, displayed to two decimal places as a percentage, was 98.82% (accuracy 99.00%, 3 errors), reached by `Logistic_OvR__full` and `SVM__full`. These were the highest-scoring models observed after testing, so this ranking is descriptive and does not replace the pre-selected representatives. On validation, the top four BERT + ML models had the same reported metrics and each made six errors; the top seven made six or seven errors. Such small differences do not establish a reliable ranking.

## Files

| File | Purpose |
|---|---|
| [`bbc_news_text_classification.ipynb`](bbc_news_text_classification.ipynb) | Executed research notebook with the code, saved outputs, findings and conclusion. |
| [`README.md`](README.md) | Study overview, main results, execution instructions and limitations. |

These are the two files included in this repository. The dataset is downloaded and checked by the notebook. The notebook also creates `umap_reducer.py` during execution. Model files, embedding caches and result CSVs are generated when the notebook is run; they are not included in the repository.

## Run in VS Code with Colab

1. Install the official **Google Colab** and **Jupyter** extensions in VS Code.
2. Open `bbc_news_text_classification.ipynb`. Use **Select Kernel → Select Another Kernel → Colab**, sign in, and select a GPU runtime.
3. Run the install cell. If pip changed any packages, restart the kernel before importing the libraries and continuing.
4. Set `OUTPUT_DIR` in the settings cell before running it. Use a different folder for every smoke or research run. For persistent results, first mount Google Drive through the extension, then use a path such as `Path('/content/drive/MyDrive/bbc_outputs/research_run_01')`. A path alone does not mount Drive.
5. Start with `PROFILE = 'smoke'` to check the whole workflow with a small search budget. Use `PROFILE = 'research'` for the study, with a fresh output folder and kernel. Smoke results are not benchmark results.
6. `N_JOBS = 2` runs the non-UMAP grid searches in parallel. Use `N_JOBS = 1` if the runtime runs out of memory.
7. Run the cells in order, then save the executed notebook and keep the output folder and `umap_reducer.py`.

If `bbc-text.csv` is missing, the notebook downloads it from Kaggle and verifies its checksum. This needs network access. If the download is unavailable, place the expected CSV on the runtime and set `DATA_PATH` to it; the same checksum check still applies. A local Windows path is not accessible from the remote Colab kernel. The install cell specifies version ranges for selected dependencies, not a complete environment lock. Other libraries, including PyTorch, are expected to be available in the Colab environment. `versions.json` records ten selected library versions, not every installed package.

**UMAP on Colab.** The notebook writes its wrapper to the importable file `umap_reducer.py`. This supports pipeline caching, worker imports and loading saved pipelines in another process. Grid searches containing UMAP run in the main process (`GridSearchCV(n_jobs=1)`), including the optional nested searches. This is a workaround for the worker-process SIGSEGV reported during development on Colab, not a claim that UMAP always fails with parallel execution. Searches without UMAP can still run in parallel.

Official Colab extension instructions: [Colab extension](https://github.com/googlecolab/colab-vscode), [user guide](https://github.com/googlecolab/colab-vscode/wiki/User-Guide), and [known issues](https://github.com/googlecolab/colab-vscode/wiki/Known-Issues-and-Workarounds).

## Data

The notebook downloads the [Kaggle BBC text dataset](https://www.kaggle.com/datasets/prajaktawaikar/bbctext) used by the original project and checks its SHA-256 checksum (`fdaee0f7451cd8db2709d00e992886fe1c387ee332b8c7b7c1554ed3d3e3382e`), so a different file stops the run. The CSV contains `category` and `text` for five categories: business, entertainment, politics, sport and tech.

The source CSV is not bundled with the repository. The executed notebook includes article excerpts in its EDA and error displays. The original data's rights and conditions still apply.

Text is cleaned before exact deduplication. A text with two different labels stops the run. Near duplicates (character 3–5-gram cosine similarity ≥ 0.95) are grouped, and a group is never split across train, validation and test. The split is approximately 71% training, 14% validation and 14% test. It is not a publication-date split.

## Experiment design

### Traditional classifiers

Each classifier is searched separately on four BERT representations:

- full 768-dimensional embeddings;
- PCA (32 or 64 components, selected in CV);
- unsupervised UMAP (2 or 20 components), which ignores labels;
- supervised UMAP (2 or 20 components), which uses only the labels of the current training fold.

The classifiers are OvR logistic regression, multinomial logistic regression, SVM, KNN, decision tree, random forest, gradient boosting, XGBoost, AdaBoost, OvR SVM and Gaussian Naive Bayes. TF-IDF baselines use LinearSVC, logistic regression and Multinomial Naive Bayes.

Scaler, reducer, vocabulary and IDF are fitted within folds of a 5-fold group-aware CV on the training set. For traditional classifiers, the external validation set is used to choose a family representative and inspect validation errors; hyperparameters are chosen using training CV. Final classical models are fitted on the training partition only, not on train plus validation. `RUN_NESTED_CV = True` adds an outer group-aware loop with a new inner search over both representation and classifier parameters. This estimates selection within each classifier, not selection among all classifier families. Nested CV was **off** in the reported run, so the reported CV scores are selection scores and may be optimistic.

### Neural classifiers

PyTorch and Hugging Face (`google-bert/bert-base-uncased`) extract frozen BERT features. Mean pooling uses real tokens only (padding, `[CLS]` and `[SEP]` are excluded), and inputs are truncated at 512 tokens. TensorFlow/Keras trains an MLP on the standardised embeddings.

Random Search, Hyperband and Bayesian Optimization share one model builder, one search space, one batch size and one epoch cap, but not an identical compute budget. They minimise validation cross-entropy; early stopping restores the best weights, and the learning-rate schedule also uses validation loss. The best configuration from each search is refitted once with a fixed seed. Validation guides these choices but does not supply gradient updates. MLP validation scores may be optimistic and should not be used to rank model families against traditional classifiers. The comparison is of frozen representations and downstream classifiers; BERT is not fine-tuned.

Integer and one-hot label formats are compared using fixed hyperparameters selected from the MLP searches and three paired seeds (42, 123 and 2024). Test prediction agreement was 100% in each pair, with macro-F1 of 96.75%, 97.97% and 97.94%, respectively. These supplementary runs do not change model selection, and the best seed must not be selected using these test scores.

### Final evaluation

The run evaluates 44 BERT + ML models (11 classifiers × 4 representations), 3 TF-IDF baselines and 4 MLPs. The study reports:

- accuracy, macro precision/recall/F1, class reports and confusion matrices;
- group-bootstrap confidence intervals for each fitted model;
- paired group-bootstrap intervals for macro-F1 differences;
- group-permutation tests with Holm correction for the three planned comparisons;
- exact McNemar tests only when every test group is a single article (not the case in this run).

Overlap of individual intervals does not determine significance, and a non-significant result does not establish equivalence. Group resampling does not capture training randomness or model-selection uncertainty.

## Generated outputs

When the notebook is run, files are saved under `OUTPUT_DIR` (default `bbc_outputs/`):

- `split_manifest.csv` with category, near-duplicate group and split for every article;
- cached BERT embeddings (`bert_*.npy`);
- fitted pipelines (`.joblib`), Keras models (`.keras`) and `nn_scaler.joblib` under `models/`;
- `ml_validation_results.csv` and `validation_results.csv`;
- `finalists_before_test.json`, written before any test prediction;
- `test_results.csv` and `paired_comparisons.csv`;
- Keras Tuner trials (`tuners/`), TensorBoard logs (`logs/`) and `versions.json`.

Also retain `umap_reducer.py`, which is written in the runtime working directory, outside `OUTPUT_DIR`. It must be importable to load a saved UMAP pipeline. A saved Keras model needs `nn_scaler.joblib` and the same class order. The main notebook does not save the label encoder or a class-map file separately. For this run, the order is `business, entertainment, politics, sport, tech`. Preserve that mapping with any exported model.

The main notebook stores aggregate test results but does not export per-article test predictions or the paired-seed comparison table as separate files. The paired-seed results are displayed in the executed notebook. Archive predictions and group membership separately if you need to independently recompute the paired tests.

**Reruns and caches.** The main notebook does not create a new run directory or enforce a test lock. Reusing `OUTPUT_DIR` overwrites named result files and models; its tuners use `overwrite=True`. Use distinct output directories and preserve the reported run before experimenting. A new directory does not make a previously inspected test set unseen again.

The main notebook prints the resolved BERT commit (this run: `86b5e0934494bd15c9632b12f734a8a67f723594`), but its download calls do not pin that revision. Its embedding-cache key includes the model ID, maximum length and article text, but not the model commit or pooling code. Use a fresh cache when those change. Reproducing the exact encoder requires explicitly loading the recorded revision for both model and tokenizer. Model artifacts also need the original preprocessing, class mapping and compatible library versions.

## Scope and limitations

This is a comparison on one corpus with one external split, from a single run. It does not claim state-of-the-art performance or generalisation to future news. Other limitations are:

- the near-duplicate threshold is a heuristic;
- BERT is frozen, not fine-tuned, and truncated at 512 tokens; 49.0% of politics and 53.6% of tech training articles exceed that limit (test truncation rates were not reported);
- the search budgets are finite and not identical across MLP tuners;
- final models use training data only, with no train-plus-validation refit; neural models additionally use validation for training control;
- most final models were refitted with one seed only;
- the text is lower-case, which weakens the NER-based EDA.

Possible next steps include repeating the final models over several seeds and splits, turning on nested CV, testing the truncation hypothesis (for example with head + tail truncation or chunk-level pooling), comparing PCA and UMAP at matched dimensions, fine-tuning BERT, and evaluating on a second news corpus.
