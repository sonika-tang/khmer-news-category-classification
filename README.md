# Khmer News Article Classification

Supervised multi-class text classification of Khmer news articles into six categories: **politics, economy, entertainment, sport, technology, and life**.

Khmer is a low-resource language written without spaces between words, making conventional text-processing pipelines challenging to apply directly. This project builds a labeled Khmer news dataset and compares classical machine learning and transformer-based classifiers in terms of predictive performance and computational cost. It also investigates the effect of text cleaning and evaluates how well models generalize to an unseen news source.

> **Course:** Fundamental of Machine Learning · **Group 4**  
> **Lecturers:** Mr. Soklay HENG, Ms. Sokchovy MONIRATH

---

## Table of Contents

- [Current Status](#current-status)
- [Objectives](#objectives)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Reproducibility](#reproducibility)
- [Results and Discussion](#results-and-discussion)
- [Demo](#demo)
- [Known Limitations](#known-limitations)
- [Data Availability and Ethics](#data-availability-and-ethics)
- [Team](#team)
- [Acknowledgements](#acknowledgements)
- [References](#references)

---

## Current Status

| Stage | Status |
|---|---|
| Data collection and label mapping | Completed |
| Data cleaning, duplicate review, label review, and splits | Completed |
| Exploratory data analysis | Completed |
| Classical model training and validation | Completed |
| XLM-RoBERTa fine-tuning | Completed |
| Random-split test evaluation | Completed |
| DAP News source-holdout evaluation | Completed |
| Error analysis and model comparison | Completed |
| Streamlit demonstration | Available |

**Dataset version 1.1 is frozen**. It replaces version 1.0 following the cleaning and label-review audit.

## Objectives

- Build a labeled Khmer news dataset covering six categories.
- Implement and compare three classification approaches:
  - TF-IDF + Logistic Regression (baseline).
  - TF-IDF + Support Vector Machine (SVM).
  - Fine-tuned XLM-RoBERTa.
- Investigate the effect of text cleaning by comparing models trained on raw and cleaned text.
- Evaluate classification performance using accuracy, precision, recall, and macro-F1.
- Compare computational costs, including training time, inference time, and model size.
- Analyze classification errors and evaluate generalization to a news source excluded from training.

## Dataset

The articles were collected from four Cambodian news websites as part of our Information Web Retrieval & Analytics course project. This repository uses a frozen, checksummed snapshot of that crawl (`data/ir_snapshot/`).

### Data Sources

| Source | Labeled (raw) | After cleaning |
|---|---:|---:|
| Kampuchea Thmey | 875 | 875 |
| DAP News | 929 | 903 |
| CEN | 750 | 651 |
| Koh Santepheap | 950 | 882 |
| **Total** | **3,504** | **3,311** |

### Initial Class Distribution

The following counts represent the labeled articles before the approved exclusions.

| Class | Articles |
|---|---:|
| Politics | 600 |
| Economy | 600 |
| Entertainment | 579 |
| Sport | 600 |
| Technology | 600 |
| Life | 525 |
| **Total** | **3,504** |

Labels were derived from each website's original news sections and mapped to a shared six-class classification scheme in [`config.json`](config.json).

### Final Dataset

After the approved exclusions and label-review decisions, **3,311 articles** remain.

- 3,295 articles have confirmed class labels.
- 16 articles have uncertain labels and are marked `unscored`.
- 27 articles were excluded as unusable (26 English-only articles and one audio introduction).
- 166 articles were excluded as out of scope (heritage-culture and horoscopes).
- 45 labels differ from their original website labels following review.

Final class distribution:

| Class | Articles |
|---|---:|
| Politics | 608 |
| Economy | 577 |
| Entertainment | 493 |
| Sport | 623 |
| Technology | 470 |
| Life | 524 |
| **Total labeled** | **3,295** |

### Data Preparation Workflow

The data preparation process is implemented in `notebooks/02_prepare_clean.ipynb`.

1. Verify the raw crawl snapshot using its checksums.
2. Map website-specific sections to the six classification categories.
3. Apply approved exclusions and label-review decisions.
4. Normalize, clean, and segment Khmer text.
5. Identify near-duplicate candidates and apply manual review decisions.
6. Group related articles to prevent data leakage across splits.
7. Assign reproducible train, validation, and test splits.
8. Validate the generated dataset against the freeze manifest.

All review decisions are recorded in `data/review/`. The original raw data is never modified.

### Review Files

The project owner selected a simplified review format. These files record final decisions only; they do not contain reasons, reviewer notes, or approval history.

| File | Purpose | Main Decision Field |
|---|---|---|
| `d1_exclusions.csv` | 27 unusable articles | `decision`: `EXCLUDE` |
| `d5_review.csv` | 207 scope and label decisions | `final_action`: `keep` / `exclude` |
| `duplicate_review.csv` | 75 candidate duplicate pairs | `verdict`: `duplicate` / `not_duplicate` |
| `label_decisions.csv` | 8 later label decisions | `final_label` |
| `uncertain_labels.csv` | 22 articles without reliable labels | Listed articles are considered uncertain |

### Duplicate Review

A total of 75 candidate duplicate pairs were reviewed:

- 30 pairs were classified as duplicates.
- 45 pairs were classified as non-duplicates.
- No pairs remain pending.

The verdicts were determined by the project owner. Among the 30 duplicate pairs, 25 have both articles in the dataset. Neither article was deleted; related articles always share the same split. The remaining five pairs involve excluded articles.

### Label Review

- D5 reviewed 207 out-of-scope candidates: 166 were excluded and 41 were retained, including 39 relabeled articles. Recommendations were AI-assisted and accepted by the project owner; this was not a team consensus.
- Two duplicate pairs contained conflicting labels. `cen_929226` changed from politics to sport, while `dap_626506` changed from economy to entertainment.
- Three reviewers independently examined a sample of 115 articles:
  - 89 labels were considered correct by majority.
  - 18 labels were considered incorrect.
  - 4 were ambiguous.
  - 4 had no reviewer majority.

Four incorrect labels were corrected. The remaining 22 articles were classified as uncertain: six were already excluded, and 16 remain in the dataset as `unscored`.

## Methodology

### Overall Workflow

```
IR snapshot ─► label mapping ─► review decisions ─► cleaning & normalization ─► Khmer word segmentation
                                                                                      │
           grouped, stratified 70 / 10 / 20 split (fixed seed)  ◄─────────────────────┘
                                         │
        ┌───────────────────┬────────────┴──────────┬───────────────────────────┐
 Majority baseline   TF-IDF + LogReg        TF-IDF + SVM                 XLM-RoBERTa
                                         │
               validation (model selection)  ─►  test set (final evaluation, pending)
```

### Preprocessing

Khmer text requires language-specific processing because words are not separated by conventional whitespace.

The preprocessing pipeline includes:

- Unicode NFC normalization.
- Zero-width character removal.
- Spelling, digit, and spacing normalization.
- Boilerplate removal.
- Khmer word segmentation using `khmer-nltk`.

### Near-Duplicate Detection

Near-duplicate candidates were identified using:

- Character 5-gram TF-IDF similarity above 0.8.
- Shorter-article overlap above 0.75.

These thresholds are heuristic. Candidate pairs were reviewed manually, and related articles were grouped to prevent cross-split leakage.

### Data Splitting

The primary dataset uses a grouped, stratified 70/10/20 split:

- Training: 70%.
- Validation: 10%.
- Testing: 20%.

The split uses seed 42 and balances class and website distributions while keeping article groups together.

Each article's split assignment is determined by a hash of the seed and article ID, ensuring reproducibility.

A second split, `split_heldout`, is used for cross-source evaluation. All DAP News articles are reserved for testing, while the other three sources are used for training and validation. Articles grouped with DAP News articles are excluded from this experiment.

| Split | Train | Validation | Test | Unscored |
|---|---:|---:|---:|---:|
| `split` | 2,303 | 329 | 663 | 16 |
| `split_heldout` | 2,091 | 302 | 897 | 21 |

### Model Development

Three classification approaches were investigated.

**1. TF-IDF + Logistic Regression**

A classical machine learning baseline using TF-IDF features extracted from segmented Khmer words.

**2. TF-IDF + Linear SVM**

A linear Support Vector Machine trained using TF-IDF representations. Both word-based and character-based features were investigated, including raw and cleaned text.

**3. Fine-tuned XLM-RoBERTa**

A multilingual transformer model fine-tuned for six-class Khmer news classification using its own subword tokenizer.

### Model Selection and Evaluation

- Classical models use 5-fold grouped, stratified cross-validation (`StratifiedGroupKFold`) on the training set.
- Hyperparameters are selected using cross-validation macro-F1.
- XLM-RoBERTa settings, including learning rate, batch size, and maximum sequence length, are selected using validation macro-F1.
- Class-balanced weights are used to address class imbalance.

The evaluation considers:

- Accuracy.
- Macro precision.
- Macro recall.
- Macro-F1.
- Per-class F1.
- Confusion matrices.
- Training time.
- Inference time per article.
- Model size.

### Experimental Considerations

**Raw vs. cleaned text:** A matched character-SVM experiment investigates the effect of text cleaning. Results differ between cross-validation and validation, so cleaning did not demonstrate a consistent classification improvement.

**Cross-source generalization:** A separate experiment trains on three news sources and evaluates on unseen DAP News articles.

## Repository Structure

```text
├── config.json
├── requirements.txt
├── data/
│   ├── ir_snapshot/
│   ├── dataset_raw.jsonl
│   ├── dataset_clean.jsonl
│   ├── splits.csv
│   ├── freeze_manifest.json
│   └── review/
├── notebooks/
│   ├── 01_eda_raw.ipynb
│   ├── 02_prepare_clean.ipynb
│   ├── 03_eda_clean.ipynb
│   ├── 04_tfidf_logreg.ipynb
│   ├── 05_tfidf_svm.ipynb
│   ├── 06_xlmr.ipynb
│   ├── 07_final_evaluation.ipynb
│   └── utils.py
├── docs/
│   ├── dataset.md
│   ├── cleaning_audit.md
│   └── progress_log.md
├── results/
│   ├── validation_log.csv
│   ├── test_results.csv
│   ├── confusion_*.png
│   ├── confusion_heldout.png
│   └── error_review.csv
├── models/
└── demo/
    └── app.py
```

| Directory / File | Description |
|---|---|
| `config.json` | Label mapping, random seed, split ratios, and paths |
| `requirements.txt` | Pinned Python dependencies |
| `data/` | Raw and processed datasets, splits, and review decisions |
| `notebooks/` | Data preparation, EDA, training, and evaluation notebooks |
| `docs/` | Dataset documentation, cleaning audit, and progress log |
| `results/` | Experiment metrics, confusion matrices, and error analysis |
| `models/` | Trained model artifacts (not tracked by Git) |
| `demo/` | Streamlit application |

## Getting Started

### Prerequisites

- Python 3.14 
- Git.
- JupyterLab.
- A GPU for XLM-RoBERTa fine-tuning. Google Colab is sufficient.

### Installation

Clone the repository:

```bash
git clone https://github.com/sonika-tang/khmer-news-category-classification.git

cd khmer-news-category-classification
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux / macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### Running the Notebooks

Start JupyterLab:

```bash
jupyter lab
```

Run the notebooks in numerical order:

| Step | Notebook | Purpose |
|---|---|---|
| 1 | `01_eda_raw.ipynb` | Raw dataset exploration and initial decisions |
| 2 | `02_prepare_clean.ipynb` | Label mapping, cleaning, duplicate grouping, and splitting |
| 3 | `03_eda_clean.ipynb` | Cleaned dataset analysis and visualizations |
| 4 | `04_tfidf_logreg.ipynb` | Logistic Regression baseline |
| 5 | `05_tfidf_svm.ipynb` | SVM and raw vs. cleaned text experiments |
| 6 | `06_xlmr.ipynb` | XLM-RoBERTa fine-tuning |
| 7 | `07_final_evaluation.ipynb` | Final evaluation and error analysis |

Notebooks import `utils.py` from the same directory. Start Jupyter from the repository root or `notebooks/`.

For Google Colab, use the setup cell at the beginning of `06_xlmr.ipynb`.

**Dataset validation:** Notebook 02 rebuilds the generated dataset files, validates them, and checks them against the freeze manifest. The project owner also maintains a local pytest suite that is not included in this repository.

To execute notebook 02 without manually opening Jupyter:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/02_prepare_clean.ipynb
```

This command rewrites the generated dataset files.

## Reproducibility

The project follows several practices to make experiments reproducible:

- **Frozen source snapshot:** `data/ir_snapshot/` is never modified. Its source commit and SHA-256 checksums are recorded in `MANIFEST.json`.
- **Frozen dataset:** `data/freeze_manifest.json` stores checksums, counts, and settings for the approved dataset.
- **Fixed random seed:** All experiments use seed `42`, defined in `config.json`.
- **Pinned dependencies:** Exact package versions are recorded in `requirements.txt`.
- **Shared preprocessing:** Text cleaning and segmentation are implemented in `notebooks/utils.py` and reused across models and the demo.
- **Experiment logging:** Validation experiments are recorded in `results/validation_log.csv`.

**Test-set discipline:** Final random-split evaluation is documented in `07_final_evaluation.ipynb`. However, the random test split was evaluated once during XLM-RoBERTa tuning, so it should not be considered an untouched holdout. The DAP News source-holdout experiment remains unaffected.

## Results and Discussion

### Validation Results

The following results were obtained using the cleaned dataset (version 1.1) and 329 validation articles.

| Model | Selected Setting | CV Macro-F1 | Validation Accuracy | Validation Macro-F1 |
|---|---|---:|---:|---:|
| Majority baseline | Most frequent training label | — | 0.1884 | 0.0529 |
| TF-IDF + Logistic Regression | Words, unigram, `min_df=1`, `C=10` | 0.9028 | 0.9271 | 0.9249 |
| TF-IDF + Linear SVM | Words, unigram/bigram, `min_df=1`, `C=10` | 0.9078 | 0.9362 | 0.9340 |
| XLM-RoBERTa | LR 2e-5, batch 8, max length 256 | — | 0.9331 | 0.9318 |

### Final Random-Split Test Results

The following results were obtained using 663 test articles. Remember that this split was previously evaluated once during XLM-RoBERTa tuning.

| Model | Accuracy | Macro-F1 | Training Time (s) | Inference (ms/article) | Model Size (MB) |
|---|---:|---:|---:|---:|---:|
| Majority baseline | 0.1885 | 0.0529 | 0.00 | 0.000 | 0.00 |
| TF-IDF + Logistic Regression (clean words) | 0.9035 | 0.9007 | 0.69 | 0.091 | 2.19 |
| TF-IDF + Linear SVM (clean words) | 0.9140 | 0.9115 | 13.70 | 0.205 | 29.08 |
| **TF-IDF + Linear SVM (raw characters)** | **0.9186** | **0.9159** | 85.53 | 2.318 | 35.57 |
| XLM-RoBERTa | 0.8778 | 0.8721 | 948.30 | 43.284 | 1,077.01 |

The raw-character TF-IDF + Linear SVM achieved the highest random-split test accuracy and macro-F1 among the evaluated models.

Per-class metrics and additional measurements are available in [`results/test_results.csv`](results/test_results.csv). Confusion matrices are available in `results/confusion_*.png`.

### Key Findings

**1. Classical ML outperformed the transformer model in this experiment.**

Raw character TF-IDF + Linear SVM achieved 91.86% accuracy and 91.59% macro-F1, outperforming fine-tuned XLM-RoBERTa on the random test split.

**2. Character-based features were effective for Khmer text.**

Character n-grams can capture useful subword patterns without relying entirely on accurate word segmentation. The raw-character SVM achieved the best overall random-split test performance.

**3. Text cleaning did not show a consistent improvement.**

In the matched character-SVM comparison:

| Text Representation | CV Macro-F1 | Validation Macro-F1 |
|---|---:|---:|
| Raw text | 0.9158 | 0.9277 |
| Cleaned text | 0.9075 | 0.9341 |

Raw text performed better in cross-validation, while cleaned text performed better on validation. Therefore, these results do not establish a consistent benefit from cleaning.

The final comparison between raw-character SVM and clean-word SVM also changes the feature representation, so it cannot isolate the effect of cleaning.

**4. Classical models had substantially lower computational costs.**

Compared with XLM-RoBERTa, the classical models required much less training time, inference time, and storage.

**5. Cross-source generalization remains challenging.**

Performance dropped when evaluating on unseen DAP News articles, indicating that high random-split performance does not necessarily translate to strong generalization across different publishers.

### DAP News Source-Holdout Evaluation

The raw-character TF-IDF + Linear SVM was evaluated on 897 held-out DAP News articles, with training and validation data from the other three sources.

| Evaluation | Accuracy | Macro-F1 |
|---|---:|---:|
| Random test split | 0.9186 | 0.9159 |
| DAP News source holdout | 0.8105 | 0.7975 |

Economy and technology experienced the largest class-F1 drops.

This suggests weaker cross-source generalization, although the experiment does not establish a single cause for the performance difference.

### Dataset and Experimental Limitations

Several factors should be considered when interpreting the results:

- Only 115 articles were reviewed by three human reviewers, and 18 were identified as incorrectly labeled.
- Some labels that were not manually reviewed may also be incorrect.
- Near-duplicate detection uses heuristic similarity thresholds and may miss rewritten articles or pairs just below the thresholds.
- Sixteen pairs judged as non-duplicates still have high text overlap across training and test or validation sets.
- Classes are unevenly distributed across news sources. For example, CEN contains only 24 sport and 34 technology articles.
- Website-specific writing styles and publication periods may act as shortcuts for classification.
- A simple model identified the source of politics articles with 78.6% accuracy, compared with 25% chance.
- The validation set is relatively small (329 articles).
- Exploratory analysis occurred before final test assignment.
- The random test split was accidentally evaluated once during XLM-RoBERTa tuning.

The source-holdout experiment provides an additional evaluation perspective, but further testing across more publishers and time periods is needed.

## Demo

An interactive Streamlit application allows users to paste a Khmer news article and receive a predicted category.

### Run Locally

```bash
streamlit run demo/app.py
```

### Demo Features

- Input Khmer news article text.
- Predict one of six news categories.
- Display the predicted category.
- Run classification using the trained model.

## Known Limitations

- The dataset contains only 3,311 articles from four Cambodian news publishers.
- Label quality is imperfect, and only a sample of articles received independent human review.
- Near-duplicate detection cannot identify every rewritten or highly similar article.
- Website-specific language patterns and publication periods may influence classification.
- Cross-source performance is lower than random-split performance.
- XLM-RoBERTa uses a maximum sequence length of 256 tokens, meaning longer articles are truncated.
- The study does not establish whether more extensive cleaning, larger datasets, or alternative Khmer-specific language models would improve performance.

Further work could include expanding the dataset, improving label quality, investigating longer-document handling, and evaluating additional Khmer language models and feature representations.

## Data Availability and Ethics

The repository contains full article text under `data/`. However, the articles remain the property of their respective publishers.

CEN's notice prohibits republishing its content without permission. Therefore:

- The dataset is intended for non-commercial academic coursework only.
- Do not redistribute the collected article text.
- This repository does not grant a license to the original news content.
- The Streamlit demo uses trained model artifacts and does not redistribute article content.

For additional information about data provenance, label mapping, collection methods, ethics, and potential biases, see [`docs/dataset.md`](docs/dataset.md).

## Team

| Member | Responsibility |
|---|---|
| Sonika TANG | TF-IDF + Logistic Regression baseline |
| Veysean KEM | TF-IDF + SVM, raw vs. cleaned text comparison |
| Gechty OENG | XLM-RoBERTa fine-tuning |

All members contributed to data preparation, exploratory analysis, error analysis, and project documentation.

## Acknowledgements

- The dataset was collected as part of the [Khmer News Search Engine](https://github.com/veysean/khmer-news-search-engine) project for Information Web Retrieval & Analytics. Crawling was carried out by Sonika, Veysean, Gechty, and Sivmey.
- Article content belongs to [Kampuchea Thmey](https://www.kampucheathmey.com), [DAP News](https://dap-news.com), [CEN](https://cen.com.kh), and [Koh Santepheap](https://kohsantepheapdaily.com.kh). The content is used for non-commercial academic research only.
- Khmer word segmentation uses [khmer-nltk](https://github.com/VietHoang1512/khmer-nltk).

## References

1. N. Korat, S. Heang, and V. Lay, "Khmer news classification in low-resource settings: A comparative analysis of embedding method," *Các công trình nghiên cứu, phát triển và ứng dụng CNTT và Truyền thông*, 2025.
2. R. Buoy, N. Taing, and S. Chenda, "Khmer text classification using word embedding and neural networks," arXiv:2112.06748, 2021.
3. R. Phann, C. Soomlek, and P. Seresangtakul, "Multi-class text classification on Khmer news using ensemble method in machine learning algorithms," *Acta Informatica Pragensia*, vol. 12, no. 2, pp. 243–259, 2023. https://doi.org/10.18267/j.aip.210
