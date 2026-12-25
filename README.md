# Khmer News Article Classification

Supervised multi-class text classification of Khmer news articles into six categories:
**politics, economy, entertainment, sport, technology** and **life**.

Khmer is a low-resource language written without spaces between words, so standard text pipelines do
not apply directly. This project builds a labeled Khmer news dataset and compares classical and
transformer-based classifiers on predictive performance and computational cost. It also studies the
effect of text cleaning and how well the models generalize to an unseen news source.

> **Course:** Fundamental of Machine Learning · **Group 4**
> **Lecturers:** Mr. Soklay HENG, Ms. Sokchovy MONIRATH

---

## Table of Contents

- [Current status](#current-status)
1. [Objectives](#objectives)
2. [Dataset](#dataset)
3. [Methodology](#methodology)
4. [Repository Structure](#repository-structure)
5. [Getting Started](#getting-started)
6. [Reproducibility](#reproducibility)
7. [Results](#results)
8. [Demo](#demo)
9. [Team](#team)
10. [Acknowledgements](#acknowledgements)
11. [References](#references)
- [Data availability](#data-availability) · [Known limitations](#known-limitations)

---

## Current status

| Stage | State |
|---|---|
| Data collection and label mapping | Done |
| Cleaning, duplicate review, label review, splits | Done. **Dataset version 1.1 is frozen** (2026-12-22, by decision of the project owner; it replaced version 1.0 after the cleaning audit) |
| Exploratory analysis (`01_eda_raw`, `03_eda_clean`) | Done |
| Model training and validation (`04` to `06`) | Done: majority baseline and TF-IDF + Logistic Regression (`04`), TF-IDF + Linear SVM and raw vs. cleaned text (`05`), XLM-RoBERTa tuning (`06`). See [Results](#results) |
| Final evaluation (`07`) | Complete. Test results, confusion matrices and error analysis are documented; the random test split was seen once by mistake during XLM-R tuning |
| DAP News source-holdout evaluation (`split_heldout`) | Complete. Raw character TF-IDF + Linear SVM scored 0.8105 accuracy and 0.7975 macro-F1 on held-out DAP News |
| Demo | Defaults to the best test-set model, raw character TF-IDF + Linear SVM (`models/tfidf_svm_raw.joblib`) |

## Objectives

- Build a labeled Khmer news dataset covering six categories.
- Implement and compare three models:
  - TF-IDF + Logistic Regression (baseline)
  - TF-IDF + Support Vector Machine
  - Fine-tuned XLM-RoBERTa
- Measure the effect of text cleaning by training and evaluating on raw and cleaned text.
- Compare models on accuracy and on cost: training time, inference time and model size.
- Analyze errors and evaluate generalization to a news source held out from training.

## Dataset

The articles were crawled from four Cambodian news websites in our Information Web Retrieval &
Analytics course project. This repository uses a frozen, checksummed snapshot of that crawl
(`data/ir_snapshot/`).

| Source | Labeled (raw) | After cleaning |
|---|---:|---:|
| Kampuchea Thmey | 875 | 875 |
| DAP News | 929 | 903 |
| CEN | 750 | 651 |
| Koh Santepheap | 950 | 882 |
| **Total** | **3,504** | **3,311** |

| Class | politics | economy | entertainment | sport | technology | life |
|---|---:|---:|---:|---:|---:|---:|
| Articles | 600 | 600 | 579 | 600 | 600 | 525 |

Labels come from each website's own section, mapped to a shared six-class scheme in
[`config.json`](config.json). The class counts above are before the exclusions. For provenance,
the label mapping, crawl credit, ethics and known biases, see [docs/dataset.md](docs/dataset.md).

After the approved exclusions, **3,311 articles** remain. 16 of them have an uncertain label and are `unscored`:
kept in the files, but never used for training, validation or testing. The other **3,295** have a class:

| Class | politics | economy | entertainment | sport | technology | life |
|---|---:|---:|---:|---:|---:|---:|
| Articles | 608 | 577 | 493 | 623 | 470 | 524 |

27 articles were excluded as unusable (26 English-only, 1 audio introduction) and 166 as out of scope
(heritage-culture and horoscopes); 45 labels differ from the site label.

### Data preparation workflow

`notebooks/02_prepare_clean.ipynb` runs these steps and validates the result:

1. Verify the snapshot checksums and map site sections to the six classes.
2. Apply the approved exclusions (D1, D5) and label decisions.
3. Clean and segment the text.
4. Find near-duplicate candidates, apply the saved review verdicts and group the articles.
5. Assign splits, write the outputs, validate them and compare them with the freeze manifest.

Decisions are recorded in `data/review/`; the raw data is never edited.

### Review files

The project owner chose a simplified format: the files in `data/review/` record **decisions only**. They do
not hold reasons, reviewer notes or approval history.

| File | Purpose | Columns | Decision values |
|---|---|---|---|
| `d1_exclusions.csv` | 27 unusable articles | `doc_id, original_label, decision` | `decision`: `EXCLUDE` |
| `d5_review.csv` | 207 scope and label decisions | `doc_id, original_label, final_action, final_label` | `final_action`: `keep` or `exclude`; `final_label`: a class, empty if excluded |
| `duplicate_review.csv` | 75 candidate duplicate pairs | `doc_id_a, doc_id_b, verdict` | `verdict`: `duplicate` or `not_duplicate` (empty would mean pending; none is) |
| `label_decisions.csv` | 8 later label decisions | `doc_id, original_label, final_label` | `final_label`: a class |
| `uncertain_labels.csv` | 22 articles without a reliable label | `doc_id, original_label` | none: being listed is the decision |

"A class" is one of the six in `config.json`; `original_label` is the label in the raw dataset.

### Duplicate review

75 candidate pairs: **30 duplicate, 45 not duplicate, none pending**. The verdicts are the project owner's. 25
pairs have both articles in the dataset: neither is deleted, and they always share a split. The other 5 pairs only
involve excluded articles.

### Label review

- D5 reviewed 207 out-of-scope candidates: 166 excluded and 41 kept (39 of them relabelled). The
  recommendations were AI-assisted and accepted by the project owner; this is **not** a team consensus.
- Two duplicate pairs had conflicting labels. `cen_929226` changed from politics to sport and `dap_626506`
  from economy to entertainment (`data/review/label_decisions.csv`).
- Three reviewers read a sample of 115 articles. By majority 89 labels are correct, 18 wrong, 4 ambiguous and 4 have
  no majority. Four wrong labels were corrected (`dap_505429` and `ks_1834530` to economy, `ks_2015362` to life,
  `cen_885070` to sport). The other 22 articles are uncertain: 6 were already excluded and 16 are `unscored`.

## Methodology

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

- **Preprocessing:** Unicode NFC, zero-width character removal, spelling, digit and spacing
  normalization, boilerplate removal, and word segmentation with `khmer-nltk`.
- **Near-duplicates:** character 5-gram TF-IDF similarity above 0.8, or shorter-article overlap above
  0.75 (a heuristic); candidates are reviewed by hand and grouped articles never cross splits.
- **Splits:** seed 42, target 70/10/20, balanced over class and website, groups kept whole. Each article's
  position comes from a hash of the seed and its ID, so the splits are reproducible.
- **DAP source-holdout experiment:** a second split (`split_heldout`) tests on every DAP News article and
  trains on the other three sources. Articles grouped with a DAP article are left out (`unscored`).
- **Uncertain labels:** the 16 articles have an empty `label` and are `unscored` in both columns.

| Column | train | val | test | unscored |
|---|---:|---:|---:|---:|
| `split` | 2,303 | 329 | 663 | 16 |
| `split_heldout` | 2,091 | 302 | 897 | 21 |

Modeling and evaluation:
- **Features:** separate TF-IDF representations on segmented words and on character n-grams for the
  classical models, with no stopword removal. XLM-RoBERTa uses its own subword tokenizer.
- **Model selection:** for the classical models, grid search with 5-fold grouped, stratified cross-validation
  (`StratifiedGroupKFold`) on the training set only, with class-balanced weights, selected by CV macro-F1.
  XLM-RoBERTa settings (learning rate, batch size, max length) were chosen by validation macro-F1, with
  class-balanced loss weights.
- **Experiments:**
  - Raw vs. cleaned text: the matched character-SVM experiment found no consistent improvement from cleaning
    (raw has higher CV macro-F1; cleaned text has higher validation macro-F1).
  - Cross-source generalization: train on three sources and test on held-out DAP News; results are reported below.
- **Evaluation:** accuracy, macro precision/recall/F1, per-class F1 and confusion matrices, plus
  training time, inference time and model size.
- **Test split caveat:** the random test split (`split == "test"`) was evaluated once by mistake in
  `06_xlmr.ipynb` during XLM-RoBERTa tuning. It was not used to choose settings, but it has been seen, so it
  must not be described as an untouched final holdout. The DAP News source-holdout test is not affected.

## Repository Structure

```
├── config.json                 Label mapping, random seed, split ratios, held-out source, paths
├── requirements.txt            Pinned Python dependencies
├── data/
│   ├── ir_snapshot/            Frozen raw crawl + MANIFEST.json (source commit, checksums)
│   ├── dataset_raw.jsonl       Labeled, deduplicated text as scraped        ┐
│   ├── dataset_clean.jsonl     Cleaned and segmented text                   ├ generated by notebook 02
│   ├── splits.csv              Labels, groups and split assignments          ┘
│   ├── freeze_manifest.json    Checksums, counts and settings of the frozen dataset
│   └── review/                 Exclusion, label and duplicate decision records
├── notebooks/
│   ├── 01_eda_raw.ipynb        Exploratory analysis of the raw data, decisions D1–D12
│   ├── 02_prepare_clean.ipynb  Label mapping, cleaning, duplicate groups, splits, validation
│   ├── 03_eda_clean.ipynb      Analysis of the cleaned data, charts for the presentation
│   ├── 04_tfidf_logreg.ipynb   TF-IDF + Logistic Regression, majority-class baseline
│   ├── 05_tfidf_svm.ipynb      TF-IDF + SVM, raw vs. cleaned text
│   ├── 06_xlmr.ipynb           XLM-RoBERTa fine-tuning (GPU)
│   ├── 07_final_evaluation.ipynb  Test-set evaluation, comparison, error analysis
│   └── utils.py                Text cleaning, data loading, metrics, experiment logging
├── docs/
│   ├── dataset.md              Data card: sources, labels, counts, ethics, biases
│   ├── cleaning_audit.md       Cleaning audit and remaining text findings
│   └── progress_log.md         Dated record of work and decisions
├── results/
│   ├── validation_log.csv      Validation runs: settings, metrics and cost
│   ├── test_results.csv        Final random-split test metrics and cost
│   ├── confusion_*.png         Random-split confusion matrices
│   ├── confusion_heldout.png   DAP News source-holdout confusion matrix
│   └── error_review.csv        Reviewed sample of best-model test errors
├── models/                     Trained models (not tracked by git)
└── demo/
    └── app.py                  Streamlit demo application
```

## Getting Started

### Prerequisites

- Python 3.14 (the version the pinned dependencies are tested with)
- A GPU for XLM-RoBERTa fine-tuning (Google Colab is sufficient)

### Installation

```bash
git clone https://github.com/sonika-tang/khmer-news-category-classification.git
cd khmer-news-category-classification
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Usage

Launch Jupyter and run the notebooks in numerical order:

```bash
jupyter lab
```

| Step | Notebook | Output |
|---|---|---|
| 1 | `01_eda_raw` | Findings recorded in `docs/progress_log.md`; decisions D1–D12 |
| 2 | `02_prepare_clean` | `data/dataset_clean.jsonl`, `data/splits.csv`, `data/review/duplicate_review.csv` |
| 3 | `03_eda_clean` | Tables and findings about the cleaned data; five charts in `results/` |
| 4 | `04`–`06` model notebooks | Models in `models/`, metrics in `results/validation_log.csv` |
| 5 | `07_final_evaluation` | Test metrics, confusion matrices and comparison in `results/` |

Notebooks import `utils.py` from the same folder, so start Jupyter from the repository root or from
`notebooks/`. To run `06_xlmr.ipynb` on Google Colab, use the setup cell at the top of the notebook.

To check the dataset, run notebook 02: it rebuilds every file, validates it and stops if anything differs from the
freeze manifest (a few minutes). The project owner also has a local pytest suite, which is not part of this repository.

Notebook 02 can also be run without the Jupyter interface. It rewrites the generated files:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/02_prepare_clean.ipynb
```

## Reproducibility

- **Fixed snapshot:** `data/ir_snapshot/` is never modified. Its source commit and SHA-256 checksums are
  recorded in `MANIFEST.json` and verified by notebook 02.
- **Frozen dataset:** `data/freeze_manifest.json` holds the SHA-256 checksums of the dataset, splits and review
  files, so every model trains and evaluates on the same articles. Section 11 of notebook 02 checks them.
- **Fixed seed:** a single random seed (`42`) is set in `config.json`.
- **Pinned dependencies:** exact package versions are listed in `requirements.txt`.
- **Shared preprocessing:** text cleaning is defined once in `notebooks/utils.py` and used by every
  model and by the demo.
- **Test-set discipline:** the final evaluation on the test split belongs in `07_final_evaluation.ipynb`
  (notebook 02 reads it only to check IDs and labels, notebook 03 only to describe the dataset, never for
  vocabulary). Exception: `06_xlmr.ipynb` evaluated the random test split once by mistake during tuning, so
  that split is no longer an untouched holdout.
- **Experiment log:** every validation run is appended to `results/validation_log.csv`.

## Results

Validation results (clean text, dataset version 1.1, 329 validation articles; details in
`results/validation_log.csv`):

| Model | Selected setting | CV macro-F1 | Val. accuracy | Val. macro-F1 |
|---|---|---:|---:|---:|
| Majority-class baseline | Most frequent training label | Not run | 0.1884 | 0.0529 |
| TF-IDF + Logistic Regression | words, unigram, `min_df=1`, `C=10` | 0.9028 | 0.9271 | 0.9249 |
| TF-IDF + Linear SVM | words, unigram/bigram, `min_df=1`, `C=10` | 0.9078 | 0.9362 | 0.9340 |
| XLM-RoBERTa | lr 2e-5, batch 8, max length 256 | Not run | 0.9331 | 0.9318 |

Final random-split test results (663 articles; this split was previously seen once by mistake during XLM-R tuning):

| Model | Accuracy | Macro-F1 | Training time (s) | Inference (ms/article) | Model size (MB) |
|---|---:|---:|---:|---:|---:|
| Majority-class baseline | 0.1885 | 0.0529 | 0.00 | 0.000 | 0.00 |
| TF-IDF + Logistic Regression (clean words) | 0.9035 | 0.9007 | 0.69 | 0.091 | 2.19 |
| TF-IDF + Linear SVM (clean words) | 0.9140 | 0.9115 | 13.70 | 0.205 | 29.08 |
| TF-IDF + Linear SVM (raw characters) | **0.9186** | **0.9159** | 85.53 | 2.318 | 35.57 |
| XLM-RoBERTa | 0.8778 | 0.8721 | 948.30 | 43.284 | 1077.01 |

Per-class test F1 and all measured fields are in [`results/test_results.csv`](results/test_results.csv);
confusion matrices are in `results/confusion_*.png`. XLM-R uses a 256-token maximum, so longer articles
are truncated.

### Findings and limitations

**Raw vs. clean (#8).** In the matched character-SVM comparison, raw text scored 0.9158 CV macro-F1 and
0.9277 validation macro-F1; clean text scored 0.9075 CV and 0.9341 validation macro-F1. The direction differs
between CV and validation, so cleaning did not show a consistent classification benefit. The final test comparison
between the raw-character SVM and clean-word SVM also changes representation, so it does not isolate cleaning.

**Held-out source (#9).** The raw-character SVM scored 0.8105 accuracy and 0.7975 macro-F1 on 897 DAP News
articles, compared with 0.9186 accuracy and 0.9159 macro-F1 on the random test split. Economy and technology
had the largest class-F1 drops; this is evidence of weaker cross-source generalization, not proof of a single cause.

**Decision D12 risks.** Website and date/event shortcuts remain: even after cleaning, a simple model identified
the source of politics articles 78.6% of the time (25% chance), and some sites cover different time periods and
events. Label reading found 18 wrong labels, 4 ambiguous labels and 4 cases without reviewer majority among 115
reviewed (15.7% wrong labels); this sample does not establish the error rate for all articles. Results also reflect
a small validation split (329 articles), EDA exposure before test assignment, and one accidental test evaluation
during XLM-R tuning (not used to select settings).

## Demo

An interactive web application where a user pastes a Khmer news article and receives the predicted
category.

```bash
streamlit run demo/app.py
```

The demo defaults to the best test-set model, raw character TF-IDF + Linear SVM
(`models/tfidf_svm_raw.joblib`), and requires the trained models in `models/`. Run or obtain the model
artifacts before starting it.

## Data availability

The repository contains full article text in `data/`. The articles remain the publishers' property, and
CEN's notice forbids republishing without permission. The data is for non-commercial coursework only: do
not redistribute it, and do not treat this repository as granting a license to the text.

## Known limitations

- Only a sample of 115 labels was read by three reviewers, and 18 of those labels were wrong. Some of the unread site
  labels are therefore probably wrong too.
- Rewrites, paraphrases and pairs just under the duplicate thresholds are not detected.
- 16 pairs judged not duplicates still have high text overlap across test and train or validation.
- Classes are unevenly spread over sources (CEN has only 24 sport and 34 technology articles).
- Site style and publication period can act as shortcuts, so random splits may overstate performance. After
  cleaning, a simple model still guesses the website of a politics article 79% of the time (chance: 25%).

Details are in [docs/dataset.md](docs/dataset.md#limitations-and-pending-reviews).

## Team

| Member | Responsibility |
|---|---|
| Sonika TANG | TF-IDF + Logistic Regression baseline |
| Veysean KEM | TF-IDF + SVM, raw vs. cleaned text comparison |
| Gechty OENG | XLM-RoBERTa fine-tuning |

All members share data preparation, exploratory analysis, error analysis and documentation.

## Acknowledgements

- The dataset was collected in the Information Web Retrieval & Analytics project
  ([khmer-news-search-engine](https://github.com/veysean/khmer-news-search-engine)). Crawling was
  carried out by Sonika, Veysean, Gechty and Sivmey.
- Article content belongs to [Kampuchea Thmey](https://www.kampucheathmey.com),
  [DAP News](https://dap-news.com), [CEN](https://cen.com.kh) and
  [Koh Santepheap](https://kohsantepheapdaily.com.kh). It is used here for non-commercial academic
  research only and is not redistributed in the demo.
- Khmer word segmentation uses [khmer-nltk](https://github.com/VietHoang1512/khmer-nltk).

## References

1. N. Korat, S. Heang, and V. Lay, "Khmer news classification in low-resource settings: A comparative
   analysis of embedding method," *Các công trình nghiên cứu, phát triển và ứng dụng CNTT và Truyền
   thông*, 2025.
2. R. Buoy, N. Taing, and S. Chenda, "Khmer text classification using word embedding and neural
   networks," arXiv:2112.06748, 2021.
3. R. Phann, C. Soomlek, and P. Seresangtakul, "Multi-class text classification on Khmer news using
   ensemble method in machine learning algorithms," *Acta Informatica Pragensia*, vol. 12, no. 2,
   pp. 243–259, 2023. doi:10.18267/j.aip.210
