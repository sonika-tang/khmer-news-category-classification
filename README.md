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
| Cleaning, duplicate review, label review, splits | Done, awaiting team approval. **The dataset is not frozen** |
| Exploratory analysis (`01_eda_raw`, `03_eda_clean`) | Done |
| Model training (`04` to `06`) | **Not started**: the notebooks are outlines |
| Final evaluation (`07`) and demo | Not started; the demo needs a trained model |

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

After the approved exclusions, **3,311 articles** remain:

| Class | politics | economy | entertainment | sport | technology | life |
|---|---:|---:|---:|---:|---:|---:|
| Articles | 610 | 579 | 497 | 623 | 478 | 524 |

27 articles were excluded as unusable (26 English-only, 1 audio introduction) and 166 as out of scope
(heritage-culture and horoscopes); 41 labels differ from the site label.

### Data preparation workflow

`notebooks/02_prepare_clean.ipynb` runs these steps and validates the result:

1. Verify the snapshot checksums and map site sections to the six classes.
2. Apply the approved exclusions (D1, D5) and label decisions.
3. Clean and segment the text.
4. Find near-duplicate candidates, apply the saved review verdicts and group the articles.
5. Assign splits, write the outputs and validate them.

Decisions are recorded in `data/review/`; the raw data is never edited.

### Review files

The project owner chose a simplified format: the files in `data/review/` record **decisions only**. They do
not hold reasons, reviewer notes or approval history.

| File | Purpose | Columns | Decision values |
|---|---|---|---|
| `d1_exclusions.csv` | 27 unusable articles | `doc_id, original_label, decision` | `decision`: `EXCLUDE` |
| `d5_review.csv` | 207 scope and label decisions | `doc_id, original_label, final_action, final_label` | `final_action`: `keep` or `exclude`; `final_label`: a class, empty if excluded |
| `duplicate_review.csv` | 75 candidate duplicate pairs | `doc_id_a, doc_id_b, verdict` | `verdict`: `duplicate`, `not_duplicate`, or empty (pending) |
| `label_decisions.csv` | 4 later label decisions | `doc_id, original_label, final_label` | `final_label`: a class |

"A class" is one of the six in `config.json`; `original_label` is the label in the raw dataset.

### Duplicate review

75 candidate pairs: **25 duplicate, 36 not duplicate, 14 pending** (each pending pair involves an excluded
article). The verdicts are the project owner's. No article is deleted: both articles of a duplicate pair are
kept and always share a split.

### Label review

- D5 reviewed 207 out-of-scope candidates: 166 excluded and 41 kept (39 of them relabelled). The
  recommendations were AI-assisted and accepted by the project owner; this is **not** a team consensus.
- Two duplicate pairs had conflicting labels. `cen_929226` changed from politics to sport and `dap_626506`
  from economy to entertainment (`data/review/label_decisions.csv`).

## Methodology

```
IR snapshot ─► label mapping ─► review decisions ─► cleaning & normalization ─► Khmer word segmentation
                                                                                      │
           grouped, stratified 70 / 10 / 20 split (fixed seed)  ◄─────────────────────┘
                                         │
        ┌───────────────────┬────────────┴──────────┬───────────────────────────┐
 Majority baseline   TF-IDF + LogReg        TF-IDF + SVM                 XLM-RoBERTa
                                         │
               validation (model selection)  ─►  test set (evaluated once)
```

- **Preprocessing:** Unicode NFC, zero-width character removal, spelling, digit and spacing
  normalization, boilerplate removal, and word segmentation with `khmer-nltk`.
- **Near-duplicates:** character 5-gram TF-IDF similarity above 0.8, or shorter-article overlap above
  0.75 (a heuristic); candidates are reviewed by hand and grouped articles never cross splits.
- **Splits:** seed 42, target 70/10/20, balanced over class and website, groups kept whole. Each article's
  position comes from a hash of the seed and its ID, so the splits are reproducible.
- **DAP source-holdout experiment:** a second split (`split_heldout`) tests on every DAP News article and
  trains on the other three sources. Articles grouped with a DAP article are left out (`unscored`).

| Column | train | val | test | unscored |
|---|---:|---:|---:|---:|
| `split` | 2,318 | 329 | 664 | |
| `split_heldout` | 2,100 | 303 | 903 | 5 |

Planned modeling (not yet run):
- **Features:** TF-IDF on word and character n-grams for the classical models. XLM-RoBERTa uses its
  own subword tokenizer.
- **Model selection:** grid search with 5-fold grouped, stratified cross-validation on the training set only,
  with class-balanced weights.
- **Experiments:**
  - Raw vs. cleaned text with the best classical model.
  - Cross-source generalization: train on three sources, test on the held-out DAP News.
- **Evaluation:** accuracy, macro precision/recall/F1, per-class F1 and confusion matrices, plus
  training time, inference time and model size. The test set is used once, after all model
  selection is complete.

## Repository Structure

```
├── config.json                 Label mapping, random seed, split ratios, held-out source, paths
├── requirements.txt            Pinned Python dependencies
├── data/
│   ├── ir_snapshot/            Frozen raw crawl + MANIFEST.json (source commit, checksums)
│   ├── dataset_raw.jsonl       Labeled, deduplicated text as scraped        ┐
│   ├── dataset_clean.jsonl     Cleaned and segmented text                   ├ generated by notebook 02
│   ├── splits.csv              Labels, groups and split assignments          ┘
│   └── review/                 Exclusion, label and duplicate decision records
├── notebooks/
│   ├── 01_eda_raw.ipynb        Exploratory analysis of the raw data, decisions D1–D12
│   ├── 02_prepare_clean.ipynb  Label mapping, cleaning, duplicate groups, splits, validation
│   ├── 03_eda_clean.ipynb      Short analysis of the cleaned data and splits
│   ├── 04_tfidf_logreg.ipynb   TF-IDF + Logistic Regression, majority-class baseline
│   ├── 05_tfidf_svm.ipynb      TF-IDF + SVM, raw vs. cleaned text
│   ├── 06_xlmr.ipynb           XLM-RoBERTa fine-tuning (GPU)
│   ├── 07_final_evaluation.ipynb  Test-set evaluation, comparison, error analysis
│   └── utils.py                Text cleaning, data loading, metrics, experiment logging
├── docs/
│   ├── dataset.md              Data card: sources, labels, counts, ethics, biases
│   └── progress_log.md         Dated record of work and decisions
├── tests/                      pytest checks of the pipeline, with records of approved decisions
├── results/
│   └── validation_log.csv      Every validation run: model, settings, metrics, cost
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
git clone <repository-url>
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
| 3 | `03_eda_clean` | Tables only: reads the cleaned data and splits |
| 4 | `04`–`06` model notebooks | Models in `models/`, metrics in `results/validation_log.csv` |
| 5 | `07_final_evaluation` | Test metrics, confusion matrices and comparison in `results/` |

Notebooks import `utils.py` from the same folder, so start Jupyter from the repository root or from
`notebooks/`. To run `06_xlmr.ipynb` on Google Colab, use the setup cell at the top of the notebook.

To check the datasets and the preparation code:

```bash
python -m pytest tests      # a few minutes: it rebuilds the datasets
```

Notebook 02 can also be run without the Jupyter interface. It rewrites the generated files:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/02_prepare_clean.ipynb
```

## Reproducibility

- **Fixed snapshot:** `data/ir_snapshot/` is never modified. Its source commit and SHA-256 checksums are
  recorded in `MANIFEST.json` and verified by notebook 02.
- **Splits:** not frozen yet. After team approval they will be frozen with checksums, so every model trains
  and evaluates on the same articles.
- **Fixed seed:** a single random seed (`42`) is set in `config.json`.
- **Pinned dependencies:** exact package versions are listed in `requirements.txt`.
- **Shared preprocessing:** text cleaning is defined once in `notebooks/utils.py` and used by every
  model and by the demo.
- **Test-set discipline:** only `07_final_evaluation.ipynb` evaluates on the test split (notebook 02 reads
  it only to check IDs and labels, notebook 03 only to count articles and their length).
- **Experiment log:** every validation run is appended to `results/validation_log.csv`.

## Results

*In progress.* Final test-set results will be reported here after the evaluation phase.

| Model | Accuracy | Macro-F1 | Training time | Inference time | Model size |
|---|---:|---:|---:|---:|---:|
| Majority-class baseline | – | – | – | – | – |
| TF-IDF + Logistic Regression | – | – | – | – | – |
| TF-IDF + SVM | – | – | – | – | – |
| XLM-RoBERTa | – | – | – | – | – |

## Demo

An interactive web application where a user pastes a Khmer news article and receives the predicted
category.

```bash
streamlit run demo/app.py
```

The demo requires a trained model in `models/`. Run the model notebooks first.

## Data availability

The repository contains full article text in `data/`. The articles remain the publishers' property, and
CEN's notice forbids republishing without permission. The data is for non-commercial coursework only: do
not redistribute it, and do not treat this repository as granting a license to the text.

## Known limitations

- The 115-article label sample is not adjudicated, so some site labels are probably wrong.
- Rewrites, paraphrases and pairs just under the duplicate thresholds are not detected.
- 17 pairs judged not duplicates still have high text overlap across test and train or validation.
- Classes are unevenly spread over sources (CEN has only 23 sport and 35 technology articles).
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
