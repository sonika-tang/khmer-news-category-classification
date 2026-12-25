# Progress log

The important things we did and decided, and why. Newest at the bottom.

## Data snapshot imported
Copied the IR project's crawl (source commit `8c5c8b9`) into `data/ir_snapshot/`, with checksums in
`MANIFEST.json`, so our results don't change if the IR repository changes.

## Raw dataset built (#1)
`data/dataset_raw.jsonl` has **3,504 articles**.
- The label mapping dropped 225 articles: CEN `world` and `national`, Kampuchea Thmey `belief`.
- No exact duplicates were found.
- Nothing else was removed. Near-duplicates, very short articles and non-Khmer articles are decided in the
  EDA (#2) and removed in #4.

| label | cen | dapnews | kampucheathmey | kohsantepheap | total |
|---|---:|---:|---:|---:|---:|
| economy | 150 | 150 | 150 | 150 | 600 |
| entertainment | 150 | 129 | 150 | 150 | 579 |
| life | 150 | 150 | 75 | 150 | 525 |
| politics | 150 | 150 | 150 | 150 | 600 |
| sport | 0 | 200 | 200 | 200 | 600 |
| technology | 150 | 150 | 150 | 150 | 600 |
| **total** | 750 | 929 | 875 | 950 | **3,504** |

## Bug fixed in `utils.py`
The zero-width character pattern was empty, so `utils.py` couldn't be imported and every notebook failed.
It now lists the characters as escape codes (`\u200b` …) so they can't get lost again.

**To discuss in the EDA (#2, section D):** 2,055 of the 3,729 raw articles contain zero-width characters,
which Khmer writers often use as invisible spaces between words. We remove them and let khmer-nltk
segment the words again.

## EDA prepared (#2), decisions pending the session
`notebooks/01_eda_raw.ipynb` covers sections A–F, and ends with a proposed decision sheet (D1–D12) that the team
confirms at the EDA session. Main findings:
- **26 English articles**, all from DAP News.
- **The website is easy to recognise:** within one class, a simple model guesses the site 80–87% of the time
  (blind guess: 25%). The clues are the CEN copyright note, bylines, zero-width spaces, a spelling habit
  (្ដ / ្ត), spacing before punctuation and article openings ("ភ្នំពេញ៖").
- **The label is sometimes written in the text:** Koh Santepheap starts 99 life articles with "សុខភាព៖"
  (Health:) and 36 technology articles with "បច្ចេកវិទ្យា៖" (Technology:).
- **Sections that don't match their class:** CEN "technology" is mostly heritage (115 of 150);
  Koh Santepheap "entertainment" has 68 horoscopes; CEN's sport news sits under entertainment and economy (24);
  CEN "life" is a lifestyle section, not only health.
- **Time is a shortcut:** each site section covers a different period, and big events fill some classes
  (World Cup 2026 = a quarter of sport; the 2023 election in DAP News politics).
- **39 near-duplicate pairs** above similarity 0.8, almost all from the same site.
- **XLM-R:** the median article needs 536 tokens (512 is the maximum).

If all proposed removals are applied, 233 articles (6.6%) go and 3,271 remain.

## 2026-12-21: cleaning, grouping and splits (#4)
Built the pipeline in `notebooks/02_prepare_clean.ipynb`, with `clean_text` and `load_data` in `utils.py`
(the demo and model notebooks import them). The tests in `tests/` run the notebook's function cells.
Details and counts are in `docs/dataset.md`.
- **3,311 articles** remain: 27 D1 and 166 D5 exclusions, 39 label changes. This replaces the proposed
  "233 removals, 3,271 remain" above.
- The D5 per-article recommendations are an AI-assisted review accepted by the project owner. The 16 FLAG
  labels were approved by the owner, not by the whole team.
- Duplicate candidates are taken from raw and normalized text. This gives seven pairs
  beyond the EDA's 39 (above 0.8 after normalization, or noted in D5). All 46 are **pending**; they are grouped until reviewed.
- Added `.gitattributes` (`data/** -text`): Git on Windows was converting the data to CRLF, which broke
  the snapshot checksums. The committed bytes did not change.
- Still open: duplicate verdicts, the 115-article label sample, `cen_929226` / `cen_575705` / `cen_822296`,
  and team approval of the splits before they are frozen.

## 2026-12-21: D2 amendment, new splitting method and integrity tests
An audit found the same SEA Games story on both sides of both splits: cosine similarity (0.775) was under
the 0.8 threshold. Approved and implemented:
- **Shorter-article overlap** above 0.75 as a fourth candidate source (details in `docs/dataset.md`).
  Candidates went from 46 to **75**, all pending; 45 provisional groups with 101 articles.
- **Fixed-number splits** (SHA-256 of seed and ID). The old method put every group in train. All split
  assignments changed once; no model had been trained.
- **Integrity tests** that rebuild the outputs and compare, check the 39 label changes against a fixed
  record, and rescan for similar articles across splits. The earlier 92 tests did not notice altered splits,
  labels, titles or tokens.
- The review file can now be saved from Excel (byte-order mark accepted) and has a `reviewer` column.
- No article was removed. Splits are not frozen.

## 2026-12-21: manual duplicate review applied
The owner reviewed all 61 candidate pairs that have both articles in the dataset: **23 duplicate, 38 not
duplicate**. Rebuilt with notebook 02: 23 approved groups of 2, no provisional groups. Split sizes are
unchanged; 60 articles changed `split` and 24 `split_heldout`. No labels or articles changed. Splits are not
frozen.

## 2026-12-21: one review decision revised
The owner re-reviewed `cen_925760` / `cen_926318` (overlap 0.99), first marked `not_duplicate`, and marked it
**duplicate**: now 24 duplicate,
37 not duplicate, 24 approved groups. Two articles changed `split` (`cen_926318` test to train, `cen_930811`
train to test to keep the quota); `split_heldout`, labels and articles are unchanged.

## 2026-12-21: two label conflicts resolved
After reading the full articles, the owner approved: both National Games opening articles are `sport`
(`cen_929226` politics to sport) and both Metfone STARS Season 3 articles are `entertainment` (`dap_626506`
economy to entertainment). Recorded in `data/review/label_decisions.csv`; reasons in `docs/dataset.md`.
3,311 articles, 41 label changes, 24 approved duplicate groups with no label conflict. `split` is now 2,318 /
329 / 664: `cen_928912` and `dap_277398` moved from test to train because class quotas changed. DAP split
assignments are unchanged. Still open: 14 pending pairs (excluded articles), `cen_575705`, `cen_822296`, the
115-article sample, team agreement on FLAG labels and on freezing the splits.

## 2026-12-21: repository cleanup
- Removed `data/review/backup/`. The current review file has every approved verdict; the backups held one
  earlier verdict (recorded above) and the unreviewed candidate list, which notebook 02 can regenerate.
- The approved verdicts are now checked against `tests/expected_duplicate_reviews.csv`. Removed four
  test functions that repeated stricter tests.
- No data, labels, verdicts or splits changed. Splits are not frozen.

## 2026-12-21: simplified review files
- The project owner chose a simplified format for the four files in `data/review/`: they record decisions
  only. Reasons, reviewer names and notes, AI suggestions, approval status and history are no longer stored
  there. Columns are listed in `docs/dataset.md`. This replaces earlier entries that mention those columns.
- Notebook 02 and the tests were updated to read and write this format. No decision, label, dataset file or
  split changed. `cen_554044` / `cen_614671` is still `not_duplicate`; changing it is pending.

## 2026-12-21: `clean_text` completed and validated (#3)
**Rules** (D3, D4), in `notebooks/utils.py`; each has a comment with its site and EDA finding:
- D4: Unicode NFC, zero-width characters, spaces (`normalize`), then `្ដ` to `្ត`, Khmer digits to 0-9, no space
  before `។ ៖ ៕`.
- D3: web links and handles, copyright notes, final bylines and credits, "click to read" and source lines,
  confirmed openings ("ភ្នំពេញ៖", "សុខភាព៖").
- New: the final "name CEN" signature (2 articles) and two exact Vietjet company-profile lines from the EDA B1
  table (13 DAP News articles). Only these 15 cleaned articles changed.

**Validation on all 3,504 raw articles** (notebook 02, section 4):

| Site | Removed by D4 | Removed by D3 |
|---|---:|---:|
| cen | 0.23% | 1.04% |
| dapnews | 0.72% | 1.00% |
| kampucheathmey | 3.53% | 0.27% |
| kohsantepheap | 12.59% (zero-width spaces) | 0.69% |

- **Empty articles:** 0. The largest D3 removal is 27% of one short advert (`dap_323722`), all of it links.
- **Give-aways from EDA section B:** 0 left as boilerplate. The same words inside sentences stay, because removing
  them would delete news: for example the site names កម្ពុជាថ្មី (39 articles) and កោះសន្តិភាព (63).
- **Shortcut test (B4),** 599 politics articles, same articles and 5 folds: 86.5% raw, 83.1% after
  `normalize()`, **78.6%** after `clean_text()` (-7.9 points; chance is 25%). Cleaning weakens the site clues but
  does not remove them: the sites also choose different stories and periods.
- **Samples:** 10 before/after examples (3 CEN, 3 DAP News, 2 per other site) and the largest removals were read.
  Names, dates, events and sentences are intact. A place dateline at the start is removed on purpose (D3).

## 2026-12-21: dataset preparation completed (#4)
- `cen_554044` / `cen_614671` is now **duplicate** (project owner): 25 duplicate, 36 not duplicate, 14 pending;
  25 approved groups with 50 articles.
- Split sizes are unchanged. `cen_614671` moved to train in both columns to join its group; `cen_564764` (train to
  test) and `cen_562844` (`split_heldout`, train to val) moved to keep the quotas.
- `dataset_clean.jsonl` has a new `group_id` column. Labels and the 3,311 articles are unchanged.
- Notebook 02 now stops if `duplicate_review.csv` is missing, instead of recreating it with every pair pending.
- The dataset is **not frozen**: that needs the project owner's approval.

## 2026-12-21: notebooks renamed to follow the workflow
The numbers now match the execution order. Earlier entries in this log use the new names and numbers.

| Old name | New name |
|---|---|
| `02_eda` | `01_eda_raw` |
| `01_prepare_data` | `02_prepare_clean` |
| (new) | `03_eda_clean` |
| `03_tfidf_logreg` | `04_tfidf_logreg` |
| `04_tfidf_svm` | `05_tfidf_svm` |
| `05_xlmr` | `06_xlmr` |
| `06_final_evaluation` | `07_final_evaluation` |

`03_eda_clean` repeats only the raw-EDA steps whose answer changes with cleaning. No data or decision changed.

## 2026-12-21: final label decisions, last duplicate pairs and dataset freeze
All decisions are the project owner's.
- **Label sample (115 articles, three reviewers):** 89 correct, 18 wrong, 4 ambiguous, 4 without a majority. Four labels
  corrected: `dap_505429` and `ks_1834530` to economy, `ks_2015362` to life, `cen_885070` to sport. Now 45 label changes.
- **Uncertain labels:** the other 22 articles are listed in the new `data/review/uncertain_labels.csv`. Six were already
  excluded by D5. The other 16 stay in the files with an empty `label` and the split `unscored`. The four existing
  review files keep their columns.
- **Duplicates:** the last 14 pairs are decided (5 duplicate, 9 not duplicate): 30 / 45 / 0 pending. The three new groups
  hold only articles excluded by D5, so no article and no split changed because of them.
- **Splits:** `split` 2,318 / 329 / 664 became **2,303 / 329 / 663** and 16 unscored. `split_heldout` 2,100 / 303 / 903 and
  5 unscored became **2,091 / 302 / 897** and 21 unscored. The method did not change. 15 other articles moved in `split`
  and 3 in `split_heldout`, because the quotas of their class and website changed.
- **Loader:** `load_data` never returns an unscored article and stops if one without a valid class is in a split.
- **Freeze:** dataset version **1.0**, `data/freeze_manifest.json`. Section 11 of notebook 02 checks the files against it.
  The website shortcut check (section 4.4) was not repeated: its input, the raw politics articles, did not change.
- No model has been trained. The tests are kept locally and are not part of the repository.
- Still open, not blocking: `cen_575705` and `cen_822296` keep their labels pending a separate review.

## 2026-12-22: cleaning rules R1–R4 and dataset version 1.1
The cleaning audit (`docs/cleaning_audit.md`) found leftovers that the version 1.0 check could not show: text left
around removed links, trailing press-contact blocks, three credit forms without a rule, and a left-to-right mark. The
project owner approved four narrow rules, each with a safeguard. They are in `clean_text` (`notebooks/utils.py`):
- **R1:** remove text-direction marks (U+200E and the other bidirectional controls). Other format characters are kept.
- **R2:** remove empty brackets, empty labels and a dangling call to action, only on a line that lost a link or handle.
- **R3:** remove a trailing press-contact block: a known heading in the last 12 lines and an e-mail address after it.
- **R4:** remove `ដកស្រង់៖` after `៕` at the end, a `និពន្ធដោយ៖` line and an `អត្ថបទពាក់ព័ន្ធ៖` line.

Result, rebuilt with notebook 02 and frozen as **version 1.1**:
- The text and tokens of 41 articles changed (DAP News 22, CEN 8, Kampuchea Thmey 8, Koh Santepheap 3), and the title
  of 2. In total, 2,289 characters and 374 tokens were removed.
- `dataset_clean.jsonl` was overwritten. `dataset_raw.jsonl`, `splits.csv` and the five review files are byte-identical.
  The counts 3,311 / 3,295 / 16 unscored / 193 excluded are unchanged, as are the 75 duplicate pairs (30 / 45 / 0) and
  the 25 groups.
- Of the 50 articles with a finding in version 1.0, 37 are fixed. 13 (0.4%) keep one: 6 on purpose, 5 for manual review
  and 2 limitations (`kt_1099749`, `kt_912127`, where the link was the news).
- A build in a separate copy gave byte-identical files. Cleaning is idempotent. The local tests have new removal and
  preservation tests for every rule (not part of the repository).
- Notebook 03 explanations are now static Markdown, and the notebook no longer saves charts to `results/`.
- No model has been trained.

## 2026-12-23: majority and TF-IDF + Logistic Regression baseline (#5)
Following D9, the notebook compared separate segmented-word and character n-gram TF-IDF representations with no
initial stopword removal. Both used 5-fold grouped, stratified cross-validation on the clean training split and
balanced Logistic Regression:
- Segmented words: unigram/bigram, `min_df=1/2`, `C=0.1/1/10`; winner unigram, `min_df=1`, `C=10`,
  grouped CV macro-F1 0.9028 and validation macro-F1 0.9249.
- Character n-grams: `(2,4)`/`(2,5)`, `min_df=1/2`, `C=0.1/1/10`; winner `(2,5)`, `min_df=2`, `C=10`,
  grouped CV macro-F1 0.8985 and validation macro-F1 0.9192.

Both beat the majority baseline (validation macro-F1 0.0529). The segmented-word pipeline was saved to
`models/tfidf_logreg_clean.joblib` and is now used by the demo. Lowest validation class F1 was economy
(0.8673 for the winning word model).

## 2026-12-23: TF-IDF + Linear SVM and raw-vs-clean experiments

Trained word- and character-level TF-IDF models with Linear SVM using five-fold
`StratifiedGroupKFold` and Macro-F1. The word model was selected by CV Macro-F1
(**0.9078**); its validation Macro-F1 was **0.9340**. Saved as
`models/tfidf_svm_clean.joblib`.

Compared raw and clean text with the same character-level setup:
- **Raw:** CV Macro-F1 0.9158; validation Macro-F1 0.9277.
- **Clean:** CV Macro-F1 0.9075; validation Macro-F1 0.9341.

Also compared the raw character model with the clean, segmented word model.
The clean word model scored 0.9340 on validation, compared with 0.9277 for raw
character TF-IDF, while raw text scored higher in cross-validation. The results
do not show a consistent classification improvement from cleaning.

Feature analysis found fewer potential website-specific features among the
top features for clean text (6% vs. 15% for raw text), and no EDA B-tagged
features in the clean model's top features. The raw model was saved as
`models/tfidf_svm_raw.joblib` (37.30 MB).

Both comparisons used the same 2,303 training and 329 validation articles,
with matching IDs, labels, groups and split assignments. The test set was not used.
## 2026-12-23: XLM-R tuning (dataset version 1.1)
- Ran 5 settings on a Colab Tesla T4 (15.6 GB). Best: lr 2e-5, batch 8, max length 256,
  5 epochs (epoch 4 kept). Validation macro-F1 0.9318.
- Peak GPU memory 4.5 GB, about 0.8 min per epoch, 15.8 min for the whole run.
- The test split was evaluated once by mistake in the tuning notebook. It was not used to
  choose settings, and the accidental test-split cell was removed. The settings were chosen
  from validation results. The later final evaluation in issue #6 is the report's test-set score.

## 2026-12-24: test-set final evaluation (#6)
Evaluated the majority baseline and all four final models once on the 663-article test split after model selection
was complete. A test-split evaluation had occurred once earlier by accident in the XLM-R tuning notebook; it did
not influence settings and the accidental cell was removed. The results below are the final test-set evaluation.
The main test result is from `results/test_results.csv`; confusion matrices are in `results/confusion_*.png`.
- **Best:** raw-text character TF-IDF + Linear SVM: accuracy **0.9186**, macro-F1 **0.9159**.
- The clean-word TF-IDF + Linear SVM: accuracy **0.9140**, macro-F1 **0.9115**.
- Raw SVM beats the clean SVM by **0.0046 accuracy** and **0.0044 macro-F1**.
- Clean TF-IDF + Logistic Regression: accuracy **0.9035**, macro-F1 **0.9007**.
- XLM-R: accuracy **0.8778**, macro-F1 **0.8721**.
- Majority baseline: accuracy **0.1885**, macro-F1 **0.0529**.
- Winning-model cost: 85.53 s training, 1.5367 s whole-test inference (0.002318 s/article), 35.57 MB.
- XLM-R used the selected 256-token setting; articles longer than 256 tokens are truncated. This limitation was
  not changed or retrained during the final test evaluation.
- Lowest winning-model class F1: entertainment **0.8586**, economy **0.8707**, technology **0.9032**;
  sport is strongest at **0.9921**.

## 2026-12-25: DAP News held-out source experiment (#9)
Rebuilt the winning raw character TF-IDF + Linear SVM with exactly the selected settings
(`char`, `(2, 5)`, `min_df=2`, `C=10`, balanced classes) and trained only on the 2,091 articles in
`split_heldout=train`. Evaluated on all 897 reliable DAP News articles in `split_heldout=test`.
- Held-out accuracy: **0.8105**; macro-F1: **0.7975**.
- Random-split accuracy and macro-F1 were **0.9186** and **0.9159**, so held-out performance dropped
  **0.1081** accuracy and **0.1184** macro-F1.
- Largest class-F1 drops: economy **0.8707 → 0.5827** (-0.2880), technology **0.9032 → 0.7121**
  (-0.1911), entertainment **0.8586 → 0.7489** (-0.1097).
- Sport remained strong at **0.9490** F1, compared with **0.9921** in the random split.
- The confusion matrix is `results/confusion_heldout.png`.

## 2026-12-25: error analysis
Added section 5 to `07_final_evaluation.ipynb`.
- **Confused pairs:** all four models share the same top three (economy ↔ technology, politics ↔ economy,
  economy ↔ entertainment). All three are among the top five in EDA C3.
- **Manual review:** 15 errors from the raw character SVM: 9 wrong label, 6 ambiguous.
- **Label effect:** in 7 cases the prediction matches the corrected label. Fixing them would raise accuracy
  from **0.9186** to about **0.9291**. The 15 articles were not randomly sampled, so this share should not be
  applied to all 54 errors.
- **By website:** CEN was hardest for three of the four models (0.8626 for the best model); DAP News was
  hardest for XLM-R. EDA found recognizable site writing/formatting and different date/event distributions,
  which could contribute to the site-level differences, along with label quality and class difficulty. The
  random-split per-site table cannot isolate these causes; this interpretation is a hypothesis, not a causal result.
- **Error overlap:** raw character SVM and XLM-R were both wrong on **38** articles, only the SVM on 16 and only
  XLM-R on 43. Most SVM errors were shared.
- Label quality and overlapping categories, especially economy, explain part of the errors.