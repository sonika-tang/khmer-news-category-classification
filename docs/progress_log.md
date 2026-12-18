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
It now lists the characters as escape codes (`​` …) so they can't get lost again.

**To discuss in the EDA (#2, section D):** 2,055 of the 3,729 raw articles contain zero-width characters,
which Khmer writers often use as invisible spaces between words. We remove them and let khmer-nltk
segment the words again.
