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
`notebooks/02_eda.ipynb` covers sections A–F, and ends with a proposed decision sheet (D1–D12) that the team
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
