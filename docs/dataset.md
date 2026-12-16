# Dataset

## Provenance

The articles were crawled in our **Information Web Retrieval & Analytics** course project
([veysean/khmer-news-search-engine](https://github.com/veysean/khmer-news-search-engine)).
This project uses a frozen copy of that crawl and does not depend on the other repository's code.

| | |
|---|---|
| Copied from | `data/raw/raw_<source_site>.jsonl` |
| Source commit | `8c5c8b9` (2026-11-23), the last commit that changed the raw files |
| Imported on | 2026-12-15 |
| Location here | `data/ir_snapshot/` (never edited; checksums in `MANIFEST.json`) |
| Raw articles | 3,729 from 4 sites |

Each record has 11 fields (schema: `schema/article_schema.json` in the IR repo). The fields used here are
`doc_id`, `source_site`, `title`, `body` (uncleaned, paragraphs joined by `\n`), `category`
(slug of the listing page the article was found on), `published_date` and `url`.

## Sources and crawl credit

| Site | `source_site` | Crawled by | Articles | robots.txt | Delay used |
|---|---|---|---:|---|---|
| [Kampuchea Thmey](https://www.kampucheathmey.com) | `kampucheathmey` | Sonika | 950 | `Crawl-delay: 10`, respected | 10 s |
| [DAP News](https://dap-news.com) | `dapnews` | Veysean | 929 | disallows `/wp-admin/` only | 2 s |
| [CEN](https://cen.com.kh) | `cen` | Sivmey | 900 | disallows `/wp-admin/` only | 2 s |
| [Koh Santepheap](https://kohsantepheapdaily.com.kh) | `kohsantepheap` | Gechty | 950 | disallows `/wp-admin/` only | 2 s |

Sivmey is in the IR team but not the ML team: credit them whenever the dataset is described.

**Ethics.** None of the sites has terms of use that forbid crawling. CEN and Kampuchea Thmey show copyright
notices (CEN forbids *republishing* without permission). The articles stay the publishers' property. They
are used only for a non-commercial student project and are not republished. The demo shows predictions,
not article text. The full robots.txt and terms notes are in the IR repo under `docs/data_log/`.

## Label mapping

Site category slug → project class (machine-readable: `config.json` → `label_map`).

| Class | cen | dapnews | kampucheathmey | kohsantepheap |
|---|---|---|---|---|
| politics | politics | politics | politics | politic |
| economy | economy | economy | business-economic | money |
| entertainment | entertainment | entertainment | entertainment | entetaintment |
| sport | — (no section) | sport | sports | sport |
| technology | technology | technology | tech | technology |
| life | life (`/category/heal-beauty`) | life (`/category/health/`) | health | health |
| *dropped* | world, national | | belief | |

"life" is a **health** class in practice. Every site's "life" listing is a health section, and Koh
Santepheap's own life-social section tags every article, so it can't be used.

## Counts after mapping (before cleaning)

| Class | cen | dapnews | kampucheathmey | kohsantepheap | Total |
|---|---:|---:|---:|---:|---:|
| politics | 150 | 150 | 150 | 150 | 600 |
| economy | 150 | 150 | 150 | 150 | 600 |
| entertainment | 150 | 129 | 150 | 150 | 579 |
| sport | 0 | 200 | 200 | 200 | 600 |
| technology | 150 | 150 | 150 | 150 | 600 |
| life | 150 | 150 | 75 | 150 | 525 |
| **Total** | 750 | 929 | 875 | 950 | **3,504** |