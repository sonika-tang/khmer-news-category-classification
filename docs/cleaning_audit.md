# Cleaning audit: findings on version 1.0 and results of version 1.1

**Dataset:** version **1.1** (frozen 2026-12-22, `data/freeze_manifest.json`). **Earlier version:** 1.0 (frozen
2026-12-21).

This document has two parts:

* **Part A (historical)** is the audit of version 1.0 (2026-12-21). It found what cleaning missed or broke.
* **Part B (current)** gives the measured result of the four rules (R1–R4) that the project owner approved after
  that audit. They are now part of `clean_text` in `notebooks/utils.py` and of dataset version 1.1.

---

## 1. Purpose and method

**Question:** after `clean_text`, is the remaining text news, and nothing else?

Cleaning (D3, D4) should remove website boilerplate and normalize the writing, while keeping every sentence of the
news. Notebook 02 (section 4.3) checks the cleaning with patterns that must reach **0**. Those patterns are written
from the rules, so they can only show that the rules run. This audit asks a harder question: **what is still in the
cleaned text that is not news, and what did cleaning break?**

How we checked:

* Every cleaned article was compared with its raw version, matched by `doc_id` (3,311 pairs).
* Patterns were counted **independently of the rules**: e-mail addresses, bare domains, invisible Unicode characters
  and the text left **around** a removed link.
* Every match below a few dozen articles was **read in context**. A match is not a failure by itself. For example,
  `រក្សាសិទ្ធិ` (*copyright / reserves the right*) also appears in legal news.

Every finding is sorted into one group:

| Group | Meaning |
|---|---|
| **A. Cleaning failure** | A rule ran, but left a broken or partial result, or removed real content |
| **B. Missing rule** | Non-news text that no rule removed |
| **C. Legitimate content** | Matches a suspicious pattern but is news and must stay |
| **D. Manual review** | Website-specific text where a general rule would be risky |

## 2. Dataset overview (the same in both versions)

| Item | Count |
|---|---:|
| Raw articles (`dataset_raw.jsonl`, unchanged) | 3,504 |
| Excluded: unusable (D1) | 27 |
| Excluded: out of scope (D5) | 166 |
| **Cleaned articles (`dataset_clean.jsonl`)** | **3,311** |
| Labelled articles | 3,295 |
| Unscored (uncertain label, kept with an empty label) | 16 |

| Website | Cleaned articles | `doc_id` prefix |
|---|---:|---|
| CEN | 651 | `cen_` |
| DAP News | 903 | `dap_` |
| Kampuchea Thmey | 875 | `kt_` |
| Koh Santepheap | 882 | `ks_` |

---

# Part A. Audit of version 1.0 (historical, 2026-12-21)

## 3. Rules of version 1.0

`clean_text(x) = remove_boilerplate(normalize_khmer(x))`.

| Step | Code | What it does |
|---|---|---|
| Unicode NFC | `normalize` | One code-point sequence for each written form |
| Zero-width characters | `ZERO_WIDTH` | Removes U+200B, U+200C, U+200D, U+2060 and U+FEFF, and no other invisible character |
| Spaces | `HORIZONTAL_SPACE`, `tidy_spaces` | Collapses spaces, strips lines, drops empty lines |
| Spelling, digits, punctuation | `COENG_DA → COENG_TA`, `KHMER_DIGITS`, `SPACE_BEFORE_MARK` | `្ដ` → `្ត`, `០–៩` → `0–9`, no space before `។ ៖ ៕` |
| Web links, handles | `URL`, `HANDLE` | `http(s)://` or `www.` links and `@name` handles, anywhere in a line |
| Link-only lines | `EMPTY_LINK_LINE` | Drops a line that held only a link and a label such as `Facebook:` |
| Copyright, bylines, credits | `COPYRIGHT`, `CREDIT`, `BARE_CREDIT` | At the **end** of the article, or as a whole line |
| Whole lines | `WHOLE_LINE`, `BOILERPLATE_LINES` | "Click to read", translator and source lines, two exact Vietjet profile lines |
| Openings | `OPENING` | Datelines, class prefixes, CEN series names, news flags |

The rules are deliberately narrow, so a sentence about copyright law stays. Their side effect: **the URL rule
removed the link but not the words around it.**

## 4. What the version 1.0 audit found

**50 articles (1.5%)** had non-news text or a sentence damaged by cleaning. The audit counted 48. Two more
(`dap_180781`, `dap_171645`) were found by the check of version 1.1. They were also in version 1.0.

| Finding | Group | Articles | Examples |
|---|---|---:|---|
| Link removed, call to action left at the end (*"more information at"*) | A | 18 | `dap_462667`: `… និងជាច្រើនទៀត។ ព័ត៌មានបន្ថែមនៅ` |
| Link removed, label left with nothing after it | A | 10 | `cen_931106`: `• Facebook: • LinkedIn: • Telegram:` |
| Link removed, empty brackets left | A | 9 | `kt_819345`: `ចុះឈ្មោះតាមដំណភ្ជាប់ ( )៕` |
| Link removed, call to action left in the middle of a line | A | 2 | `dap_180781`: `អានបន្តអំពី SOPs តាមដំណរភ្ជាប់នេះ៖ អ្នកក៏អាច…` |
| Link removed, pieces of a link with spaces left | A | 3 | `dap_547242`: `( 03 mOpEvY)` |
| Link removed, but the link was the news | A | 2 | `kt_912127`: `Domain ផ្លូវការរបស់កម្មវិធីនេះ គឺ។` (*"the official domain is."*) |
| Press-contact block at the end of a press release | B | 5 | `cen_908894`: contact heading, 3 e-mails and a phone number |
| Credit form without a rule (`ដកស្រង់៖`, `និពន្ធដោយ៖`, `អត្ថបទពាក់ព័ន្ធ៖`) | B | 4 | `ks_2270262`: `…៕ ដកស្រង់៖ Volleyball World …` |
| Left-to-right mark U+200E | B | 2 | `cen_875336`, `ks_2292891` |
| Reworded Vietjet profiles (16), "About X" sections (11), Kampuchea Thmey photo captions (28) | D | 52 | not counted in the 50 |

An article can have more than one finding. 28 of the 50 were on DAP News, mostly sponsored press releases.

**E-mail addresses (13 articles):**
* 5 were in the press-contact blocks above.
* 5 were official notices, where the address is the message (C): `cen_922589`, `cen_922350`, `cen_848709`,
  `cen_812757`, `dap_287120`.
* 3 needed a human decision (D): `dap_352410` (contact block in the middle), `dap_367004` (hotel advert) and
  `dap_337858` (event announcement).

### Why the earlier check reported 0

1. Its patterns were written from the rules: the zero-width pattern was exactly `ZERO_WIDTH`, so U+200E could never
   be counted. `after == 0` proves that the rules **run**, not that the text is **clean**.
2. It looked for the boilerplate, not for what removing it leaves behind. "Web link: 96 → 1" looked like success.
3. E-mail addresses, contact blocks and the three credit words had no pattern at all.
4. Counting words on raw text undercounts them: a zero-width space inside a word breaks the match.
5. The before/after samples showed only the first and last characters of 10 articles.

## 5. Approved changes (R1–R4)

The project owner approved four rules, each with a safeguard:

| Rule | What it removes | Only when (safeguard) | Code in `utils.py` |
|---|---|---|---|
| **R1** | Text-direction marks U+200E, U+200F, U+202A–U+202E, U+2066–U+2069 | Always. They are invisible in Khmer text. Other format characters (emoji tags, U+FE0F) and the zero-width decisions are unchanged | `BIDI_MARKS` in `normalize` |
| **R2** | Empty `( )` / `[ ]`, empty labels (`Facebook:`), a call to action at the end of the line (*"more information at"*, *"please go to"*, *"via the link"*) | Only on a line from which a link or handle was **actually removed**. A final `។` stays | `remove_link_residue`, `EMPTY_BRACKETS`, `EMPTY_LABEL`, `LINK_STUB` |
| **R3** | A trailing press-contact block | A known heading in the **last 12 lines**, and an **e-mail address** after it. E-mails are never removed by themselves | `remove_contact_block`, `CONTACT_HEAD`, `EMAIL` |
| **R4** | `ដកស្រង់៖ …` after `៕` at the end; a line `និពន្ធដោយ៖ …`; a line `អត្ថបទពាក់ព័ន្ធ៖` | Only in these positions. The words inside sentences stay | `TRAILING`, `WHOLE_LINE` |

---

# Part B. Results of version 1.1 (current, 2026-12-22)

## 6. What changed

The new dataset was built by Notebook 02 from `dataset_raw.jsonl` and the review files. `dataset_clean.jsonl` was
overwritten in place, and the tokens were segmented again with khmer-nltk.

| Item | Version 1.0 | Version 1.1 |
|---|---:|---:|
| Articles | 3,311 | 3,311 (same IDs, same order) |
| Characters in `text` | 6,857,487 | 6,855,198 (−2,289) |
| Tokens | 1,324,874 | 1,324,500 (−374) |
| Articles whose `text` and `tokens` changed | | **41** (DAP News 22, CEN 8, Kampuchea Thmey 8, Koh Santepheap 3) |
| Articles whose `title` changed | | 2 (`cen_923473`: empty `[ ]`; `cen_875336`: U+200E) |
| Labels, original labels, group IDs, URLs, dates | | unchanged |
| `splits.csv`, the 5 review files, `dataset_raw.jsonl` | | byte-identical |

* **Removed per article:** 3 to 426 characters. The largest removal is `cen_908894` (its press-contact block). The
  smallest share of an article that was kept is 87.9% (`cen_928185`).
* **Changed articles by split:** train 25, val 5, test 10, unscored 1. In `split_heldout`: train 13, val 5, test 22,
  unscored 1.
* **By rule:**
  * R1: 2 articles;
  * R3: 5 articles;
  * R4: 4 articles;
  * R2 alone: 30 articles, including 3 not in the v1.0 list:
    * `cen_925928`: *"via the link"*;
    * `dap_466765`: a dangling *"for more information about the offer, please go to the website"* line;
    * `dap_513865`: empty `Telegram:` labels.

### Before and after (articles that contain the pattern, of 3,311)

| Pattern | Regular expression (Python) | Raw | v1.0 | v1.1 |
|---|---|---:|---:|---:|
| Khmer digits | `[\u17e0-\u17e9]` | 3,078 | 0 | 0 |
| Zero-width characters | `[\u200b\u200c\u200d\u2060\ufeff]` | 1,892 | 0 | 0 |
| **Left-to-right mark U+200E** | `\u200e` | 2 | 2 | **0** |
| Any format character (Cf) | `unicodedata.category(c) == "Cf"` | 1,892 | 3 | 1 (`dap_615004`, emoji flag, kept) |
| Two or more spaces | `  +` | 125 | 0 | 0 |
| Coeng DA spelling | `\u17d2\u178a` | 1,337 | 0 | 0 |
| Copyright note | `រក្សា\s*សិទ្ធិ?\s*(?:គ្រប់យ៉ាង\s*)?ដោយ` | 435 | 1 | 1 |
| Copyright word (any use) | `រក្សា\s*សិទ្ធ` | 437 | 7 | 7 |
| Translator credit | `ប្រែ\s*សម្រួល` | 121 | 0 | 0 |
| Translator word | `អ្នកបកប្រែ` | 5 | 5 | 5 |
| Byline `ដោយ៖` | `ដោយ\s*[៖ៈ:]` | 634 | 3 | 2 |
| Web link | `https?://\|www\.` | 96 | 1 | 1 |
| Bare domain | `(?i)\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com\|org\|net\|kh\|gov\|asia\|info\|io)\b` | 125 | 67 | 64 |
| **E-mail address** | `[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}` | 13 | 13 | **8** |
| Click / read more / related | `ចុចអាន\|ចុចលីង\|អានបន្ត\|អានបន្ថែម\|អត្ថបទពាក់ព័ន្ធ` | 40 | 4 | 3 |
| "Please go to" | `សូមចូលទៅកាន់` | 26 | 29 | 22 |
| **Ends with a call to action** | `(?:សូមចូលទៅកាន់\|ព័ត៌មានបន្ថែមនៅ\|តំណភ្ជាប់\|គេហទំព័រ)\s*[៖:]?\s*[.។៕]?\s*$` | 0 | 18 | **5** |
| **Empty brackets** | `\(\s*\)\|\[\s*\]` | 1 | 9 | **1** |
| **Label with nothing after it** | `(?i)(?:facebook\|telegram\|linkedin\|…)\s*(?:page)?\s*[៖:]\s*(?:$\|•)` | 0 | 7 | **0** |
| **Press-contact heading** | `សម្រាប់អ្នកសារព័ត៌មាន\|ទំនាក់ទំនងសម្រាប់អ្នកសារព័ត៌មាន\|ទំនាក់ទំនងប្រព័ន្ធផ្សព្វផ្សាយ\|ទីក្រុងចេញផ្សាយ` | 7 | 7 | **2** |
| **Credit word without a rule** | `(?:ដកស្រង់\|និពន្ធដោយ\|អត្ថបទពាក់ព័ន្ធ)\s*[៖:]` | 4 | 4 | **0** |
| Facebook / Telegram | `(?i)facebook\|telegram\|ហ្វេសប៊ុក\|តេឡេក្រាម` | 249 | 261 | 257 |
| Site name `កម្ពុជាថ្មី` | | 29 | 39 | 39 |
| Site name `កោះសន្តិភាព` | | 63 | 63 | 63 |

"Raw" counts words too low: a zero-width space inside a word breaks the match, so some v1.0 and v1.1 counts are
higher than raw. The bare-domain row uses a different expression from the first audit draft, so its numbers differ
from that draft.

## 7. Status of every finding in version 1.1

### 7.1 Problems fixed (37 of the 50 articles)

| Finding (section 4) | v1.0 | v1.1 | Examples, now clean |
|---|---:|---:|---|
| Call to action left at the end | 18 | 5 (see 7.2) | `dap_462667` ends `… និងជាច្រើនទៀត។`; all seven Vietjet `ព័ត៌មានបន្ថែមនៅ` endings are gone |
| Empty labels | 10 | 0 | `cen_931106` ends `… សូមចូលទៅកាន់ទំព័រផ្លូវការរបស់យើង៖` without the labels |
| Empty brackets | 9 | 1 (see 7.2) | `kt_819345`: `ចុះឈ្មោះតាមដំណភ្ជាប់៕` |
| Press-contact blocks | 5 | 0 | `cen_931106`, `cen_928959`, `cen_928185` (both final lines), `cen_908894`, `dap_380022` (9-line block) |
| Credit forms | 4 | 0 | `ks_2270262`, `ks_2039963`, `dap_324176`, `kt_1005775` |
| U+200E | 2 | 0 | `cen_875336`, `ks_2292891` |

`dap_448340` is partly fixed: its call to action is gone, and its other `( )` is in 7.2.

### 7.2 Intentionally retained (6 articles)

| `doc_id` | What is left | Why it stays |
|---|---|---|
| `cen_927928`, `dap_646023`, `dap_592394`, `dap_295052` | The text ends with *"… via the link."* or *"… on the website."* | A complete, grammatical sentence. R2 must not remove complete sentences |
| `kt_741879` | Ends with `សូមចូលទៅកាន់៖` (*"please go to:"*) | The link is not in the scraped text at all, so no link was removed from this line. R2 acts only where a link was removed |
| `dap_448340` | `( )` four times | These brackets are already empty in the raw text (footnote marks lost when the page was scraped), not made by cleaning |

Also kept on purpose:
* the emoji flag in `dap_615004`, whose tag characters are part of the symbol;
* U+FE0F after emoji;
* the private-use bullet in `dap_445876`.

### 7.3 Requiring manual review (5 articles, plus the D group)

| `doc_id` | What is left | Why no rule |
|---|---|---|
| `dap_180781`, `dap_171645` | *"read more about the SOP via this link:"* in the **middle** of a line | R2 only acts at the end of a line, so a call to action followed by more news is never cut |
| `dap_547242`, `dap_451205`, `dap_328180` | Pieces of links that contained spaces (`( 03 mOpEvY)`, `om/vivoCambodia`, `សូមចូលទៅកាន់ .។`) | Errors in the scraped source; a rule for them would be guesswork |
| `dap_352410`, `dap_367004`, `dap_337858` | Contact block in the middle of the article; e-mail in an advert or event announcement | R3 only removes **trailing** blocks with a known heading |
| Vietjet profiles (16), "About X" sections (11), photo captions (28) | Company descriptions and captions written like news | A rule would need a sentence list per company; better decided as a scope question (D5) |

### 7.4 Limitations that still exist (2 articles)

| `doc_id` | Problem |
|---|---|
| `kt_1099749` | An article about fake Telegram links: the official links are removed. It reads `… មានដូចជា , , …` and keeps `Domain: telegram.org` |
| `kt_912127` | `Domain ផ្លូវការរបស់កម្មវិធីនេះ គឺ។` (*"the official domain of this app is."*): the answer was the link |

The links were the content, and every link is removed. A fix needs either a list of hosts to keep or a placeholder
token. A placeholder would itself be a new website clue, because links are much more frequent on DAP News. Both
articles are covered by tests that stop the surrounding words from being damaged further.

**Total in version 1.1:** 13 of 3,311 articles (0.4%) still contain one of the findings: 6 kept on purpose, 5 for
manual review, 2 limitations. 9 are on DAP News, 3 on Kampuchea Thmey and 1 on CEN. 8 are in train and 5 in test.

## 8. Legitimate content that is preserved

These words still occur after cleaning. In the matches we read they are news, so no rule removes them everywhere.
Each example below is checked by a local test.

| Term | Example (the words are kept in v1.1) |
|---|---|
| E-mail in an official notice | `dap_287120`: *report incidents to incident@camcert.gov.kh*; also `cen_922589`, `cen_922350`, `cen_848709`, `cen_812757` |
| `រក្សាសិទ្ធិ` | `cen_927755`: *the Ministry of Justice reserves the right to act*; `ks_1896042`, `dap_257436`, `kt_690633` |
| `អ្នកបកប្រែ` | `kt_1172754`: *he worked as a translator at the Ministry of Foreign Affairs* |
| `កម្ពុជាថ្មី`, `កោះសន្តិភាព` | `kt_1202726`: *he told Kampuchea Thmey*; `ks_1937290`: *told Koh Santepheap*; `cen_718771`: *an island of peace* |
| Facebook / Telegram | `cen_927510`: *posted on his Facebook page* |
| Calls to action with a destination | `dap_283124`: *please go to the Transparency Center*; `dap_506592`: *please go to vivo.com/kh*; `cen_925928`: *please go to the FrancoTech event website* |
| Bare domains | `kt_851155`: `Verify.gov.kh`; `ks_2297894`: *according to Goal.com* |
| `និពន្ធដោយ` in a sentence | `kt_1104977`, `ks_2313110` |

## 9. Validation of version 1.1

| Check | Result |
|---|---|
| Local tests | All pass (count in the final report). 90 of them are new tests for R1–R4: removal **and** preservation (`tests/test_cleaning_v11.py`, local only) |
| Notebook 02 from top to bottom | No error; the counts 3,504 / 27 / 166 / 3,311 / 16 and 75 duplicate pairs (30 duplicate, 45 not duplicate, 0 pending) are unchanged |
| Duplicate candidates | The same 75 pairs, found by the same sources: R1–R4 changed no overlap above the threshold |
| Duplicate groups | 25 groups with 50 labelled articles; 0 groups cross `split` or `split_heldout` |
| DAP News held out | 897 DAP News articles in `split_heldout` test, 6 unscored, 0 in train or val |
| Reproducible | A build in a separate copy, without `dataset_clean.jsonl` and `splits.csv`, gave byte-identical files |
| Idempotent | `clean_text(clean_text(x)) == clean_text(x)` for all 3,504 articles |
| Manifest | `check_freeze()`: `FROZEN: version 1.1, 2026-12-22, all checksums match` |
| Website shortcut test (notebook 02, 4.4) | 78.6% after cleaning, the same as in version 1.0 (chance: 25%) |

## 10. Conclusion

* **Version 1.0's cleaning removed what its rules targeted, but it was not complete.** 50 articles (1.5%) had
  leftovers or damage, and the earlier check could not show it.
* **Version 1.1 fixes 37 of them** with four narrow rules. It changes 41 articles by 2,289 characters (0.03% of
  the text) and no legitimate example. Articles, labels, decisions, groups and splits are unchanged.
* **13 articles (0.4%) keep a finding:** 6 on purpose, 5 for manual review and 2 as a documented limitation. The
  sponsored company profiles and photo captions (52 articles) are a scope question, not a cleaning question.
* **Website clues remain.** Self-references, reporting phrases and topics chosen by each website are news text.
  The shortcut test still guesses the website of a politics article 78.6% of the time.
* **This audit is pattern-based.** It finds what we thought to look for, so boilerplate with an unlisted wording can
  still be present.
