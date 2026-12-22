"""Shared helpers for every notebook and the demo.

Keep text processing here (not copied into notebooks) so that the raw-vs-clean comparison,
all models and the demo use exactly the same cleaning.

    from utils import load_config, load_data, clean_text, segment, evaluate, log_result
"""

import csv
import json
import re
import unicodedata
from datetime import datetime
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config() -> dict:
    with open(PROJECT_ROOT / "config.json", encoding="utf-8") as f:
        return json.load(f)


def path(key: str) -> Path:
    """Absolute path for a key in config["paths"], e.g. path("splits")."""
    return PROJECT_ROOT / load_config()["paths"][key]


def read_jsonl(file: str | Path) -> list[dict]:
    with open(file, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows: list[dict], file: str | Path) -> None:
    Path(file).parent.mkdir(parents=True, exist_ok=True)
    with open(file, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_csv(file: str | Path) -> list[dict]:
    # utf-8-sig: also reads a file that Excel saved with a byte-order mark
    with open(file, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def join_splits(data: pd.DataFrame, splits: pd.DataFrame, version: str, excluded: set[str]) -> pd.DataFrame:
    """Join a dataset file to the split manifest, refusing to lose or duplicate any article.

    Labels, original labels and groups come from the manifest, so the raw and clean views are identical
    in everything but the text. The raw file also holds the excluded articles; nothing else may be extra.
    """
    for name, frame in (("dataset", data), ("splits", splits)):
        if repeated := sorted(frame.doc_id[frame.doc_id.duplicated()]):
            raise ValueError(f"Repeated doc_id in {name}: {repeated[:5]}")
    if missing := sorted(set(splits.doc_id) - set(data.doc_id)):
        raise ValueError(f"In splits but not in the {version} dataset: {missing[:5]}")
    extra = set(data.doc_id) - set(splits.doc_id)
    allowed = excluded if version == "raw" else set()
    if extra != allowed:
        raise ValueError(f"{version} dataset and splits disagree on excluded articles: "
                         f"{sorted(extra ^ allowed)[:5]}")
    merged = splits.merge(data, on="doc_id", how="left", validate="one_to_one", suffixes=("", "_data"))
    # The raw file still carries the original labels; the clean file must carry the final ones.
    expected = "original_label" if version == "raw" else "label"
    data_label = "label_data" if "label_data" in merged else "label"
    if (mismatch := merged[data_label] != merged[expected]).any():
        raise ValueError(f"Labels differ from the manifest: {sorted(merged.doc_id[mismatch])[:5]}")
    return merged.drop(columns=[c for c in merged if c.endswith("_data")])


def load_data(version: str = "clean", split_column: str = "split", include_test: bool = False):
    """Return (train, val) DataFrames, or (train, val, test) when include_test=True.

    version:      "raw" or "clean" (data/dataset_<version>.jsonl)
    split_column: "split" (random, group-aware) or "split_heldout" (train/val on other sources,
                  test = held-out source only)

    Rows marked "unscored" in the split column are never returned.

    Cross-validation on train must be grouped: use StratifiedGroupKFold with groups=train.group_id.
    """
    if version not in ("raw", "clean") or split_column not in ("split", "split_heldout"):
        raise ValueError(f"Unknown version or split column: {version!r}, {split_column!r}")
    data = pd.DataFrame(read_jsonl(path(f"dataset_{version}")))
    splits = pd.read_csv(path("splits"), dtype=str, keep_default_na=False)
    excluded = {r["doc_id"] for r in read_csv(path("d1_exclusions"))}
    excluded |= {r["doc_id"] for r in read_csv(path("d5_review")) if r["final_action"] == "exclude"}
    df = join_splits(data, splits, version, excluded)
    names = ("train", "val", "test") if include_test else ("train", "val")
    # Articles with an uncertain label have no label and the split "unscored": they must never be returned.
    if unknown := sorted(set(df.label[df[split_column] != "unscored"]) - set(load_config()["classes"])):
        raise ValueError(f"Articles in {split_column} without a valid class: {unknown}")
    return tuple(df[df[split_column] == name].reset_index(drop=True) for name in names)


def normalize(text: str) -> str:
    """Unicode NFC + remove zero-width characters and direction marks + collapse spaces inside each line."""
    text = unicodedata.normalize("NFC", text)
    text = BIDI_MARKS.sub("", ZERO_WIDTH.sub("", text))
    lines = (re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n"))
    return "\n".join(line for line in lines if line)


# ================================================================ text cleaning (D3, D4)
# clean_text() = normalize() + the other D4 rules (normalize_khmer), then the D3 rules (remove_boilerplate).
# Its input is one article as "title\nbody". It needs no source_site, so the demo uses it on pasted text.
# "Sites" in the comments are where a rule matches in the raw data; every rule is applied to every text. The rules are narrow on purpose: credit, copyright and
# source text is removed only as a separate trailing or whole-line item, and openings only if listed below.
# Step-by-step examples are in 02_prepare_clean.ipynb.

# ---------------------------------------------------------------- D4: normalization

# zero-width space, non-joiner, joiner, word joiner, byte-order mark
ZERO_WIDTH = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")
# Text-direction marks (left-to-right mark U+200E and the other bidirectional controls), invisible in Khmer
# text (v1.1, cleaning audit R1). Other format characters, such as the tags of flag emoji, are kept.
BIDI_MARKS = re.compile("[\u200e\u200f\u202a-\u202e\u2066-\u2069]")
# the same subscript written two ways: a spelling habit that differs between sites (EDA B4)
COENG_DA = "\u17d2\u178a"
COENG_TA = "\u17d2\u178f"
KHMER_DIGITS = str.maketrans("\u17e0\u17e1\u17e2\u17e3\u17e4\u17e5\u17e6\u17e7\u17e8\u17e9", "0123456789")
HORIZONTAL_SPACE = re.compile(r"[^\S\n]+")  # includes non-breaking spaces (mostly DAP News, Kampuchea Thmey)
# spaces before sentence marks: all sites, mostly Koh Santepheap (EDA B4)
SPACE_BEFORE_MARK = re.compile(r" +(?=[។៖៕])")


def tidy_spaces(text: str) -> str:
    """Collapse spaces, strip every line and drop empty lines."""
    text = HORIZONTAL_SPACE.sub(" ", text)
    return "\n".join(line.strip() for line in text.split("\n") if line.strip())


def normalize_khmer(text: str) -> str:
    """normalize(), then the other D4 rules: coeng DA -> TA, ASCII digits, no space before ។ ៖ ៕.

    All sites. Numbers and punctuation are kept.
    """
    text = normalize(text)  # NFC, zero-width characters, spaces
    text = unicodedata.normalize("NFC", text)  # again: a removed character can bring two others together
    text = text.replace(COENG_DA, COENG_TA).translate(KHMER_DIGITS)
    return SPACE_BEFORE_MARK.sub("", tidy_spaces(text))


# ---------------------------------------------------------------- D3: boilerplate
# All patterns are written for text that has already been through normalize_khmer().

# Web links (EDA B3). Sites: all, mostly DAP News.
URL = re.compile(r"(?:https?://|www\.)[A-Za-z0-9\-._~:/?#\[\]@!$&'*+,;=%]+")
# Social handles "@name", but not an e-mail address or the product name "Smart @Home". Sites: DAP News, CEN.
HANDLE = re.compile(r"(?<![A-Za-z0-9._@])(?<!Smart )@[A-Za-z0-9_][A-Za-z0-9_.]*[A-Za-z0-9_]")
# A line that only held a link or a handle.
EMPTY_LINK_LINE = re.compile(
    r"^[\s•\-–—*|:៖🔗🌐]*(?:(?:Facebook|Telegram|LinkedIn|Instagram|YouTube|TikTok|Website|ហ្វេសប៊ុក|តេឡេក្រាម)"
    r"\s*(?:Page|Channel)?\s*[៖:]?)?[\s•\-–—*|:៖]*$",
    re.IGNORECASE,
)

# What a removed link leaves behind (v1.1, cleaning audit R2). Used only on a line that lost a link or handle,
# so the same words elsewhere are kept. Sites: mostly DAP News (Vietjet and company press releases).
EMPTY_BRACKETS = re.compile(r"\(\s*\)|\[\s*\]")
# A label whose link is gone: "Facebook: " followed by nothing, a bullet, or the next label.
EMPTY_LABEL = re.compile(
    r"(?:•\s*)?(?:Facebook|Telegram|LinkedIn|Instagram|YouTube|Google maps?|Location|គេហទំព័រ(?:ផ្លូវការ)?"
    r"|ហ្វេសប៊ុក|តេឡេក្រាម|កាតាឡុកផលិតផលអនឡាញ)\s*(?:Page)?\s*[៖:]\s*"
    r"(?=$|•|(?:Facebook|Telegram|LinkedIn|Instagram|Google|Location|អ៊ីមែល|ហ្វេសប៊ុក)\b|[^\s៖:]+\s*[៖:])",
    re.IGNORECASE,
)
# A call to action whose destination was the link, at the end of the line: "more information at", "please go to",
# "via the link". A final ។ stays.
LINK_STUB = re.compile(
    r"(?:សម្រាប់ព័ត៌មាន(?:បន្ថែម|លម្អិត)[^។៕\n]{0,80}?\s*)?"
    r"(?:ព័ត៌មានបន្ថែមនៅ|សូមចូលទៅកាន់(?:គេហទំព័រ)?|(?:តាម(?:រយៈ)?)?តំណភ្ជាប់(?:នេះ)?|visit)\s*[៖:]?\s*(?=[.។]?$)"
)

# Copyright note "រក្សាសិទ្ធិដោយ៖ name" (EDA B2, B3). Site: CEN, 70% of its articles.
COPYRIGHT = r"(?:រ)?ក្សារ?សិទ្ធិ?(?:គ្រប់យ៉ាង)? ?ដោយ ?[៖:]? ?[^។៕\n]{0,40}"
# The three copyright owners seen in the data: removed at the end even when glued to the sentence.
OWNED_COPYRIGHT = r"(?:រ)?ក្សារ?សិទ្ធិ?(?:គ្រប់យ៉ាង)? ?ដោយ ?[៖:]? ?(?:សុទ្ធ ?លី|ភ្នំប្រុសភ្នំស្រី|CEN) ?៕?"
# Final byline, translator, source and photo credits with a separator, "ដោយ៖ name" (EDA B1-B3).
# Sites: Koh Santepheap, DAP News, Kampuchea Thmey.
CREDIT = (
    r"\(?(?:យោងតាម)?(?:ប្រែដោយ|ដោយ|អត្ថបទ(?:ដោយ)?|អត្តបទ|ប្រែសម្រួល(?:ដោយ)?|រៀបរៀង(?:ដោយ)?|ប្រភព(?:ព័ត៌មាន)?|រូបភាព(?:ដោយ)?)"
    r" ?[៖ៈ:][^។៕\n]{0,80}"
)
# Final credits without a separator, only right after the end mark ៕ (EDA B1, B2). Same sites; "name CEN": CEN.
BARE_CREDIT = (
    r"(?:សូមចុចលីង[^។៕\n]{0,60}"
    r"|\(ប្រភព(?:ពី)?[^()\n]{0,60}\)"
    r"|\(?អត្ថបទ[^។៕\n]{0,20}វិទ្យុមិត្តភាពកម្ពុជាចិន ?\)?"
    r"|ប្រែសម្រួល [^។៕\n]{1,40}"
    r"|ដោយ(?: |(?=លោក|បណ្ឌិត))[^។៕\n]{1,60}"
    r"|រ៉ាន់ រើយ|ស និត|វិទ្យុមិត្តភាពកម្ពុជាចិន"
    r"|[^។៕\n]{1,20} CEN)"
)

# A trailing item: after a sentence/end mark, or on its own line, up to the end of the text.
TRAILING = [
    re.compile(rf" ?{OWNED_COPYRIGHT}$"),
    re.compile(rf"(?:(?<=[។៕”»])|\n|(?<=[។៕”»] )){COPYRIGHT}$"),
    re.compile(rf" {COPYRIGHT}$"),
    re.compile(rf"(?:(?<=[។៕”»!?])|(?<=[។៕”»!?] )|\n){CREDIT}$"),
    re.compile(rf"(?:(?<=៕)|(?<=៕ )|(?<=៕\n)){BARE_CREDIT}$"),
    re.compile(r"\n?© ?Agence France-Presse$"),  # agency copyright, DAP News (EDA B1)
    re.compile(r"(?:(?<=៕)|(?<=៕ ))ដកស្រង់ ?[៖:][^។៕\n]{0,80}$"),  # "excerpted from: ..." after ៕, Koh Santepheap (v1.1, R4)
]

# Whole lines removed wherever they are, except the title (EDA B1-B3).
# Sites: "click to read" Kampuchea Thmey; translator and source lines DAP News, Kampuchea Thmey.
WHOLE_LINE = [
    re.compile(r"^(?:បន្ត)?ចុចអាន[^\n]*$"),                       # "click to read ..." cross-promotion
    re.compile(r"^សូមចុចលីង[^\n]*$"),                             # "click the link below ..."
    re.compile(r"^(?:ប្រែសម្រួល(?:ដោយ)?) ?[៖ៈ:]? [^។៕\n]{1,40}$"),  # translator credit
    re.compile(r"^ប្រែសម្រួល(?:ដោយ)? ?[៖ៈ:][^។៕\n]{1,40}$"),
    re.compile(r"^\(?ប្រភព(?:ព័ត៌មាន)? ?[៖:][^។៕\n]{0,80}\)?$"),     # source line
    re.compile(rf"^{COPYRIGHT}$"),
    re.compile(r"^និពន្ធដោយ ?[៖:][^\n]{0,200}$"),  # "written by: ..." with a colon, DAP News (v1.1, R4)
    re.compile(r"^អត្ថបទពាក់ព័ន្ធ ?[៖:]?$"),        # "related articles:" alone on a line, Kampuchea Thmey (v1.1, R4)
]

# A press-contact block at the end of a press release (v1.1, cleaning audit R3): one of these headings in the
# last 12 lines, and an e-mail address after it. Sites: CEN, DAP News. E-mails in news text are kept.
CONTACT_HEAD = re.compile(
    r"^(?:សម្រាប់អ្នកសារព័ត៌មាន សូមទាក់ទង|ព័ត៌មានទំនាក់ទំនងសម្រាប់អ្នកសារព័ត៌មាន|ទំនាក់ទំនងប្រព័ន្ធផ្សព្វផ្សាយ"
    r"|ប្រភព៖[^\n]{0,60}ទីក្រុងចេញផ្សាយ៖|សម្រាប់ព័ត៌មានបន្ថែម[^\n]{0,60}សូមចូល(?:ទៅកាន់|មើល)[^\n]{0,40}៖)"
)
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
CONTACT_WINDOW = 12

# Exact repeated lines from the EDA B1 table that no pattern covers: the "about the company" text that ends
# Vietjet press releases. Site: DAP News. (The B1 horoscope lines belong to articles excluded by D5.)
BOILERPLATE_LINES = {
    "អំពី ក្រុមហ៊ុន Vietjet",
    "ក្រុមហ៊ុនអាកាសចរណ៍ជំនាន់ថ្មី Vietjet "
    "មិនត្រឹមតែបានធ្វើបដិវត្តន៍ឧស្សាហកម្មអាកាសចរណ៍នៅក្នុងប្រទេសវៀតណាមប៉ុណ្ណោះទេ "
    "ប៉ុន្តែថែមទាំងជាក្រុមហ៊ុនអាកាសចរណ៍ត្រួសត្រាយផ្លូវទូទាំងតំបន់ និងជុំវិញពិភពលោកផងដែរ។ "
    "ដោយផ្តោតលើការគ្រប់គ្រងតម្លៃ ប្រតិបត្តិការប្រកបដោយប្រសិទ្ធភាពនិងការអនុវត្ត "
    "ការប្រើប្រាស់បច្ចេកវិទ្យាចុងក្រោយបំផុតចំពោះសកម្មភាពទាំងអស់ និងឈានមុខគេ ក្រុមហ៊ុន "
    "Vietjet ផ្តល់នូវឱកាសហោះហើរជាមួយនឹងការសន្សំសំចៃ និងតម្លៃសមរម្យ "
    "ព្រមទាំងសេវាកម្មចម្រុះដើម្បីបំពេញតម្រូវការរបស់អតិថិជន។",
}

# Confirmed repeated openings "X៖" (EDA B2, B3; counted in the raw data), removed only at the start of a line.
SERIES_PREFIXES = [  # life series names, site: CEN
    "សុខភាពយើង", "ប៉ាម៉ាក់ឆ្លាតវៃ", "ស្នេហា និងអាពាហ៍ពិពាហ៍", "ស្នេហា និងអាពាពិពាហ៍", "យុវវ័យថ្ងៃនេះ",
    "យុវវ័យ និងស្នេហា", "ស្នេហា និងសុភមង្គល", "ចំណេះដឹងទូទៅ", "គ្រួសារ និងសុភមង្គល", "ស្ត្រី និងគ្រួសារ",
]
CLASS_PREFIXES = ["សុខភាព", "បច្ចេកវិទ្យា", "ចំណេះដឹង"]  # the label written in the text, site: Koh Santepheap
NEWS_FLAGS = ["Breaking News", "Update"]  # sites: DAP News, one Kampuchea Thmey article
PLACES = [  # datelines, sites: Koh Santepheap, DAP News, CEN
    "រាជធានីភ្នំពេញ", "ភ្នំពេញ", "សៀមរាប", "តាកែវ", "ព្រះវិហារ", "បរទេស", "អន្តរជាតិ", "ចិន", "វៀតណាម", "កូរ៉េ",
    "អាមេរិក", "សហរដ្ឋអាមេរិក", "សហរដ្ឋអាម៉េរិក", "ចក្រភពអង់គ្លេស", "វ៉ាស៊ីនតោន", "ប៉េកាំង", "តូក្យូ",
]
PLACE = (
    "(?:" + "|".join(sorted(map(re.escape, PLACES), key=len, reverse=True))
    + r"|(?:ខេត្ត|ប្រទេស|ទីក្រុង)[^\s៖:។]{2,25})"
)
OPENING = re.compile(
    "^(?:"
    + rf"\(?{PLACE}\)? ?[៖ៈ:]"
    + "|(?:" + "|".join(sorted(map(re.escape, SERIES_PREFIXES + CLASS_PREFIXES), key=len, reverse=True)) + ") ?[៖:]"
    + "|(?:" + "|".join(NEWS_FLAGS) + r") ?[៖:!]"
    + r") *"
)


def remove_trailing_boilerplate(text: str) -> str:
    """Remove stacked trailing items (byline, "click to read", copyright ...) until nothing changes."""
    while True:
        before = text
        for pattern in TRAILING:
            text = pattern.sub("", text).rstrip()
        lines = text.split("\n")
        if len(lines) > 1 and any(p.match(lines[-1]) for p in WHOLE_LINE):
            text = "\n".join(lines[:-1])
        if text == before:
            return text


def remove_openings(line: str) -> str:
    while True:
        stripped = OPENING.sub("", line, count=1)
        if stripped == line or not stripped:
            return line
        line = stripped


def remove_link_residue(line: str) -> str:
    """Empty brackets, empty labels and a dangling call to action, on a line that lost a link (v1.1, R2)."""
    line = tidy_spaces(line)
    while True:  # "( Facebook: )" needs two rounds
        before = line
        line = EMPTY_LABEL.sub("", EMPTY_BRACKETS.sub("", line)).strip()
        if line == before:
            return LINK_STUB.sub("", line).strip()


def remove_contact_block(lines: list[str]) -> list[str]:
    """Cut a trailing press-contact block: a known heading, and an e-mail address after it (v1.1, R3)."""
    for i in range(max(1, len(lines) - CONTACT_WINDOW), len(lines)):  # never the title
        if CONTACT_HEAD.match(lines[i]) and EMAIL.search("\n".join(lines[i:])):
            return lines[:i]
    return lines


def remove_boilerplate(text: str) -> str:
    """D3 rules on normalized "title\\nbody" text."""
    lines = []
    for line in text.split("\n"):
        without_links = HANDLE.sub("", URL.sub("", line))
        if without_links != line:
            if EMPTY_LINK_LINE.match(without_links):
                continue
            without_links = remove_link_residue(without_links)
            if not without_links or EMPTY_LINK_LINE.match(without_links):
                continue
        lines.append(without_links)
    text = tidy_spaces("\n".join(lines))
    lines = text.split("\n")
    # The first line is the title: never drop it as a whole.
    lines = lines[:1] + [line for line in lines[1:]
                         if line not in BOILERPLATE_LINES and not any(p.match(line) for p in WHOLE_LINE)]
    text = remove_trailing_boilerplate("\n".join(remove_contact_block(lines)))
    return SPACE_BEFORE_MARK.sub("", tidy_spaces("\n".join(remove_openings(line) for line in text.split("\n"))))


def clean_text(text: str) -> str:
    """The cleaning used for dataset_clean.jsonl and by the demo."""
    return remove_boilerplate(normalize_khmer(text))


# ================================================================ segmentation and metrics


def segment(text: str) -> str:
    """Khmer word segmentation with khmer-nltk; returns tokens joined by single spaces."""
    from khmernltk import word_tokenize  # imported lazily: slow to load

    return " ".join(tok for tok in word_tokenize(text) if tok.strip())


def evaluate(y_true, y_pred, labels: list[str] | None = None) -> dict:
    """Accuracy, macro precision/recall/F1 and per-class F1."""
    labels = labels or load_config()["classes"]
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    per_class = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None, zero_division=0)[2]
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": p,
        "macro_recall": r,
        "macro_f1": f1,
        "per_class_f1": dict(zip(labels, per_class.round(4).tolist())),
    }


def print_report(y_true, y_pred, labels: list[str] | None = None) -> None:
    print(classification_report(y_true, y_pred, labels=labels or load_config()["classes"], digits=4, zero_division=0))


LOG_FIELDS = [
    "date", "who", "model", "data_version", "split", "settings",
    "val_accuracy", "val_macro_f1", "train_time_s", "infer_time_s", "model_size_mb", "notes",
]


def log_result(who: str, model: str, data_version: str, split: str, settings: dict, metrics: dict,
               train_time_s: float, infer_time_s: float, model_size_mb: float, notes: str = "") -> None:
    """Append one validation run to results/validation_log.csv (the team's shared results table)."""
    file = path("validation_log")
    new = not file.exists()
    with open(file, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow({
            "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "who": who,
            "model": model,
            "data_version": data_version,
            "split": split,
            "settings": json.dumps(settings, ensure_ascii=False),
            "val_accuracy": round(metrics["accuracy"], 4),
            "val_macro_f1": round(metrics["macro_f1"], 4),
            "train_time_s": round(train_time_s, 2),
            "infer_time_s": round(infer_time_s, 4),
            "model_size_mb": round(model_size_mb, 2),
            "notes": notes,
        })
