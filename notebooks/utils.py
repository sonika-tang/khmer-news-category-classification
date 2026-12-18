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
    with open(file, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_data(version: str = "clean", split_column: str = "split", include_test: bool = False):
    """Return (train, val) DataFrames, or (train, val, test) when include_test=True.

    version:      "raw" or "clean" (data/dataset_<version>.jsonl)
    split_column: "split" (random stratified) or "split_heldout" (train/val on other sources, test = held-out source)
    """
    df = pd.DataFrame(read_jsonl(path(f"dataset_{version}")))
    splits = pd.read_csv(path("splits"))
    df = df.merge(splits[["doc_id", split_column]], on="doc_id", how="inner")
    parts = [df[df[split_column] == name].reset_index(drop=True) for name in ("train", "val")]
    if include_test:
        parts.append(df[df[split_column] == "test"].reset_index(drop=True))
    return tuple(parts)


# Invisible characters, written as escape codes so editors can't drop them:
# zero-width space, zero-width non-joiner, zero-width joiner, word joiner, byte-order mark.
ZERO_WIDTH = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")


def normalize(text: str) -> str:
    """Unicode NFC + remove zero-width characters + collapse spaces inside each line."""
    text = unicodedata.normalize("NFC", text)
    text = ZERO_WIDTH.sub("", text)
    lines = (re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n"))
    return "\n".join(line for line in lines if line)


def clean_text(text: str) -> str:
    """normalize() + remove boilerplate. Rules are decided in week 1 from 02_eda.ipynb.

    Candidates seen in the raw data (decide, then record in docs/progress_log.md):
      - copyright lines that reveal the source, e.g. CEN "រក្សាសិទ្ធិគ្រប់យ៉ាងដោយ CEN"
        (a source give-away the model could learn instead of the topic)
      - share / "read more" / photo-credit lines
      - leading datelines such as "ភ្នំពេញ៖"
    """
    raise NotImplementedError("TODO: boilerplate rules, after EDA")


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
