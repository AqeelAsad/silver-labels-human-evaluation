#!/usr/bin/env python3
"""Score agreement on pilot-training rows only; leave sealed-test labels unreported."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__import__("os").environ.get("SENTIMENT_PROJECT_ROOT", Path(__file__).resolve().parent))
PILOT = ROOT / "human_annotation_pilot_v56"
TEMPLATES = PILOT / "send_to_annotators"
RETURNED = PILOT / "returned"
ASSIGNMENT = PILOT / "keep_private/sealed_pilot_assignment.csv"
OUT = PILOT / "annotation_review_v57"
LABELS = ["negative", "neutral", "positive", "uncertain"]


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def clean(value):
    return str(value).strip().casefold()


def main():
    need(not OUT.exists(), f"Output already exists; refusing to overwrite: {OUT}")
    need(ASSIGNMENT.is_file(), f"Missing private assignment: {ASSIGNMENT}")

    print("[1/5] Checking returned files against annotation templates...", flush=True)
    paths = {
        "A": RETURNED / "annotator_A_completed.csv",
        "B": RETURNED / "annotator_B_completed.csv",
    }
    frames = {}
    for name, path in paths.items():
        template_path = TEMPLATES / f"annotator_{name}.csv"
        need(path.is_file(), f"Missing completed annotation file: {path}")
        need(template_path.is_file(), f"Missing original template: {template_path}")
        template = pd.read_csv(template_path, keep_default_na=False)
        returned = pd.read_csv(path, keep_default_na=False)

        required = {"annotation_id", "raw_tweet", "human_label"}
        need(required.issubset(template.columns), f"Bad template schema for annotator {name}")
        need(required.issubset(returned.columns), f"Bad returned schema for annotator {name}")
        need(template["annotation_id"].is_unique, f"Duplicate template IDs for {name}")
        need(returned["annotation_id"].is_unique, f"Duplicate returned IDs for {name}")
        need(set(template["annotation_id"]) == set(returned["annotation_id"]),
             f"Missing or changed annotation IDs for {name}")
        expected_text = dict(zip(template["annotation_id"], template["raw_tweet"]))
        returned_text = dict(zip(returned["annotation_id"], returned["raw_tweet"]))
        need(expected_text == returned_text, f"Tweet text changed for annotator {name}")
        frames[name] = returned
        print(f"PASS: annotator {name}; {len(returned)} rows; IDs/text intact", flush=True)

    print("[2/5] Loading private split and selecting training rows only...", flush=True)
    assignment = pd.read_csv(ASSIGNMENT, keep_default_na=False)
    need({"annotation_id", "role", "cache_row", "text_group"}.issubset(assignment.columns),
         "Unexpected private assignment schema")
    need(assignment["annotation_id"].is_unique and len(assignment) == 600,
         "Pilot assignment integrity check failed")

    a = frames["A"][["annotation_id", "human_label"]].rename(
        columns={"human_label": "label_A"}
    )
    b = frames["B"][["annotation_id", "human_label"]].rename(
        columns={"human_label": "label_B"}
    )
    joined = assignment.merge(a, on="annotation_id", validate="one_to_one")
    joined = joined.merge(b, on="annotation_id", validate="one_to_one")

    # Do not calculate, print, or export any statistics or labels from the sealed test rows.
    train = joined.loc[joined["role"].eq("pilot_train")].copy()
    need(len(train) == 399, f"Expected 399 pilot-training rows; found {len(train)}")
    train["label_A"] = train["label_A"].map(clean)
    train["label_B"] = train["label_B"].map(clean)
    need(set(train["label_A"]).issubset(LABELS), "Invalid training label in annotator A file")
    need(set(train["label_B"]).issubset(LABELS), "Invalid training label in annotator B file")

    print("[3/5] Scoring training-set agreement...", flush=True)
    label_index = {label: i for i, label in enumerate(LABELS)}
    cm = np.zeros((len(LABELS), len(LABELS)), dtype=np.int64)
    for label_a, label_b in zip(train["label_A"], train["label_B"]):
        cm[label_index[label_a], label_index[label_b]] += 1
    n = int(cm.sum())
    exact = float(np.trace(cm) / n)
    expected = float(np.dot(cm.sum(axis=1), cm.sum(axis=0)) / (n * n))
    kappa = float((exact - expected) / (1 - expected)) if expected < 1 else 1.0

    needs_adjudication = train.loc[
        train["label_A"].ne(train["label_B"])
        | train["label_A"].eq("uncertain")
        | train["label_B"].eq("uncertain")
    ].copy()

    print("[4/5] Writing training adjudication and agreed-label files...", flush=True)
    OUT.mkdir(parents=True)
    text_by_id = dict(zip(frames["A"]["annotation_id"], frames["A"]["raw_tweet"]))
    adjudication = needs_adjudication[
        ["annotation_id", "cache_row", "text_group", "label_A", "label_B"]
    ].copy()
    adjudication.insert(1, "raw_tweet", adjudication["annotation_id"].map(text_by_id))
    adjudication["adjudicated_label"] = ""
    adjudication["adjudicator_note"] = ""
    adjudication.to_csv(OUT / "adjudication_needed_train.csv", index=False)

    agreed = train.loc[
        train["label_A"].eq(train["label_B"]) & train["label_A"].ne("uncertain"),
        ["annotation_id", "cache_row", "text_group", "label_A"],
    ].rename(columns={"label_A": "human_label"})
    agreed.to_csv(OUT / "agreed_train_labels.csv", index=False)

    summary = {
        "status": "pilot_training_agreement_scored",
        "training_rows": n,
        "exact_agreement": exact,
        "cohen_kappa_nominal_including_uncertain": kappa,
        "direct_agreements": int(np.trace(cm)),
        "rows_requiring_adjudication": int(len(needs_adjudication)),
        "annotator_A_uncertain": int(train["label_A"].eq("uncertain").sum()),
        "annotator_B_uncertain": int(train["label_B"].eq("uncertain").sum()),
        "class_order": LABELS,
        "confusion_rows_A_columns_B": cm.tolist(),
        "sealed_test_labels_reported": False,
        "adjudication_file": str(OUT / "adjudication_needed_train.csv"),
        "agreed_training_labels_file": str(OUT / "agreed_train_labels.csv"),
    }
    (OUT / "TRAIN_AGREEMENT_SUMMARY.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("[5/5] Complete.", flush=True)
    print("========== COPY SUMMARY START ==========")
    print(json.dumps(summary, indent=2))
    print("========== COPY SUMMARY END ==========")


if __name__ == "__main__":
    main()
