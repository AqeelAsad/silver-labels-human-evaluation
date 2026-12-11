#!/usr/bin/env python3
"""Verify adjudicated pilot-training labels and freeze a combined human train set."""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__import__("os").environ.get("SENTIMENT_PROJECT_ROOT", Path(__file__).resolve().parent))
PILOT = ROOT / "human_annotation_pilot_v56"
REVIEW = PILOT / "annotation_review_v57"
ASSIGNMENT_PATH = PILOT / "keep_private/sealed_pilot_assignment.csv"
RETURNED = PILOT / "returned"
HUMAN = ROOT / "human_training_package_v46/final_human_labels_v48"
OUT = PILOT / "frozen_train_v58"
VALID_LABELS = {"negative", "neutral", "positive"}


def need(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def norm(value):
    return " ".join(str(value).casefold().split())


def main():
    need(not OUT.exists(), f"Output exists; refusing overwrite: {OUT}")
    print("[1/6] Verifying V57 outputs and frozen inputs...", flush=True)
    summary_path = REVIEW / "TRAIN_AGREEMENT_SUMMARY.json"
    direct_path = REVIEW / "agreed_train_labels.csv"
    adjudication_path = REVIEW / "adjudication_needed_train.csv"
    assignment_path = ASSIGNMENT_PATH
    for p in (summary_path, direct_path, adjudication_path, assignment_path):
        need(p.is_file(), f"Missing required file: {p}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    need(summary["training_rows"] == 399, "V57 training row count mismatch")
    need(summary["rows_requiring_adjudication"] == 64,
         "V57 adjudication count mismatch")

    print("[2/6] Reconstructing the blinded training-only adjudication set...", flush=True)
    assignment = pd.read_csv(assignment_path, keep_default_na=False)
    need(len(assignment) == 600 and assignment.annotation_id.is_unique,
         "Private pilot assignment integrity failure")
    train_assignment = assignment.loc[assignment.role.eq("pilot_train")].copy()
    need(len(train_assignment) == 399, "Expected 399 training assignment rows")

    annotators = {}
    for name in ("A", "B"):
        p = RETURNED / f"annotator_{name}_completed.csv"
        need(p.is_file(), f"Missing returned annotation file: {p}")
        d = pd.read_csv(p, keep_default_na=False)
        need({"annotation_id", "raw_tweet", "human_label"}.issubset(d.columns),
             f"Unexpected returned schema for annotator {name}")
        need(d.annotation_id.is_unique and len(d) == 600,
             f"Returned annotation integrity failure for {name}")
        annotators[name] = d

    a = annotators["A"][["annotation_id", "raw_tweet", "human_label"]].rename(
        columns={"human_label": "label_A"})
    b = annotators["B"][["annotation_id", "raw_tweet", "human_label"]].rename(
        columns={"human_label": "label_B", "raw_tweet": "raw_tweet_B"})
    paired = train_assignment.merge(a, on="annotation_id", validate="one_to_one")
    paired = paired.merge(b, on="annotation_id", validate="one_to_one")
    need((paired.raw_tweet == paired.raw_tweet_B).all(),
         "Annotators' returned tweet text differs")
    paired["label_A"] = paired.label_A.map(lambda x: str(x).strip().casefold())
    paired["label_B"] = paired.label_B.map(lambda x: str(x).strip().casefold())
    need(paired.label_A.isin(VALID_LABELS | {"uncertain"}).all(),
         "Invalid training label from annotator A")
    need(paired.label_B.isin(VALID_LABELS | {"uncertain"}).all(),
         "Invalid training label from annotator B")
    expected_ids = set(paired.loc[
        paired.label_A.ne(paired.label_B)
        | paired.label_A.eq("uncertain")
        | paired.label_B.eq("uncertain"), "annotation_id"])
    need(len(expected_ids) == 64, f"Reconstructed disagreement count is {len(expected_ids)}")

    print("[3/6] Verifying all 64 adjudication decisions...", flush=True)
    adjudication = pd.read_csv(adjudication_path, keep_default_na=False)
    required = {"annotation_id", "cache_row", "text_group", "raw_tweet",
                "label_A", "label_B", "adjudicated_label"}
    need(required.issubset(adjudication.columns), "Unexpected adjudication file schema")
    need(adjudication.annotation_id.is_unique, "Duplicate IDs in adjudication file")
    need(set(adjudication.annotation_id) == expected_ids,
         "Adjudication IDs do not match the 64 expected training disagreements")
    expected_by_id = paired.set_index("annotation_id")
    assignment_by_id = train_assignment.set_index("annotation_id")
    for row in adjudication.itertuples(index=False):
        src = expected_by_id.loc[row.annotation_id]
        assigned = assignment_by_id.loc[row.annotation_id]
        need(row.raw_tweet == src.raw_tweet, f"Tweet text changed: {row.annotation_id}")
        need(str(row.label_A).strip().casefold() == src.label_A,
             f"Annotator A label changed: {row.annotation_id}")
        need(str(row.label_B).strip().casefold() == src.label_B,
             f"Annotator B label changed: {row.annotation_id}")
        need(int(row.cache_row) == int(assigned.cache_row),
             f"cache_row changed: {row.annotation_id}")
        need(str(row.text_group) == str(assigned.text_group),
             f"text_group changed: {row.annotation_id}")
    adjudication["adjudicated_label"] = adjudication.adjudicated_label.map(
        lambda x: str(x).strip().casefold())
    need(adjudication.adjudicated_label.isin(VALID_LABELS).all(),
         "Every adjudicated_label must be negative, neutral, or positive")

    print("[4/6] Freezing 399 pilot training labels...", flush=True)
    agreed = pd.read_csv(direct_path, keep_default_na=False)
    need({"annotation_id", "cache_row", "text_group", "human_label"}.issubset(agreed.columns),
         "Unexpected V57 agreed-label schema")
    need(agreed.annotation_id.is_unique, "Duplicate direct-agreement IDs")
    direct_ids = set(paired.loc[
        paired.label_A.eq(paired.label_B) & paired.label_A.ne("uncertain"), "annotation_id"])
    need(set(agreed.annotation_id) == direct_ids,
         "Direct-agreement rows do not match returned annotations")

    direct = agreed[["annotation_id", "cache_row", "text_group", "human_label"]].copy()
    adjud = adjudication[
        ["annotation_id", "cache_row", "text_group", "adjudicated_label"]
    ].copy().rename(columns={"adjudicated_label": "human_label"})
    pilot = pd.concat([direct, adjud], ignore_index=True)
    need(len(pilot) == 399 and pilot.annotation_id.is_unique,
         "Frozen pilot training labels are not exactly 399 unique rows")
    need(pilot.human_label.isin(VALID_LABELS).all(), "Invalid frozen pilot label")
    pilot["raw_tweet"] = pilot.annotation_id.map(
        dict(zip(annotators["A"].annotation_id, annotators["A"].raw_tweet)))
    need(pilot.raw_tweet.notna().all(), "Could not restore raw tweet text for pilot rows")

    print("[5/6] Combining with original V48 human training set and checking disjointness...", flush=True)
    human_manifest_path = HUMAN / "FROZEN_HUMAN_TRAIN_VAL_MANIFEST.json"
    need(human_manifest_path.is_file(), f"Missing {human_manifest_path}")
    human_manifest = json.loads(human_manifest_path.read_text(encoding="utf-8"))
    old_train_path = HUMAN / "human_train.csv"
    old_val_path = HUMAN / "human_validation.csv"
    for p in (old_train_path, old_val_path):
        need(sha(p) == human_manifest["output_hashes"][p.name],
             f"V48 frozen input hash mismatch: {p}")
    old_train = pd.read_csv(old_train_path, keep_default_na=False)
    old_val = pd.read_csv(old_val_path, keep_default_na=False)
    need({"annotation_id", "cache_row", "text_group", "raw_tweet", "human_label"}.issubset(old_train.columns),
         "Unexpected V48 human training schema")
    need({"cache_row", "text_group", "raw_tweet"}.issubset(old_val.columns),
         "Unexpected V48 validation schema")
    need(not (set(pilot.cache_row.astype(int)) & set(old_train.cache_row.astype(int))),
         "Pilot rows overlap original human training rows")
    need(not (set(pilot.cache_row.astype(int)) & set(old_val.cache_row.astype(int))),
         "Pilot rows overlap original human validation rows")
    need(not (set(pilot.text_group.astype(str)) & set(old_train.text_group.astype(str))),
         "Pilot groups overlap original human training groups")
    need(not (set(pilot.text_group.astype(str)) & set(old_val.text_group.astype(str))),
         "Pilot groups overlap original human validation groups")
    need(not (set(pilot.raw_tweet.map(norm)) & set(old_train.raw_tweet.map(norm))),
         "Pilot texts overlap original human training texts")
    need(not (set(pilot.raw_tweet.map(norm)) & set(old_val.raw_tweet.map(norm))),
         "Pilot texts overlap original human validation texts")

    pilot["source"] = "new_blinded_pilot"
    old = old_train[
        ["annotation_id", "cache_row", "text_group", "raw_tweet", "human_label"]
    ].copy()
    old["source"] = "V48_human_train"
    combined = pd.concat([old, pilot[
        ["annotation_id", "cache_row", "text_group", "raw_tweet", "human_label", "source"]
    ]], ignore_index=True)
    need(len(combined) == 1599 and combined.annotation_id.is_unique,
         "Combined human training set integrity failure")
    need(combined.human_label.isin(VALID_LABELS).all(),
         "Combined training set contains invalid labels")

    OUT.mkdir(parents=True)
    pilot.to_csv(OUT / "frozen_pilot_train_labels.csv", index=False)
    combined.to_csv(OUT / "combined_human_train_1599.csv", index=False)
    manifest = {
        "status": "pilot_train_labels_frozen",
        "pilot_train_rows": len(pilot),
        "direct_agreement_rows": len(direct),
        "adjudicated_rows": len(adjud),
        "combined_human_train_rows": len(combined),
        "pilot_class_counts": pilot.human_label.value_counts().to_dict(),
        "combined_class_counts": combined.human_label.value_counts().to_dict(),
        "test_labels_evaluated_or_summarized": False,
        "validation_set_unchanged": True,
        "pilot_train_test_text_groups_disjoint": True,
        "outputs": {
            "pilot_labels": str(OUT / "frozen_pilot_train_labels.csv"),
            "combined_train": str(OUT / "combined_human_train_1599.csv"),
        },
        "input_hashes": {
            "adjudication": sha(adjudication_path),
            "direct_agreements": sha(direct_path),
            "private_assignment": sha(assignment_path),
            "annotator_A": sha(RETURNED / "annotator_A_completed.csv"),
            "annotator_B": sha(RETURNED / "annotator_B_completed.csv"),
            "v48_train": sha(old_train_path),
            "v48_validation": sha(old_val_path),
        },
    }
    (OUT / "FROZEN_PILOT_TRAIN_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")

    print("[6/6] Complete.", flush=True)
    print("========== COPY SUMMARY START ==========")
    print(json.dumps(manifest, indent=2))
    print("========== COPY SUMMARY END ==========")


if __name__ == "__main__":
    main()
