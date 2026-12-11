#!/usr/bin/env python3
"""Create a blinded, leakage-checked 600-example human annotation pilot."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__import__("os").environ.get("SENTIMENT_PROJECT_ROOT", Path(__file__).resolve().parent))
FREEZE = ROOT / "gold_excluded_cycle_v41"
HUMAN = ROOT / "human_training_package_v46/final_human_labels_v48"
PSEUDO = ROOT / "filtered_pseudo_human_v52"
SPLITS = ROOT / "sentiment_revision_v3_20261103_001917_948423"
OUT = ROOT / "human_annotation_pilot_v56"
SEED = 20261130
LABELS = {0: "negative", 1: "neutral", 2: "positive"}


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def norm(text):
    return " ".join(str(text).casefold().split())


def read_csv(path):
    return pd.read_csv(path, keep_default_na=False)


def main():
    print("[1/7] Verifying frozen V41 human-gold inputs...", flush=True)
    protocol_path = FREEZE / "FROZEN_HUMAN_GOLD_PROTOCOL.json"
    need(protocol_path.is_file(), f"Missing {protocol_path}")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))

    cache_path = Path(protocol["source_cache"])
    eligible_path = FREEZE / protocol["eligible_silver_rows_file"]
    gold_path = FREEZE / protocol["human_gold_file"]
    frozen_inputs = (
        (cache_path, protocol["source_cache_sha256"]),
        (eligible_path, protocol["eligible_silver_rows_sha256"]),
        (gold_path, protocol["human_gold_sha256"]),
    )
    for path, expected in frozen_inputs:
        need(path.is_file(), f"Missing frozen input: {path}")
        need(sha(path) == expected, f"Frozen-input hash mismatch: {path}")

    print("[2/7] Verifying V48 human labels and V52 pseudo-label exclusions...", flush=True)
    human_manifest_path = HUMAN / "FROZEN_HUMAN_TRAIN_VAL_MANIFEST.json"
    need(human_manifest_path.is_file(), f"Missing {human_manifest_path}")
    human_manifest = json.loads(human_manifest_path.read_text(encoding="utf-8"))
    human_files = {
        "train": HUMAN / "human_train.csv",
        "validation": HUMAN / "human_validation.csv",
    }
    for part, path in human_files.items():
        need(path.is_file(), f"Missing {path}")
        need(sha(path) == human_manifest["output_hashes"][path.name],
             f"Human {part} file hash mismatch")

    pseudo_path = PSEUDO / "pseudo_selection.npz"
    pseudo_meta_path = PSEUDO / "pseudo_selection_meta.json"
    need(pseudo_path.is_file() and pseudo_meta_path.is_file(),
         "V52 frozen pseudo selection is missing; refusing to create a pilot.")
    pseudo_meta = json.loads(pseudo_meta_path.read_text(encoding="utf-8"))
    need(sha(pseudo_path) == pseudo_meta["sha256"],
         "V52 pseudo-selection hash mismatch")
    with np.load(pseudo_path, allow_pickle=False) as z:
        need({"cache_row", "raw_tweet"}.issubset(z.files),
             "Unexpected V52 pseudo-selection schema")
        pseudo_rows = set(z["cache_row"].astype(np.int64).tolist())
        pseudo_texts = {norm(t) for t in z["raw_tweet"].astype(str) if norm(t)}

    print("[3/7] Loading cache, split manifest, and existing annotation IDs...", flush=True)
    cache = pd.read_parquet(cache_path).reset_index(drop=True)
    need({"text", "label"}.issubset(cache.columns),
         f"Unexpected cache schema: {list(cache.columns)}")
    gold = read_csv(gold_path)
    need({"cache_row", "raw_tweet"}.issubset(gold.columns),
         f"Unexpected V41 gold schema: {list(gold.columns)}")
    old_rows = set(gold["cache_row"].astype(int)) | pseudo_rows
    old_texts = {norm(t) for t in gold["raw_tweet"] if norm(t)} | pseudo_texts
    old_groups = set()

    for part, path in human_files.items():
        df = read_csv(path)
        need({"cache_row", "raw_tweet", "text_group"}.issubset(df.columns),
             f"Unexpected V48 {part} schema: {list(df.columns)}")
        old_rows.update(df["cache_row"].astype(int))
        old_texts.update(norm(t) for t in df["raw_tweet"] if norm(t))
        old_groups.update(df["text_group"].astype(str))

    split_path = SPLITS / "text_group_disjoint.csv.gz"
    need(split_path.is_file(), f"Missing {split_path}")
    split = pd.read_csv(split_path)
    need({"cache_row", "split", "text_group", "label"}.issubset(split.columns),
         f"Unexpected split schema: {list(split.columns)}")
    need(split["cache_row"].is_unique, "Duplicate cache_row values in split")
    need(split.groupby("text_group")["split"].nunique().max() == 1,
         "Original text-group split integrity check failed")

    gold_rows = set(gold["cache_row"].astype(int))
    old_groups.update(
        split.loc[split["cache_row"].isin(gold_rows), "text_group"].astype(str)
    )
    eligible = read_csv(eligible_path)
    need("cache_row" in eligible.columns,
         f"Unexpected eligible-row schema: {list(eligible.columns)}")
    eligible_rows = set(eligible["cache_row"].astype(int))

    print("[4/7] Building eligible, duplicate-free sampling pool...", flush=True)
    pool = split[
        (split["split"] == "train")
        & split["cache_row"].isin(eligible_rows)
        & ~split["cache_row"].isin(old_rows)
        & ~split["text_group"].astype(str).isin(old_groups)
    ].copy()
    rows = pool["cache_row"].astype(int).to_numpy()
    need(rows.min() >= 0 and rows.max() < len(cache),
         "Split cache_row is outside the frozen cache")
    pool["raw_tweet"] = cache["text"].fillna("").astype(str).iloc[rows].to_numpy()
    pool["norm_text"] = pool["raw_tweet"].map(norm)
    pool = pool[(pool["norm_text"] != "") & ~pool["norm_text"].isin(old_texts)]
    pool = pool.drop_duplicates("text_group")
    pool["label"] = pool["label"].astype(int)
    need(set(pool["label"]).issuperset({0, 1, 2}),
         "One or more source-label strata are absent from eligible pool")

    # Equal source-label strata give adequate coverage for a small pilot.
    chosen = []
    for label in (0, 1, 2):
        part = pool[pool["label"] == label]
        need(len(part) >= 200,
             f"Only {len(part)} unique eligible rows in {LABELS[label]} stratum")
        chosen.append(part.sample(n=200, random_state=SEED + label))
    selected = pd.concat(chosen, ignore_index=True)
    selected = selected.sample(frac=1, random_state=SEED).reset_index(drop=True)
    need(len(selected) == 600 and selected["text_group"].is_unique,
         "Selected sample size/group uniqueness check failed")
    need(not (set(selected["cache_row"].astype(int)) & old_rows),
         "Selected rows overlap previous human/pseudo labels")
    need(not (set(selected["norm_text"]) & old_texts),
         "Selected text overlaps previous human/pseudo labels")

    print("[5/7] Assigning private pilot roles, disjoint by text group...", flush=True)
    rng = np.random.default_rng(SEED)
    selected["role"] = ""
    for label in (0, 1, 2):
        idx = selected.index[selected["label"] == label].to_numpy()
        rng.shuffle(idx)
        selected.loc[idx[:133], "role"] = "pilot_train"
        selected.loc[idx[133:], "role"] = "sealed_pilot_test"
    need(int((selected["role"] == "pilot_train").sum()) == 399,
         "Pilot training allocation is not 399")
    need(int((selected["role"] == "sealed_pilot_test").sum()) == 201,
         "Pilot test allocation is not 201")
    need(not (
        set(selected.loc[selected.role == "pilot_train", "text_group"])
        & set(selected.loc[selected.role == "sealed_pilot_test", "text_group"])
    ), "Pilot train/test group leakage")

    print("[6/7] Writing annotation copies and private assignment...", flush=True)
    need(not OUT.exists(), f"Output already exists; refusing to overwrite: {OUT}")
    annotator_dir = OUT / "send_to_annotators"
    private_dir = OUT / "keep_private"
    annotator_dir.mkdir(parents=True)
    private_dir.mkdir(parents=True)
    selected["annotation_id"] = [f"P{SEED}_{i:04d}" for i in range(1, 601)]

    for name, offset in (("A", 11), ("B", 29)):
        blind = selected[["annotation_id", "raw_tweet"]].sample(
            frac=1, random_state=SEED + offset
        ).copy()
        blind["human_label"] = ""
        blind["confidence"] = ""
        blind["notes"] = ""
        blind.to_csv(annotator_dir / f"annotator_{name}.csv", index=False,
                     quoting=csv.QUOTE_ALL, encoding="utf-8")

    assignment = selected[["annotation_id", "cache_row", "text_group", "label", "role"]].copy()
    assignment["stored_label"] = assignment.pop("label").map(LABELS)
    assignment.to_csv(private_dir / "sealed_pilot_assignment.csv", index=False,
                      quoting=csv.QUOTE_ALL, encoding="utf-8")

    result = {
        "status": "pilot_annotation_package_created",
        "total_rows": 600,
        "pilot_train_rows": 399,
        "sealed_pilot_test_rows": 201,
        "sampling": "200 unique text groups per stored-label stratum",
        "old_gold_train_validation_excluded": True,
        "v52_pseudo_rows_and_texts_excluded": True,
        "duplicate_text_groups_excluded": True,
        "seed": SEED,
        "annotator_files": [str(annotator_dir / "annotator_A.csv"),
                            str(annotator_dir / "annotator_B.csv")],
        "private_assignment": str(private_dir / "sealed_pilot_assignment.csv"),
        "input_hashes": {
            "cache": sha(cache_path),
            "eligible_rows": sha(eligible_path),
            "gold": sha(gold_path),
            "human_train": sha(human_files["train"]),
            "human_validation": sha(human_files["validation"]),
            "v52_pseudo_selection": sha(pseudo_path),
        },
        "warning": "Do not share keep_private files. Do not inspect test labels until model/checkpoint choices are frozen. Stratified pilot results are not population estimates.",
    }
    (OUT / "PILOT_MANIFEST.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("[7/7] Complete.", flush=True)
    print("========== COPY SUMMARY START ==========")
    print(json.dumps(result, indent=2))
    print("========== COPY SUMMARY END ==========")


if __name__ == "__main__":
    main()
