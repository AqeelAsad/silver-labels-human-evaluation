import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ROOT = Path(__import__("os").environ.get("SENTIMENT_PROJECT_ROOT", Path(__file__).resolve().parent))
AUDIT = ROOT / "label_validity_audit_v40" / "human_annotation_package_v1"
OUT = ROOT / "gold_excluded_cycle_v41"

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def save_json(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

def find_verified_file(name, expected_sha):
    candidates = sorted(ROOT.rglob(name))
    matched = []
    for p in candidates:
        if p.is_file():
            try:
                if sha256(p) == expected_sha:
                    matched.append(p)
            except Exception:
                pass
    require(
        len(matched) == 1,
        f"Expected exactly one hash-matched {name}; found {len(matched)}: {matched}"
    )
    return matched[0]

print("[1/8] Verifying completed human-audit files...", flush=True)

require(AUDIT.exists(), f"Missing audit directory: {AUDIT}")
manifest_path = AUDIT / "audit_manifest.json"
scored_path = AUDIT / "audit_scored_rows.csv"
agreement_path = AUDIT / "agreement_report.json"
sealed_path = AUDIT / "sealed_reference_labels.csv"

for p in [manifest_path, scored_path, agreement_path, sealed_path]:
    require(p.exists(), f"Missing required file: {p}")

audit_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
agreement = json.loads(agreement_path.read_text(encoding="utf-8"))

require(
    agreement.get("status") == "completed_human_gold_labels",
    "Human audit is not fully adjudicated."
)

gold = pd.read_csv(scored_path, dtype=str).fillna("")
sealed = pd.read_csv(sealed_path, dtype=str).fillna("")

required_gold = {
    "annotation_id", "cache_row", "period", "raw_tweet",
    "stored_label", "human_gold_label"
}
require(
    required_gold.issubset(gold.columns),
    f"Audit rows missing columns: {required_gold - set(gold.columns)}"
)

valid_labels = {"negative", "neutral", "positive"}
require(len(gold) == 2160, f"Expected 2160 audit rows; found {len(gold)}")
require(gold["annotation_id"].is_unique, "annotation_id is not unique")
require(gold["cache_row"].is_unique, "cache_row is not unique")
require(
    set(gold["human_gold_label"]).issubset(valid_labels),
    "Invalid or missing human_gold_label"
)
require(
    set(gold["stored_label"]).issubset(valid_labels),
    "Invalid stored_label values"
)
require(
    set(gold["annotation_id"]) == set(sealed["annotation_id"]),
    "Scored and sealed annotation IDs differ"
)

print("[2/8] Locating hash-verified cache and metadata...", flush=True)

cache_path = find_verified_file(
    "covid_clean.parquet",
    audit_manifest["cache_sha256"]
)
metadata_path = find_verified_file(
    "metadata_manifest.csv.gz",
    audit_manifest["metadata_sha256"]
)

print(f"CACHE:    {cache_path}", flush=True)
print(f"METADATA: {metadata_path}", flush=True)

print("[3/8] Verifying gold tweets against immutable source cache...", flush=True)

cache = pd.read_parquet(cache_path).reset_index(drop=True)
require({"text", "label"}.issubset(cache.columns), "Cache requires text and label columns")

gold["cache_row"] = pd.to_numeric(gold["cache_row"], errors="raise").astype(np.int64)
require(
    gold["cache_row"].between(0, len(cache) - 1).all(),
    "Gold cache_row outside cache range"
)

source_text = cache.loc[gold["cache_row"], "text"].astype(str).to_numpy()
audit_text = gold["raw_tweet"].astype(str).to_numpy()
text_match = source_text == audit_text
require(
    bool(text_match.all()),
    f"Audit/source text mismatch on {int((~text_match).sum())} rows"
)

source_label_map = {0: "negative", 1: "neutral", 2: "positive"}
cache_labels = cache.loc[gold["cache_row"], "label"].map(source_label_map).astype(str).to_numpy()
stored_match = cache_labels == gold["stored_label"].astype(str).to_numpy()
require(
    bool(stored_match.all()),
    f"Audit/source stored-label mismatch on {int((~stored_match).sum())} rows"
)

print("[4/8] Creating permanent gold-exclusion manifests...", flush=True)

metadata = pd.read_csv(metadata_path, compression="infer")
require(
    {"cache_row", "period", "exclusion_reason"}.issubset(metadata.columns),
    "Metadata must contain cache_row, period and exclusion_reason"
)
require(metadata["cache_row"].is_unique, "Metadata cache_row is not unique")

metadata["cache_row"] = pd.to_numeric(metadata["cache_row"], errors="raise").astype(np.int64)
gold_rows = set(gold["cache_row"].tolist())

gold_out = gold[
    ["annotation_id", "cache_row", "period", "raw_tweet",
     "stored_label", "human_gold_label"]
].copy()
gold_out = gold_out.sort_values("cache_row").reset_index(drop=True)

metadata_out = metadata.copy()
metadata_out["human_gold_row"] = metadata_out["cache_row"].isin(gold_rows)
metadata_out["eligible_for_future_silver_training"] = (
    metadata_out["exclusion_reason"].isna()
    & ~metadata_out["human_gold_row"]
)

eligible = metadata_out.loc[
    metadata_out["eligible_for_future_silver_training"],
    ["cache_row", "period"]
].copy().sort_values("cache_row")

require(
    not set(eligible["cache_row"]).intersection(gold_rows),
    "Gold rows leaked into eligible silver pool"
)
require(len(eligible) > 0, "No eligible silver rows remain")

print("[5/8] Computing human-versus-stored-label evidence...", flush=True)

order = ["negative", "neutral", "positive"]
conf = pd.crosstab(
    pd.Categorical(gold_out["human_gold_label"], categories=order),
    pd.Categorical(gold_out["stored_label"], categories=order),
    dropna=False
)

agreement_fraction = float(
    (gold_out["human_gold_label"] == gold_out["stored_label"]).mean()
)
human_dist = gold_out["human_gold_label"].value_counts().reindex(order, fill_value=0)
stored_dist = gold_out["stored_label"].value_counts().reindex(order, fill_value=0)

print("[6/8] Writing immutable protocol package...", flush=True)

require(not OUT.exists(), f"Refusing to overwrite existing output: {OUT}")
OUT.mkdir(parents=True)

gold_out.to_csv(OUT / "human_gold_locked_2160.csv", index=False, encoding="utf-8")
eligible.to_csv(OUT / "eligible_silver_rows_excluding_gold.csv.gz",
                index=False, compression="gzip", encoding="utf-8")
metadata_out.to_csv(OUT / "metadata_with_human_gold_exclusion.csv.gz",
                    index=False, compression="gzip", encoding="utf-8")
conf.to_csv(OUT / "stored_vs_human_confusion.csv", encoding="utf-8")

audit_files = {
    "audit_manifest.json": manifest_path,
    "agreement_report.json": agreement_path,
    "audit_scored_rows.csv": scored_path,
    "sealed_reference_labels.csv": sealed_path,
}
audit_hashes = {name: sha256(path) for name, path in audit_files.items()}

protocol = {
    "status": "human_gold_benchmark_frozen",
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "gold_rows": int(len(gold_out)),
    "eligible_silver_rows": int(len(eligible)),
    "cache_rows_total": int(len(cache)),
    "source_cache": str(cache_path),
    "source_cache_sha256": sha256(cache_path),
    "source_metadata": str(metadata_path),
    "source_metadata_sha256": sha256(metadata_path),
    "human_gold_file": "human_gold_locked_2160.csv",
    "human_gold_sha256": sha256(OUT / "human_gold_locked_2160.csv"),
    "eligible_silver_rows_file": "eligible_silver_rows_excluding_gold.csv.gz",
    "eligible_silver_rows_sha256": sha256(
        OUT / "eligible_silver_rows_excluding_gold.csv.gz"
    ),
    "gold_exclusion_rule": (
        "Every cache_row in human_gold_locked_2160.csv is forbidden from "
        "future preprocessing fitting, vocabulary fitting, training, "
        "silver-validation selection, checkpoint selection, ensemble-weight "
        "selection, calibration, and model comparison selection."
    ),
    "evaluation_rule": (
        "The frozen human-gold set may be read only after all fresh "
        "model configurations and checkpoints have been selected using "
        "gold-excluded silver data."
    ),
    "annotation_evidence": {
        "complete_three_way_agreement": agreement["complete_three_way_agreement"],
        "fleiss_kappa": agreement["fleiss_kappa"],
        "krippendorff_alpha_nominal": agreement["krippendorff_alpha_nominal"],
        "pairwise_cohen_kappa": agreement["pairwise_cohen_kappa"],
        "adjudicated_rows": agreement["needs_adjudication"],
        "stored_vs_human_agreement": agreement_fraction,
        "stored_vs_human_confusion_rows_human_columns_stored": conf.values.tolist(),
        "human_label_distribution": {k: int(v) for k, v in human_dist.items()},
        "stored_label_distribution": {k: int(v) for k, v in stored_dist.items()}
    },
    "audit_input_sha256": audit_hashes,
    "training_started": False,
    "human_gold_test_evaluated": False
}
save_json(OUT / "FROZEN_HUMAN_GOLD_PROTOCOL.json", protocol)

(OUT / "DO_NOT_MODIFY.txt").write_text(
    "This directory freezes the human-gold benchmark for the next experimental "
    "cycle. Do not edit, resample, relabel, or use these rows for model "
    "selection. Preserve this directory and its hashes.\n",
    encoding="utf-8"
)

print("[7/8] Verifying exclusion integrity...", flush=True)

reloaded_gold = pd.read_csv(OUT / "human_gold_locked_2160.csv")
reloaded_eligible = pd.read_csv(
    OUT / "eligible_silver_rows_excluding_gold.csv.gz",
    compression="gzip"
)
require(
    not set(reloaded_gold["cache_row"]).intersection(
        set(reloaded_eligible["cache_row"])
    ),
    "Final exclusion-integrity check failed"
)

print("[8/8] Saving copy summary...", flush=True)

summary = {
    "status": "completed_human_gold_freeze",
    "output_directory": str(OUT),
    "training_started": False,
    "human_gold_test_evaluated": False,
    "gold_rows": int(len(gold_out)),
    "eligible_silver_rows": int(len(eligible)),
    "stored_vs_human_agreement_percent": round(agreement_fraction * 100, 4),
    "fleiss_kappa": agreement["fleiss_kappa"],
    "krippendorff_alpha_nominal": agreement["krippendorff_alpha_nominal"],
    "adjudicated_rows": agreement["needs_adjudication"],
    "protocol_manifest": str(OUT / "FROZEN_HUMAN_GOLD_PROTOCOL.json"),
    "next_action": (
        "Fresh model cycle: train and select only on the eligible silver pool; "
        "evaluate once on the frozen human-gold set."
    )
}
save_json(OUT / "COPY_SUMMARY.json", summary)
print("\n========== COPY SUMMARY START ==========")
print(json.dumps(summary, indent=2))
print("========== COPY SUMMARY END ==========")
