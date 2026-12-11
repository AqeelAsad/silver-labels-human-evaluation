import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__import__("os").environ.get("SENTIMENT_PROJECT_ROOT", Path(__file__).resolve().parent))
V56 = ROOT / "human_annotation_pilot_v56"
V59 = ROOT / "pretrained_human_pilot_v59"
RETURNED = V56 / "returned"
OUT = V59 / "pilot_test_adjudication_v60"

def fail(msg):
    raise RuntimeError(msg)

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def norm_key(s):
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())

def find_col(rows, candidates, description):
    if not rows:
        fail(f"No rows in file while looking for {description}.")
    keys = list(rows[0].keys())
    normalized = {norm_key(k): k for k in keys}
    for c in candidates:
        if norm_key(c) in normalized:
            return normalized[norm_key(c)]
    fail(f"Could not identify {description}. Available columns: {keys}")

def find_assignment_role_col(rows):
    keys = list(rows[0].keys())
    for key in keys:
        vals = {str(r.get(key, "")).strip().lower() for r in rows}
        if any("sealed" in v and "test" in v for v in vals):
            return key
    fail(f"Could not find sealed-test role column in assignment file. Columns: {keys}")

def is_test_role(value):
    v = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    return ("sealed" in v and "test" in v) or v in {
        "test", "pilot_test", "sealed_pilot_test"
    }

def label_col(rows):
    candidates = [
        "sentiment_label", "annotated_label", "human_label",
        "label", "sentiment", "class", "gold_label"
    ]
    return find_col(rows, candidates, "annotation label")

def clean_label(value):
    v = str(value or "").strip().lower()
    aliases = {
        "negative": "negative", "neg": "negative",
        "neutral": "neutral", "neu": "neutral",
        "positive": "positive", "pos": "positive",
        "uncertain": "uncertain", "unsure": "uncertain",
        "cannot determine": "uncertain", "can't determine": "uncertain",
        "unclear": "uncertain"
    }
    return aliases.get(v, v)

def main():
    print("[1/6] Checking V59 results and pilot annotation files...", flush=True)
    required = [
        V59 / "LOCKED_CONFIG.json",
        V59 / "SUMMARY.json",
        RETURNED / "annotator_A_completed.csv",
        RETURNED / "annotator_B_completed.csv",
        V56 / "keep_private" / "sealed_pilot_assignment.csv",
    ]
    for p in required:
        if not p.is_file():
            fail(f"Required file missing: {p}")

    lock_path = V59 / "LOCKED_CONFIG.json"
    config = json.loads(lock_path.read_text(encoding="utf-8"))
    summary = json.loads((V59 / "SUMMARY.json").read_text(encoding="utf-8"))

    print("[2/6] Hashing and freezing all six V59 checkpoints...", flush=True)
    model_names = ["roberta_bilstm", "roberta_residual_hybrid"]
    seeds = [42, 13, 2024]
    checkpoints = []
    for model in model_names:
        for seed in seeds:
            folder = V59 / f"{model}_seed{seed}"
            ckpt = folder / "best.pt"
            result = folder / "result.json"
            preds = folder / "validation_predictions.npz"
            for p in (ckpt, result, preds):
                if not p.is_file():
                    fail(f"V59 run artifact missing: {p}")
            checkpoints.append({
                "model": model,
                "seed": seed,
                "checkpoint": str(ckpt),
                "checkpoint_sha256": sha256(ckpt),
                "result_json_sha256": sha256(result),
                "validation_predictions_sha256": sha256(preds),
            })

    freeze = {
        "status": "v59_checkpoints_frozen_before_pilot_test_adjudication",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "v59_directory": str(V59),
        "locked_config_sha256": sha256(lock_path),
        "summary_sha256": sha256(V59 / "SUMMARY.json"),
        "checkpoints": checkpoints,
        "test_predictions_read": False,
        "test_metrics_computed": False,
    }

    OUT.mkdir(parents=True, exist_ok=True)
    freeze_path = OUT / "V60_FROZEN_CHECKPOINT_MANIFEST.json"
    freeze_path.write_text(json.dumps(freeze, indent=2), encoding="utf-8")
    print(f"  Freeze manifest saved: {freeze_path}", flush=True)

    print("[3/6] Selecting the sealed 201-row pilot test assignment...", flush=True)
    assignment_path = V56 / "keep_private" / "sealed_pilot_assignment.csv"
    assignment = read_csv(assignment_path)
    role_col = find_assignment_role_col(assignment)
    id_col = find_col(
        assignment,
        ["annotation_id", "tweet_id", "id"],
        "annotation ID in private assignment"
    )
    test_ids = {
        str(r[id_col]).strip()
        for r in assignment
        if is_test_role(r.get(role_col, ""))
    }
    if len(test_ids) != 201:
        fail(f"Expected 201 sealed pilot-test IDs; found {len(test_ids)}.")
    print("  Sealed test IDs found: 201", flush=True)

    print("[4/6] Matching A/B annotations without loading sealed gold labels...", flush=True)
    a_path = RETURNED / "annotator_A_completed.csv"
    b_path = RETURNED / "annotator_B_completed.csv"
    A, B = read_csv(a_path), read_csv(b_path)

    aid_a = find_col(A, ["annotation_id", "tweet_id", "id"], "A annotation ID")
    aid_b = find_col(B, ["annotation_id", "tweet_id", "id"], "B annotation ID")
    lab_a, lab_b = label_col(A), label_col(B)

    a_map = {str(r[aid_a]).strip(): r for r in A}
    b_map = {str(r[aid_b]).strip(): r for r in B}
    if len(a_map) != len(A) or len(b_map) != len(B):
        fail("Duplicate annotation IDs found in returned annotation files.")
    if not test_ids.issubset(a_map) or not test_ids.issubset(b_map):
        fail("One or more sealed test IDs are missing from A/B returned files.")

    text_a = find_col(A, ["raw_tweet", "tweet_text", "text", "tweet"], "A tweet text")
    text_b = find_col(B, ["raw_tweet", "tweet_text", "text", "tweet"], "B tweet text")

    adjudication, direct = [], []
    for ann_id in sorted(test_ids):
        ra, rb = a_map[ann_id], b_map[ann_id]
        if str(ra[text_a]).strip() != str(rb[text_b]).strip():
            fail(f"Tweet text mismatch between annotators for ID {ann_id}.")
        la, lb = clean_label(ra[lab_a]), clean_label(rb[lab_b])
        base = {
            "annotation_id": ann_id,
            "raw_tweet": str(ra[text_a]).strip(),
            "annotator_A_label": la,
            "annotator_B_label": lb,
        }
        if la == lb and la in {"negative", "neutral", "positive"}:
            direct.append({**base, "frozen_human_label": la})
        else:
            adjudication.append({
                **base,
                "adjudicated_label": "",
                "adjudicator_note_optional": ""
            })

    print("[5/6] Writing blinded adjudication sheet and audit metadata...", flush=True)
    adjud_path = OUT / "pilot_test_adjudication_needed.csv"
    fields = [
        "annotation_id", "raw_tweet", "annotator_A_label",
        "annotator_B_label", "adjudicated_label", "adjudicator_note_optional"
    ]
    with open(adjud_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(adjudication)

    direct_path = OUT / "pilot_test_direct_agreements_private.csv"
    with open(direct_path, "w", newline="", encoding="utf-8-sig") as f:
        fields_direct = [
            "annotation_id", "raw_tweet", "annotator_A_label",
            "annotator_B_label", "frozen_human_label"
        ]
        w = csv.DictWriter(f, fieldnames=fields_direct)
        w.writeheader()
        w.writerows(direct)

    meta = {
        "status": "pilot_test_adjudication_sheet_created_no_test_evaluation",
        "sealed_test_rows": len(test_ids),
        "direct_agreement_rows": len(direct),
        "rows_requiring_adjudication": len(adjudication),
        "freeze_manifest_sha256": sha256(freeze_path),
        "assignment_sha256": sha256(assignment_path),
        "annotator_A_sha256": sha256(a_path),
        "annotator_B_sha256": sha256(b_path),
        "adjudication_file": str(adjud_path),
        "direct_agreements_file": str(direct_path),
        "sealed_reference_labels_read": False,
        "model_test_predictions_read": False,
        "test_metrics_computed": False,
        "instruction": (
            "Have an independent adjudicator label each row in "
            "pilot_test_adjudication_needed.csv as negative, neutral, or positive. "
            "Do not alter the two annotator-label columns. Keep this file private."
        )
    }
    meta_path = OUT / "V60_PRETEST_ADJUDICATION_STATUS.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("[6/6] Complete. No model test predictions or sealed gold labels were read.", flush=True)
    print("========== COPY SUMMARY START ==========")
    print(json.dumps(meta, indent=2))
    print("========== COPY SUMMARY END ==========")

if __name__ == "__main__":
    main()
