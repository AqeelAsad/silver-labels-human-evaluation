#!/usr/bin/env python3
"""Train matched V50 model heads on 1,599 human-labeled rows; validation only."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__import__("os").environ.get("SENTIMENT_PROJECT_ROOT", Path(__file__).resolve().parent))
V50_PATH = ROOT / "v50_pretrained_hybrid_validation.py"
PILOT = ROOT / "human_annotation_pilot_v56"
FROZEN = PILOT / "frozen_train_v58"
HUMAN = ROOT / "human_training_package_v46/final_human_labels_v48"
PREVIOUS = ROOT / "pretrained_hybrid_validation_v50"
PRETRAINED = ROOT / "pretrained_roberta_base_v20"
OUT = ROOT / "pretrained_human_pilot_v59"

SEEDS = (42, 13, 2024)
MODELS = ("roberta_bilstm", "roberta_residual_hybrid")
LABELS = ("negative", "neutral", "positive")


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def norm(text):
    return " ".join(str(text).casefold().split())


def load_v50():
    need(V50_PATH.is_file(), f"Missing V50 source: {V50_PATH}")
    spec = importlib.util.spec_from_file_location("v50_source_for_v59", V50_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_data():
    frozen_manifest_path = FROZEN / "FROZEN_PILOT_TRAIN_MANIFEST.json"
    need(frozen_manifest_path.is_file(), f"Missing {frozen_manifest_path}")
    frozen_manifest = json.loads(frozen_manifest_path.read_text(encoding="utf-8"))
    need(frozen_manifest["status"] == "pilot_train_labels_frozen",
         "V58 labels are not frozen")
    need(frozen_manifest["pilot_train_rows"] == 399
         and frozen_manifest["combined_human_train_rows"] == 1599,
         "Unexpected V58 row counts")
    need(frozen_manifest["test_labels_evaluated_or_summarized"] is False,
         "V58 manifest indicates test access")

    train_path = FROZEN / "combined_human_train_1599.csv"
    pilot_path = FROZEN / "frozen_pilot_train_labels.csv"
    need(train_path.is_file() and pilot_path.is_file(), "V58 output file missing")
    train = read_rows(train_path)
    pilot = read_rows(pilot_path)
    need(len(train) == 1599 and len(pilot) == 399, "V58 file row count mismatch")
    need(all(r["human_label"] in LABELS for r in train + pilot),
         "Invalid human label in V58 files")
    need(len({r["annotation_id"] for r in train}) == 1599,
         "Duplicate annotation IDs in combined training set")
    need(len({r["text_group"] for r in train}) == 1599,
         "Duplicate text groups in combined training set")

    val_manifest_path = HUMAN / "FROZEN_HUMAN_TRAIN_VAL_MANIFEST.json"
    need(val_manifest_path.is_file(), f"Missing {val_manifest_path}")
    val_manifest = json.loads(val_manifest_path.read_text(encoding="utf-8"))
    val_path = HUMAN / "human_validation.csv"
    need(sha(val_path) == val_manifest["output_hashes"][val_path.name],
         "V48 validation hash mismatch")
    val = read_rows(val_path)
    need(len(val) == 300 and all(r["human_label"] in LABELS for r in val),
         "V48 validation file integrity failure")

    train_rows = {r["cache_row"] for r in train}
    train_groups = {r["text_group"] for r in train}
    train_texts = {norm(r["raw_tweet"]) for r in train}
    val_rows = {r["cache_row"] for r in val}
    val_groups = {r["text_group"] for r in val}
    val_texts = {norm(r["raw_tweet"]) for r in val}
    need(not train_rows & val_rows, "Train/validation row overlap")
    need(not train_groups & val_groups, "Train/validation text-group overlap")
    need(not train_texts & val_texts, "Train/validation normalized-text overlap")
    need(sum(r["source"] == "new_blinded_pilot" for r in train) == 399,
         "Combined training set does not contain exactly 399 pilot rows")
    return train, val, frozen_manifest, val_manifest


def load_old_results(v50):
    summary_path = PREVIOUS / "SUMMARY.json"
    lock_path = PREVIOUS / "LOCKED_CONFIG.json"
    need(summary_path.is_file() and lock_path.is_file(),
         "Completed V50 results/lock are required for the old-versus-expanded comparison")
    old_lock = json.loads(lock_path.read_text(encoding="utf-8"))
    old_val_hash = old_lock.get("data_hashes", {}).get("human_validation.csv")
    val_path = HUMAN / "human_validation.csv"
    need(old_val_hash == sha(val_path),
         "V50 validation set differs from the current frozen V48 validation")
    old_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    need(old_summary.get("status") == "completed_pretrained_head_validation",
         "V50 previous run is not complete")
    return old_summary


def main():
    print("[1/6] Verifying frozen V58 training labels and V48 validation...", flush=True)
    train, val, frozen_manifest, val_manifest = load_data()
    old_summary = load_old_results(None)

    print("[2/6] Loading model code and locking this training cycle...", flush=True)
    v50 = load_v50()
    need(PRETRAINED.joinpath("model.safetensors").is_file(),
         "Local pretrained model weights are missing")
    need(PRETRAINED.joinpath("tokenizer.json").is_file(),
         "Local tokenizer file is missing")

    OUT.mkdir(parents=True, exist_ok=True)
    train_path = FROZEN / "combined_human_train_1599.csv"
    val_path = HUMAN / "human_validation.csv"
    config = {
        "train_rows": len(train),
        "validation_rows": len(val),
        "train_sha256": sha(train_path),
        "pilot_labels_sha256": sha(FROZEN / "frozen_pilot_train_labels.csv"),
        "validation_sha256": sha(val_path),
        "v50_source_sha256": sha(V50_PATH),
        "pretrained_weights_sha256": sha(PRETRAINED / "model.safetensors"),
        "tokenizer_sha256": sha(PRETRAINED / "tokenizer.json"),
        "seeds": list(SEEDS),
        "models": list(MODELS),
        "selection": "V48 human validation macro-F1",
        "test_read": False,
        "configuration": v50.CFG,
    }
    lock_path = OUT / "LOCKED_CONFIG.json"
    if lock_path.exists():
        need(json.loads(lock_path.read_text(encoding="utf-8")) == config,
             "V59 lock/configuration mismatch")
    else:
        lock_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    print("[3/6] Initializing tokenizer...", flush=True)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        str(PRETRAINED), local_files_only=True, use_fast=True
    )

    print("[4/6] Training/resuming 3 seeds x 2 matched model heads...", flush=True)
    v50.OUT = OUT
    for model_name in MODELS:
        for seed in SEEDS:
            run = OUT / f"{model_name}_seed{seed}"
            result_path = run / "result.json"
            if result_path.is_file():
                saved = json.loads(result_path.read_text(encoding="utf-8"))
                checkpoint = run / "best.pt"
                prediction_file = run / "validation_predictions.npz"
                need(checkpoint.is_file() and prediction_file.is_file(),
                     f"Incomplete saved run: {run}")
                need(sha(checkpoint) == saved["checkpoint_sha256"],
                     f"Checkpoint hash mismatch: {checkpoint}")
                print("RESUME PASS", model_name, seed, flush=True)
                continue
            print("RUN START", model_name, seed, flush=True)
            v50.train_one(model_name, seed, train, val, tokenizer)

    print("[5/6] Comparing expanded-data runs with the completed 1,200-row V50 runs...", flush=True)
    new_results = {}
    deltas = {}
    for model_name in MODELS:
        new_runs = []
        old_runs = []
        for seed in SEEDS:
            new_dir = OUT / f"{model_name}_seed{seed}"
            old_dir = PREVIOUS / f"{model_name}_seed{seed}"
            new_result = json.loads((new_dir / "result.json").read_text(encoding="utf-8"))
            old_result = json.loads((old_dir / "result.json").read_text(encoding="utf-8"))
            need(sha(new_dir / "best.pt") == new_result["checkpoint_sha256"],
                 f"New checkpoint hash mismatch: {new_dir}")
            need(sha(old_dir / "best.pt") == old_result["checkpoint_sha256"],
                 f"V50 checkpoint hash mismatch: {old_dir}")
            for folder in (new_dir, old_dir):
                need((folder / "validation_predictions.npz").is_file(),
                     f"Missing validation predictions in {folder}")
            new_runs.append(new_result)
            old_runs.append(old_result)

        metrics = ("accuracy", "macro_f1", "macro_recall")
        new_mean = {
            metric: float(np.mean([r["validation"][metric] for r in new_runs]))
            for metric in metrics
        }
        old_mean = {
            metric: float(np.mean([r["validation"][metric] for r in old_runs]))
            for metric in metrics
        }
        new_results[model_name] = {
            "parameters": new_runs[0]["parameters"],
            "per_seed": new_runs,
            "mean": new_mean,
        }
        deltas[model_name] = {
            metric: float(100 * (new_mean[metric] - old_mean[metric]))
            for metric in metrics
        }

    summary = {
        "status": "completed_expanded_human_train_validation_only",
        "training_rows": len(train),
        "validation_rows": len(val),
        "models": new_results,
        "expanded_1599_minus_original_1200_validation_difference_pp": deltas,
        "gold_test_evaluated": False,
        "pilot_sealed_test_read": False,
        "interpretation_limit": (
            "Exploratory: validation was used in prior experiments and for checkpoint selection. "
            "These results do not establish independent-test performance or model superiority."
        ),
    }
    (OUT / "SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("[6/6] Complete.")
    print("========== COPY SUMMARY START ==========")
    print(json.dumps(summary, indent=2))
    print("========== COPY SUMMARY END ==========")


if __name__ == "__main__":
    main()
