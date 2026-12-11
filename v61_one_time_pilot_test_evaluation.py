import csv, hashlib, json, re, sys, time
from pathlib import Path

ROOT = Path(__import__("os").environ.get("SENTIMENT_PROJECT_ROOT", Path(__file__).resolve().parent))
V56 = ROOT / "human_annotation_pilot_v56"
V59 = ROOT / "pretrained_human_pilot_v59"
V60 = V59 / "pilot_test_adjudication_v60"
OUT = V60 / "one_time_evaluation_v61"
PRETRAINED = ROOT / "pretrained_roberta_base_v20"
LABELS = ("negative", "neutral", "positive")
SEEDS = (42, 13, 2024)
MODELS = ("roberta_bilstm", "roberta_residual_hybrid")

def need(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def nk(s):
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())

def col(rows, candidates, label):
    need(bool(rows), f"Empty file while searching for {label}")
    by_norm = {nk(k): k for k in rows[0]}
    for c in candidates:
        if nk(c) in by_norm:
            return by_norm[nk(c)]
    raise RuntimeError(f"Cannot find {label}; columns={list(rows[0])}")

def canon_label(x):
    x = str(x or "").strip().lower()
    aliases = {
        "neg": "negative", "negative": "negative",
        "neu": "neutral", "neutral": "neutral",
        "pos": "positive", "positive": "positive",
        "unsure": "uncertain", "unclear": "uncertain",
        "cannot determine": "uncertain", "can't determine": "uncertain",
        "uncertain": "uncertain"
    }
    return aliases.get(x, x)

def metrics(y, p):
    import numpy as np
    q = p.argmax(axis=1)
    cm = np.zeros((3, 3), dtype=np.int64)
    np.add.at(cm, (y, q), 1)
    rec = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
    prec = np.diag(cm) / np.maximum(cm.sum(axis=0), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return {
        "accuracy": float(np.mean(y == q)),
        "macro_f1": float(f1.mean()),
        "macro_recall": float(rec.mean()),
        "confusion_matrix_rows_true_columns_predicted": cm.tolist(),
        "per_class_recall": {LABELS[i]: float(rec[i]) for i in range(3)}
    }

def load_frozen_labels():
    assignment_path = V56 / "keep_private" / "sealed_pilot_assignment.csv"
    status_path = V60 / "V60_PRETEST_ADJUDICATION_STATUS.json"
    freeze_path = V60 / "V60_FROZEN_CHECKPOINT_MANIFEST.json"
    direct_path = V60 / "pilot_test_direct_agreements_private.csv"
    adjud_path = V60 / "pilot_test_adjudication_needed.csv"
    for p in (assignment_path, status_path, freeze_path, direct_path, adjud_path):
        need(p.is_file(), f"Required file missing: {p}")

    status = json.loads(status_path.read_text(encoding="utf-8"))
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    need(status.get("status") == "pilot_test_adjudication_sheet_created_no_test_evaluation",
         "Unexpected V60 status file")
    need(status.get("test_metrics_computed") is False,
         "V60 indicates test metrics were already computed")

    assignment = read_csv(assignment_path)
    role_col = None
    for k in assignment[0]:
        if any("sealed" in str(r.get(k, "")).lower()
               and "test" in str(r.get(k, "")).lower() for r in assignment):
            role_col = k
            break
    need(role_col is not None, "Cannot identify sealed-test role in assignment file")
    aid_col = col(assignment, ["annotation_id", "tweet_id", "id"], "assignment ID")
    test_ids = {
        str(r[aid_col]).strip() for r in assignment
        if "sealed" in str(r.get(role_col, "")).lower()
        and "test" in str(r.get(role_col, "")).lower()
    }
    need(len(test_ids) == 201, f"Expected 201 test IDs, found {len(test_ids)}")

    direct = read_csv(direct_path)
    adjud = read_csv(adjud_path)
    did = col(direct, ["annotation_id", "tweet_id", "id"], "direct-agreement ID")
    dlabel = col(direct, ["frozen_human_label", "human_label", "label"], "direct label")
    dtext = col(direct, ["raw_tweet", "tweet_text", "text", "tweet"], "direct tweet text")
    aid = col(adjud, ["annotation_id", "tweet_id", "id"], "adjudication ID")
    alabel = col(adjud, ["adjudicated_label"], "adjudicated label")
    atext = col(adjud, ["raw_tweet", "tweet_text", "text", "tweet"], "adjudication tweet text")

    direct_map = {str(r[did]).strip(): r for r in direct}
    adjud_map = {str(r[aid]).strip(): r for r in adjud}
    need(len(direct_map) == 167, f"Expected 167 direct agreements, found {len(direct_map)}")
    need(len(adjud_map) == 34, f"Expected 34 adjudication rows, found {len(adjud_map)}")
    need(set(direct_map).isdisjoint(adjud_map), "IDs overlap between direct and adjudicated rows")
    need(set(direct_map) | set(adjud_map) == test_ids,
         "Direct-agreement and adjudication IDs do not exactly match the 201 test rows")

    final = {}
    for ann_id, r in direct_map.items():
        lab = canon_label(r[dlabel])
        need(lab in LABELS, f"Invalid direct label for {ann_id}: {lab}")
        final[ann_id] = {"annotation_id": ann_id, "raw_tweet": r[dtext], "label": lab}
    for ann_id, r in adjud_map.items():
        lab = canon_label(r[alabel])
        need(lab in LABELS, f"Adjudication incomplete/invalid for {ann_id}: {lab!r}")
        final[ann_id] = {"annotation_id": ann_id, "raw_tweet": r[atext], "label": lab}

    need(len(final) == 201, "Final human-label count is not 201")
    need(all(str(v["raw_tweet"]).strip() for v in final.values()), "Empty test tweet found")

    # Recheck the original annotator files against the pre-adjudication freeze record.
    returned = V56 / "returned"
    a_file = returned / "annotator_A_completed.csv"
    b_file = returned / "annotator_B_completed.csv"
    need(a_file.is_file() and b_file.is_file(), "Returned annotator files missing")
    need(sha(a_file) == status["annotator_A_sha256"], "Annotator A file changed after freeze")
    need(sha(b_file) == status["annotator_B_sha256"], "Annotator B file changed after freeze")

    final_path = OUT / "FROZEN_PILOT_TEST_HUMAN_LABELS.csv"
    OUT.mkdir(parents=True, exist_ok=True)
    ordered = [final[k] for k in sorted(final)]
    if final_path.exists():
        old = read_csv(final_path)
        old_map = {r["annotation_id"]: canon_label(r["human_label"]) for r in old}
        new_map = {r["annotation_id"]: r["label"] for r in ordered}
        need(old_map == new_map, "Existing frozen labels differ; refusing overwrite")
    else:
        with open(final_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["annotation_id", "raw_tweet", "human_label"])
            w.writeheader()
            for r in ordered:
                w.writerow({
                    "annotation_id": r["annotation_id"],
                    "raw_tweet": r["raw_tweet"],
                    "human_label": r["label"]
                })

    return ordered, freeze, final_path

def build_model(kind, torch, nn, encoder):
    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            self.lstm = nn.LSTM(768, 128, batch_first=True, bidirectional=True)
            if kind == "roberta_bilstm":
                self.classifier = nn.Sequential(nn.Dropout(.1), nn.Linear(256, 3))
            else:
                self.attn = nn.Linear(256, 1)
                self.global_project = nn.Sequential(nn.Linear(1024, 256), nn.GELU())
                self.convs = nn.ModuleList([nn.Conv1d(768, 64, k) for k in (2, 3, 5)])
                self.local_project = nn.Sequential(nn.Linear(192, 256), nn.GELU())
                self.gate = nn.Linear(512, 256)
                self.classifier = nn.Sequential(
                    nn.LayerNorm(256), nn.Dropout(.1),
                    nn.Linear(256, 192), nn.GELU(), nn.Dropout(.1), nn.Linear(192, 3)
                )

        def forward(self, input_ids, attention_mask):
            h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            lengths = attention_mask.sum(1).clamp(min=1)
            packed = nn.utils.rnn.pack_padded_sequence(
                h, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            packed_out, (states, _) = self.lstm(packed)
            if kind == "roberta_bilstm":
                return self.classifier(torch.cat([states[-2], states[-1]], dim=1))
            seq, _ = nn.utils.rnn.pad_packed_sequence(
                packed_out, batch_first=True, total_length=h.size(1)
            )
            scores = self.attn(seq).squeeze(-1).masked_fill(~attention_mask.bool(), -1e4)
            attention = (torch.softmax(scores, dim=1).unsqueeze(-1) * seq).sum(1)
            mean = (h * attention_mask.unsqueeze(-1)).sum(1) / lengths.unsqueeze(-1)
            global_feature = self.global_project(torch.cat([attention, mean], dim=1))
            x = (h * attention_mask.unsqueeze(-1)).transpose(1, 2)
            pooled = []
            for k, conv in zip((2, 3, 5), self.convs):
                features = torch.nn.functional.gelu(conv(x))
                valid = (
                    torch.arange(features.size(-1), device=h.device)[None, :] + k
                    <= lengths[:, None]
                )
                valid[:, 0] = True
                features = features.masked_fill(~valid[:, None, :], -1e4)
                pooled.append(features.max(dim=-1).values)
            local = self.local_project(torch.cat(pooled, dim=1))
            gate = torch.sigmoid(self.gate(torch.cat([global_feature, local], dim=1)))
            fused = global_feature + gate * local
            return self.classifier(fused)
    return Head()

def main():
    import numpy as np
    import torch
    from torch import nn
    from transformers import AutoModel, AutoTokenizer

    print("[1/6] Verifying completed adjudication and frozen V59 checkpoints...", flush=True)
    rows, freeze, labels_path = load_frozen_labels()
    need(len(freeze["checkpoints"]) == 6, "Expected six frozen checkpoints")
    checkpoint_by_key = {}
    for c in freeze["checkpoints"]:
        ckpt = Path(c["checkpoint"])
        need(ckpt.is_file() and sha(ckpt) == c["checkpoint_sha256"],
             f"Frozen checkpoint missing/changed: {ckpt}")
        checkpoint_by_key[(c["model"], int(c["seed"]))] = ckpt
    need(len(checkpoint_by_key) == 6, "Duplicate or missing frozen checkpoint entries")

    print("[2/6] Checking GPU and loading the local tokenizer...", flush=True)
    need(torch.cuda.is_available() and torch.cuda.device_count() == 1,
         "Use CUDA_VISIBLE_DEVICES=1 so exactly one GPU is visible")
    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(str(PRETRAINED), local_files_only=True, use_fast=True)
    texts = [r["raw_tweet"] for r in rows]
    y = np.array([LABELS.index(r["label"]) for r in rows], dtype=np.int64)
    enc = tokenizer(
        texts, max_length=128, truncation=True, padding="max_length",
        return_tensors="pt"
    )
    ids = np.array([r["annotation_id"] for r in rows], dtype="U64")
    pred_by_key = {}

    print("[3/6] Running inference with the six frozen checkpoints...", flush=True)
    for kind in MODELS:
        for seed in SEEDS:
            ckpt = checkpoint_by_key[(kind, seed)]
            encoder = AutoModel.from_pretrained(str(PRETRAINED), local_files_only=True)
            model = build_model(kind, torch, nn, encoder).to(device)
            state = torch.load(ckpt, map_location=device, weights_only=True)
            model.load_state_dict(state, strict=True)
            model.eval()
            probs = []
            with torch.no_grad():
                for start in range(0, len(rows), 32):
                    batch = {
                        k: v[start:start+32].to(device)
                        for k, v in enc.items()
                        if k in ("input_ids", "attention_mask")
                    }
                    probs.append(torch.softmax(model(**batch), dim=1).cpu().numpy())
            p = np.concatenate(probs, axis=0)
            need(p.shape == (201, 3), f"Unexpected probability shape: {kind}/{seed}")
            pred_by_key[(kind, seed)] = p
            m = metrics(y, p)
            print(
                f"  {kind} seed={seed}: acc={m['accuracy']:.4f}, "
                f"macro-F1={m['macro_f1']:.4f}, macro-recall={m['macro_recall']:.4f}",
                flush=True
            )
            np.savez_compressed(
                OUT / f"test_predictions_{kind}_seed{seed}.npz",
                annotation_id=ids, y_true=y, probabilities=p.astype("float32")
            )
            del model, encoder
            torch.cuda.empty_cache()

    print("[4/6] Computing per-seed and across-seed metrics...", flush=True)
    results = {}
    for kind in MODELS:
        per_seed = []
        for seed in SEEDS:
            p = pred_by_key[(kind, seed)]
            per_seed.append({"seed": seed, **metrics(y, p)})
        results[kind] = {
            "per_seed": per_seed,
            "mean_accuracy": float(np.mean([x["accuracy"] for x in per_seed])),
            "mean_macro_f1": float(np.mean([x["macro_f1"] for x in per_seed])),
            "mean_macro_recall": float(np.mean([x["macro_recall"] for x in per_seed]))
        }

    print("[5/6] Paired bootstrap for hybrid minus BiLSTM head...", flush=True)
    rng = np.random.default_rng(61061)
    B = 5000
    boot = {m: [] for m in ("accuracy", "macro_f1", "macro_recall")}
    observed = {}
    for metric_name in boot:
        diffs = []
        for seed in SEEDS:
            mh = metrics(y, pred_by_key[("roberta_residual_hybrid", seed)])[metric_name]
            mb = metrics(y, pred_by_key[("roberta_bilstm", seed)])[metric_name]
            diffs.append(mh - mb)
        observed[metric_name] = float(np.mean(diffs))
    for _ in range(B):
        ix = rng.integers(0, len(y), size=len(y))
        yb = y[ix]
        for metric_name in boot:
            d = []
            for seed in SEEDS:
                mh = metrics(
                    yb, pred_by_key[("roberta_residual_hybrid", seed)][ix]
                )[metric_name]
                mb = metrics(
                    yb, pred_by_key[("roberta_bilstm", seed)][ix]
                )[metric_name]
                d.append(mh - mb)
            boot[metric_name].append(float(np.mean(d)))
    paired = {}
    for metric_name, vals in boot.items():
        lo, hi = np.percentile(vals, [2.5, 97.5])
        paired[metric_name] = {
            "hybrid_minus_bilstm_difference_percentage_points": observed[metric_name] * 100,
            "paired_row_bootstrap_95_interval_percentage_points": [float(lo*100), float(hi*100)],
            "interval_includes_zero": bool(lo <= 0 <= hi)
        }

    print("[6/6] Saving one-time test report...", flush=True)
    report = {
        "status": "completed_one_time_human_pilot_test_evaluation",
        "rows": len(rows),
        "class_counts": {LABELS[i]: int((y == i).sum()) for i in range(3)},
        "human_label_file_sha256": sha(labels_path),
        "frozen_checkpoint_manifest_sha256": sha(V60 / "V60_FROZEN_CHECKPOINT_MANIFEST.json"),
        "models": results,
        "paired_hybrid_minus_bilstm": paired,
        "bootstrap": {
            "replicates": B,
            "seed": 61061,
            "method": "paired row percentile bootstrap; mean per-seed metric difference",
            "seed_sampling": "fixed; three trained seeds are not resampled"
        },
        "test_predictions_read_before_this_run": False,
        "training_or_checkpoint_selection_during_this_run": False,
        "interpretation_limits": [
            "This is a small pilot test stratified through stored-label strata, not a population-representative estimate.",
            "Confidence intervals are conditional on the fixed checkpoints and this pilot sample.",
            "Results do not establish superiority on the full dataset or external datasets."
        ]
    }
    report_path = OUT / "V61_ONE_TIME_PILOT_TEST_RESULTS.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("========== COPY SUMMARY START ==========")
    print(json.dumps(report, indent=2))
    print("========== COPY SUMMARY END ==========")

if __name__ == "__main__":
    main()
