# From Silver Labels to Human-Grounded Evaluation

Code accompanying the manuscript **"From Silver Labels to Human-Grounded Evaluation: A Provenance-Aware Study of Twitter Sentiment Classification"**.

The study separates four evidence targets that are often merged into one score:

1. agreement with the archived, score-derived **stored source (silver) labels**;
2. agreement between stored labels and **adjudicated human labels** (blinded 2,160-tweet audit);
3. **exploratory** performance on reviewed human-labeled development data; and
4. **one-time** performance on a locked 201-tweet human-labeled pilot test.

## What is (and is not) in this repository

This repository contains the **scripts** behind the reported results. It does **not** contain tweet text, the archived source CSV files, human annotation sheets, trained checkpoints, or prediction arrays. Twitter content is subject to the platform's terms and to privacy restrictions; see the manuscript's *Data and Materials Availability* statement. Research materials can be requested from the corresponding author, subject to those restrictions.

The scripts were run inside one project directory that held the data and every intermediate output. Paths are resolved from the environment variable `SENTIMENT_PROJECT_ROOT` (default: the folder containing the script). Apart from replacing machine-specific absolute paths with this variable, the scripts are unchanged from the archived versions.

`sentiment_accuracy_v8/train_neural.py` is byte-identical to the archived training source listed in Supplementary Section S2 (SHA-256 `04ee7bb483fe056093f87c69edbaa484046191ab05ac5c8e80bba0312c9f29e2`).

## Map from manuscript to scripts

| Manuscript element | Script(s) |
|---|---|
| Stored-label provenance (Eq. 1, Fig. 1A) | `label_validity_audit_v40/run_source_provenance_audit.py` |
| Text-group-disjoint and temporal-group-disjoint splits (Sec. III-A, IV-A, Table II) | `sentiment_prepare_v3/prepare_revision_v3.py`, `sentiment_prepare_v3/test_checks.py` |
| From-scratch residual-gated Transformer-BiLSTM and Transformer components (Sec. VI-A) | `sentiment_accuracy_v8/train_neural.py`, `sentiment_accuracy_v8/run_accuracy_v8.sh`, `sentiment_accuracy_v8/smoke_test.py` |
| Frozen ensemble and held-out source-label test (Fig. 3, Fig. 5, Supplementary S2, Fig. S1) | `sentiment_ensemble_v9/ensemble_predictions.py`, `sentiment_final_test_v13_4xtv92am/inference_worker.py` |
| External transfer to COVIDSenti and TweetEval (Sec. VII-E, Fig. S2) | `sentiment_external_v15_fixed_z22_9eky/cleaner_snapshot.py`, `sentiment_external_v15_fixed_z22_9eky/inference_worker_fixed.py` |
| Blinded 2,160-tweet human-label audit (Sec. V, Tables III-IV, Fig. 2) | `label_validity_audit_v40/create_human_audit_package.py`, `label_validity_audit_v40/score_human_audit.py` |
| Freezing the audit set and the gold-excluded silver cycle | `v41_freeze_human_gold_protocol.py`, `v43_master_gold_excluded.py`, `gold_excluded_cycle_v41/model_source_v42_ablations.py` |
| Human-labeled development data (1,200 + 300 tweets) | `v46_prepare_human_training.py`, `v47_validate_human_annotations.py`, `v48_freeze_human_training_labels.py` |
| RoBERTa heads and ablations on reviewed validation (Tables V-VI) | `v49_human_validation.py`, `v50_pretrained_hybrid_validation.py`, `v51_pretrained_head_ablations.py` |
| Pilot creation and expanded 1,599-tweet training (Table VII) | `v56_create_human_pilot.py`, `v57_score_pilot_train.py`, `v58_freeze_pilot_train_labels.py`, `v59_expanded_human_train.py` |
| Locked 201-tweet pilot test and paired bootstrap (Tables VIII-IX, Supplementary S3) | `v60_freeze_and_prepare_pilot_test.py`, `v61_one_time_pilot_test_evaluation.py` |
| Redrawn Figures 1, 3 and 6 | `figures/redraw_figures_1_3_6.py` |

`v52_filtered_pseudo_human_validation.py` is an exploratory step that is not reported in the manuscript. It is included only because `v56_create_human_pilot.py` reads its output to exclude those rows from the pilot sample.

## Environment

See `requirements.txt`. The RoBERTa experiments load `roberta-base` from a local copy (`local_files_only=True`). `v49_human_validation.py` can run its TensorFlow and PyTorch workers in separate Python environments, set with `TF_PYTHON` and `TORCH_PYTHON` (default: the current interpreter).

## License

The code is released under the license in `LICENSE`. The license does not cover any Twitter data or annotations.
