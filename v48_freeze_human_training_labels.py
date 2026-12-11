#!/usr/bin/env python3
import hashlib
import json
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__import__("os").environ.get("SENTIMENT_PROJECT_ROOT", Path(__file__).resolve().parent))
PACKAGE = ROOT / 'human_training_package_v46'
REVIEW = PACKAGE / 'annotation_review_v47'
FREEZE = ROOT / 'gold_excluded_cycle_v41'
OUT = PACKAGE / 'final_human_labels_v48'
LABELS = {'negative', 'neutral', 'positive'}
PARTS = {'train': 1200, 'validation': 300}


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_csv(path):
    need(path.is_file(), f'Missing file: {path}')
    return pd.read_csv(
        path, dtype=str, keep_default_na=False, encoding='utf-8-sig'
    )


def save_json(path, obj):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def main():
    print('[1/6] Verifying V46 selection and V47 source hashes...',
          flush=True)
    package_summary = json.loads(
        (PACKAGE / 'PACKAGE_SUMMARY.json').read_text()
    )
    agreement = json.loads(
        (REVIEW / 'annotation_agreement_summary.json').read_text()
    )
    need(agreement['status']
         == 'annotation_agreement_scored_before_adjudication',
         'Unexpected V47 status')
    need(agreement['total_rows'] == 1500
         and agreement['total_disagreements'] == 144,
         'V47 totals differ from expected audit')

    sealed_path = PACKAGE / 'SEALED_selection_reference.csv'
    need(sha(sealed_path) == package_summary['sealed_selection_sha256'],
         'V46 sealed selection changed')
    sealed = read_csv(sealed_path)
    need(len(sealed) == 1500 and sealed.annotation_id.is_unique,
         'V46 sealed selection invalid')
    required_sealed = {
        'set', 'annotation_id', 'cache_row',
        'text_group', 'silver_label', 'raw_tweet'
    }
    need(required_sealed.issubset(sealed.columns),
         'V46 sealed selection missing columns')

    for part in PARTS:
        for annotator in ('A', 'B'):
            key = f'{annotator}_{part}'
            path = PACKAGE / 'returned' / (
                f'annotator_{annotator}_{part}.csv'
            )
            need(sha(path) == agreement['returned_file_sha256'][key],
                 f'Completed annotation source changed: {path}')

    print('[2/6] Checking 144 adjudication decisions...', flush=True)
    needed = read_csv(REVIEW / 'adjudication_needed.csv')
    completed_path = REVIEW / 'adjudication_completed.csv'
    completed = read_csv(completed_path)
    need(len(needed) == 144 and len(completed) == 144,
         'Adjudication row count must be 144')
    need(needed.annotation_id.is_unique
         and completed.annotation_id.is_unique,
         'Duplicate adjudication IDs')
    need(set(needed.annotation_id) == set(completed.annotation_id),
         'Adjudication IDs missing or added')

    # Compare every original field. Only these two fields may be filled.
    editable = {'adjudicated_label', 'adjudication_reason'}
    fixed = [c for c in needed.columns if c not in editable]
    need(set(needed.columns) == set(completed.columns),
         'Adjudication columns changed')
    reference = needed.set_index('annotation_id')
    decisions = completed.set_index('annotation_id').loc[
        needed.annotation_id
    ]
    for column in fixed:
        if column == 'annotation_id':
            continue
        bad = decisions[column].ne(reference[column])
        if bad.any():
            raise RuntimeError(
                f'Original {column} was changed; first ID: '
                f'{decisions.index[bad][0]}'
            )

    decided = decisions.adjudicated_label.str.strip().str.lower()
    reasons = decisions.adjudication_reason.str.strip()
    invalid = decided.index[~decided.isin(LABELS)].tolist()
    need(not invalid,
         f'Invalid/blank adjudicated labels: {invalid[:10]}')
    missing_reasons = reasons.index[reasons.eq('')].tolist()
    need(not missing_reasons,
         f'Missing adjudication reasons: {missing_reasons[:10]}')
    need(reference.adjudicated_label.eq('').all(),
         'Original adjudication sheet already contained decisions')

    print('[3/6] Joining agreements and adjudicated labels...',
          flush=True)
    agreed = read_csv(REVIEW / 'agreed_labels.csv')
    need(len(agreed) == 1356 and agreed.annotation_id.is_unique,
         'V47 agreement rows invalid')
    need(set(agreed.agreed_human_label) <= LABELS,
         'Invalid agreed label')
    need(not set(agreed.annotation_id) & set(completed.annotation_id),
         'Agreement/disagreement IDs overlap')

    final_map = dict(zip(
        agreed.annotation_id, agreed.agreed_human_label
    ))
    final_map.update(dict(zip(
        decisions.index.astype(str), decided
    )))
    need(len(final_map) == 1500
         and set(final_map) == set(sealed.annotation_id),
         'Final labels do not cover V46 selection exactly')
    sealed['human_label'] = sealed.annotation_id.map(final_map)
    need(sealed.human_label.notna().all()
         and set(sealed.human_label) <= LABELS,
         'Final human labels incomplete')

    print('[4/6] Checking train/validation and gold separation...',
          flush=True)
    need(sealed.cache_row.is_unique
         and sealed.annotation_id.is_unique,
         'Duplicated source rows or annotation IDs')
    need(sealed.groupby('text_group')['set'].nunique().max() == 1,
         'Text group crosses train/validation')
    for part, n in PARTS.items():
        need(int(sealed['set'].eq(part).sum()) == n,
             f'Wrong {part} size')

    frozen_manifest = json.loads(
        (FREEZE / 'FROZEN_HUMAN_GOLD_PROTOCOL.json').read_text()
    )
    gold_path = FREEZE / frozen_manifest['human_gold_file']
    need(sha(gold_path) == frozen_manifest['human_gold_sha256'],
         'V41 gold file changed')
    gold = pd.read_csv(
        gold_path, usecols=['cache_row', 'raw_tweet'],
        dtype={'cache_row': str}, keep_default_na=False
    )
    need(not set(sealed.cache_row) & set(gold.cache_row),
         'Source-row overlap with human gold')
    norm = lambda s: (
        s.astype(str).str.lower()
        .str.replace(r'\s+', ' ', regex=True).str.strip()
    )
    need(not set(norm(sealed.raw_tweet)) & set(norm(gold.raw_tweet)),
         'Exact normalized text overlap with human gold')
    need(not set(norm(sealed.loc[
        sealed['set'] == 'train', 'raw_tweet'
    ])) & set(norm(sealed.loc[
        sealed['set'] == 'validation', 'raw_tweet'
    ])), 'Train/validation normalized text overlap')

    print('[5/6] Writing frozen labeled datasets...', flush=True)
    need(not OUT.exists(),
         f'{OUT} already exists; refusing to overwrite a frozen package')
    OUT.mkdir(parents=True)
    columns = [
        'annotation_id', 'cache_row', 'text_group',
        'raw_tweet', 'human_label'
    ]
    output_hashes = {}
    class_counts = {}
    for part in PARTS:
        target = OUT / f'human_{part}.csv'
        subset = sealed.loc[sealed['set'].eq(part), columns]
        subset.to_csv(target, index=False, encoding='utf-8')
        output_hashes[target.name] = sha(target)
        class_counts[part] = {
            label: int(subset.human_label.eq(label).sum())
            for label in sorted(LABELS)
        }

    manifest = {
        'status': 'frozen_human_train_validation_labels',
        'rows': 1500,
        'train_rows': 1200,
        'validation_rows': 300,
        'adjudicated_disagreements': 144,
        'direct_agreements': 1356,
        'train_validation_text_groups_disjoint': True,
        'gold_source_rows_disjoint': True,
        'gold_normalized_text_disjoint': True,
        'human_gold_test_evaluated_during_this_run': False,
        'class_counts': class_counts,
        'source_hashes': {
            'v46_sealed_selection': sha(sealed_path),
            'v47_agreement_summary':
                sha(REVIEW / 'annotation_agreement_summary.json'),
            'v47_agreed_labels': sha(REVIEW / 'agreed_labels.csv'),
            'adjudication_needed':
                sha(REVIEW / 'adjudication_needed.csv'),
            'adjudication_completed': sha(completed_path),
            'v41_gold': sha(gold_path),
            **{
                f'annotator_{key}':
                    agreement['returned_file_sha256'][key]
                for key in sorted(agreement['returned_file_sha256'])
            }
        },
        'output_hashes': output_hashes,
        'scope': (
            'Human training and validation labels. The V41 human-gold '
            'set is excluded. Previous V43 gold results have already '
            'been observed, so later use of that set is exploratory.'
        )
    }
    save_json(OUT / 'FROZEN_HUMAN_TRAIN_VAL_MANIFEST.json', manifest)

    print('[6/6] Complete.', flush=True)
    print('========== COPY SUMMARY START ==========', flush=True)
    print(json.dumps({
        'status': manifest['status'],
        'output_directory': str(OUT),
        'train_rows': 1200,
        'validation_rows': 300,
        'direct_agreements': 1356,
        'adjudicated_disagreements': 144,
        'class_counts': class_counts,
        'output_hashes': output_hashes,
        'gold_source_rows_disjoint': True,
        'gold_normalized_text_disjoint': True,
        'training_started': False
    }, indent=2), flush=True)
    print('========== COPY SUMMARY END ==========', flush=True)


if __name__ == '__main__':
    main()
