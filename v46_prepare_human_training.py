#!/usr/bin/env python3
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__import__("os").environ.get("SENTIMENT_PROJECT_ROOT", Path(__file__).resolve().parent))
FREEZE = ROOT / 'gold_excluded_cycle_v41'
SPLITS = ROOT / 'sentiment_revision_v3_20261103_001917_948423'
OUT = ROOT / 'human_training_package_v46'
SEED = 20261126
QUOTAS = {'train': 400, 'validation': 100}  # Per stored/silver class
LABELS = ['negative', 'neutral', 'positive']


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def labels_as_names(series):
    s = series.astype(str).str.strip().str.lower()
    values = set(s.unique())
    if values <= {'-1', '0', '1'} and '-1' in values:
        mapping = {'-1': 'negative', '0': 'neutral', '1': 'positive'}
    else:
        mapping = {
            '0': 'negative', '1': 'neutral', '2': 'positive',
            'negative': 'negative', 'neutral': 'neutral',
            'positive': 'positive', 'neg': 'negative',
            'neu': 'neutral', 'pos': 'positive'
        }
    need(values <= set(mapping), f'Unknown labels: {values - set(mapping)}')
    return s.map(mapping)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print('[1/5] Checking frozen input hashes...', flush=True)
    manifest = json.loads(
        (FREEZE / 'FROZEN_HUMAN_GOLD_PROTOCOL.json').read_text()
    )
    cache_path = Path(manifest['source_cache'])
    gold_path = FREEZE / manifest['human_gold_file']
    eligible_path = FREEZE / manifest['eligible_silver_rows_file']
    for path, expected in [
        (cache_path, manifest['source_cache_sha256']),
        (gold_path, manifest['human_gold_sha256']),
        (eligible_path, manifest['eligible_silver_rows_sha256'])
    ]:
        need(path.is_file() and sha(path) == expected,
             f'Frozen file missing or changed: {path}')

    print('[2/5] Reading eligible rows and original training split...',
          flush=True)
    cache = pd.read_parquet(cache_path, columns=['text', 'label'])
    gold = pd.read_csv(gold_path, usecols=['cache_row'])
    eligible = pd.read_csv(eligible_path, usecols=['cache_row'])
    split_path = SPLITS / 'text_group_disjoint.csv.gz'
    split = pd.read_csv(
        split_path, usecols=['cache_row', 'split', 'text_group']
    )
    need(split.cache_row.is_unique, 'Duplicate split cache rows')
    need(gold.cache_row.is_unique, 'Duplicate gold cache rows')
    need(eligible.cache_row.is_unique, 'Duplicate eligible cache rows')

    candidates = split.loc[
        split['split'].astype(str).str.lower().eq('train') &
        split.cache_row.isin(eligible.cache_row)
    ].copy()
    candidates = candidates.loc[
        ~candidates.cache_row.isin(gold.cache_row)
    ].copy()
    need(len(candidates) > 1500, 'Not enough eligible training rows')
    idx = candidates.cache_row.to_numpy(int)
    need(np.all((idx >= 0) & (idx < len(cache))),
         'Invalid cache indices')
    candidates['raw_tweet'] = cache.text.iloc[idx].fillna('').astype(str).to_numpy()
    candidates['silver_label'] = labels_as_names(
        cache.label.iloc[idx].reset_index(drop=True)
    ).to_numpy()
    candidates = candidates[
        candidates.raw_tweet.str.strip().ne('')
    ].copy()

    # A normalized text may occur under more than one original group.
    # Keep exactly one occurrence and prevent train/validation overlap.
    candidates['normalized_text'] = (
        candidates.raw_tweet.str.lower()
        .str.replace(r'\s+', ' ', regex=True).str.strip()
    )
    candidates = candidates.drop_duplicates(
        'normalized_text', keep='first'
    ).reset_index(drop=True)

    print('[3/5] Sampling disjoint human training and validation sets...',
          flush=True)
    rng = np.random.default_rng(SEED)
    chosen_groups = set()
    chosen_texts = set()
    selected = []
    for part in ('validation', 'train'):
        for label in LABELS:
            pool = candidates[
                candidates.silver_label.eq(label) &
                ~candidates.text_group.isin(chosen_groups) &
                ~candidates.normalized_text.isin(chosen_texts)
            ]
            order = rng.permutation(len(pool))
            pick = []
            for j in order:
                row = pool.iloc[int(j)]
                if row.text_group in chosen_groups:
                    continue
                if row.normalized_text in chosen_texts:
                    continue
                pick.append(row)
                chosen_groups.add(row.text_group)
                chosen_texts.add(row.normalized_text)
                if len(pick) == QUOTAS[part]:
                    break
            need(len(pick) == QUOTAS[part],
                 f'Insufficient {part}/{label} candidates: {len(pick)}')
            for row in pick:
                selected.append({
                    'set': part,
                    'cache_row': int(row.cache_row),
                    'text_group': str(row.text_group),
                    'silver_label': label,
                    'raw_tweet': row.raw_tweet
                })
            print(f'  {part} / {label}: {len(pick)}', flush=True)

    sealed = pd.DataFrame(selected)
    need(len(sealed) == 1500 and sealed.cache_row.is_unique,
         'Unexpected selection size or duplicate rows')
    need(not set(sealed.cache_row) & set(gold.cache_row),
         'Gold leakage')
    need(sealed.groupby('text_group')['set'].nunique().max() == 1,
         'Train/validation text-group leakage')
    sealed['annotation_id'] = [
        f'V46-{i:04d}' for i in range(1, len(sealed) + 1)
    ]

    # Shuffle separately; annotator files contain neither silver labels
    # nor source cache indices.
    print('[4/5] Writing blinded annotation sheets...', flush=True)
    sealed_path = OUT / 'SEALED_selection_reference.csv'
    need(not sealed_path.exists(),
         'Package already exists; refusing to overwrite sealed selection')
    sealed.to_csv(sealed_path, index=False, encoding='utf-8')

    for part in ('train', 'validation'):
        subset = sealed.loc[
            sealed['set'].eq(part),
            ['annotation_id', 'raw_tweet']
        ].sample(frac=1, random_state=SEED + (0 if part == 'train' else 1))
        sheet = subset.rename(columns={'raw_tweet': 'tweet'}).copy()
        sheet['human_label'] = ''
        sheet['uncertain'] = ''
        sheet['notes'] = ''
        sheet.to_csv(
            OUT / f'annotate_{part}.csv',
            index=False, encoding='utf-8-sig'
        )

    instructions = """HUMAN ANNOTATION INSTRUCTIONS

Files: annotate_train.csv and annotate_validation.csv
Do not open or distribute SEALED_selection_reference.csv to annotators.
Do not use the old 2160-row human-gold set as training examples.

For each tweet, fill human_label with exactly one value:
negative, neutral, positive.

Judge the sentiment expressed by the tweet as written. Mark uncertain=1
when sarcasm, mixed sentiment, missing context, or unclear target makes the
decision difficult. Add a short note when useful. Do not infer labels from
file order, keywords alone, or model output.

These labels must be assigned by real people if the manuscript will claim
human annotation. Keep annotator identities/roles, annotation dates, guideline
version, and adjudication decisions in a private provenance log.

Return completed sheets without changing annotation_id or tweet.
A second independent annotator and adjudication of disagreements are
recommended before model training. Do not use the 2160 locked gold rows for
training, validation, or selecting a model.
"""
    (OUT / 'ANNOTATION_INSTRUCTIONS.txt').write_text(
        instructions, encoding='utf-8'
    )

    summary = {
        'status': 'human_training_annotation_package_ready',
        'output_directory': str(OUT),
        'train_rows': 1200,
        'validation_rows': 300,
        'per_silver_class': {
            'train': 400, 'validation': 100
        },
        'sampling_source': 'eligible V41 silver rows in original text-group training split',
        'selection_seed': SEED,
        'selected_gold_rows': 0,
        'train_validation_text_groups_disjoint': True,
        'annotation_completed': False,
        'human_gold_evaluated_during_this_run': False,
        'sealed_selection_sha256': sha(sealed_path),
        'annotator_files': [
            str(OUT / 'annotate_train.csv'),
            str(OUT / 'annotate_validation.csv')
        ]
    }
    (OUT / 'PACKAGE_SUMMARY.json').write_text(
        json.dumps(summary, indent=2), encoding='utf-8'
    )
    print('[5/5] Complete.', flush=True)
    print('========== COPY SUMMARY START ==========', flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print('========== COPY SUMMARY END ==========', flush=True)


if __name__ == '__main__':
    main()
