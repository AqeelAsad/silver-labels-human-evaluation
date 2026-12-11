#!/usr/bin/env python3
import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

ROOT = Path(__import__("os").environ.get("SENTIMENT_PROJECT_ROOT", Path(__file__).resolve().parent))
PACKAGE = ROOT / 'human_training_package_v46'
RETURNED = PACKAGE / 'returned'
OUT = PACKAGE / 'annotation_review_v47'
LABELS = ['negative', 'neutral', 'positive']
PARTS = {'train': 1200, 'validation': 300}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_sheet(path, original, part, annotator):
    require(path.is_file(), f'Missing file: {path}')
    df = pd.read_csv(path, dtype=str, keep_default_na=False,
                     encoding='utf-8-sig')
    require({'annotation_id', 'tweet', 'human_label', 'uncertain',
             'notes'}.issubset(df.columns),
            f'Missing required columns: {path.name}')
    require(len(df) == len(original),
            f'Wrong row count in {path.name}: {len(df)}')
    require(df.annotation_id.is_unique,
            f'Duplicate annotation_id in {path.name}')
    require(set(df.annotation_id) == set(original.annotation_id),
            f'IDs changed or missing in {path.name}')

    aligned = df.set_index('annotation_id').loc[
        original.annotation_id
    ].reset_index()
    require(aligned.annotation_id.tolist()
            == original.annotation_id.tolist(),
            f'ID alignment failed: {path.name}')
    require(aligned.tweet.tolist() == original.tweet.tolist(),
            f'Tweet text changed in {path.name}')

    aligned['human_label'] = (
        aligned.human_label.str.strip().str.lower()
    )
    bad = aligned.loc[
        ~aligned.human_label.isin(LABELS), 'annotation_id'
    ].tolist()
    require(not bad,
            f'{path.name}: invalid or blank labels at IDs {bad[:15]}'
            f' (total {len(bad)})')

    aligned['uncertain'] = aligned.uncertain.str.strip()
    bad_uncertain = aligned.loc[
        ~aligned.uncertain.isin(['0', '1']), 'annotation_id'
    ].tolist()
    require(not bad_uncertain,
            f'{path.name}: uncertain must be 0 or 1; '
            f'bad IDs {bad_uncertain[:15]} '
            f'(total {len(bad_uncertain)})')

    print(f'PASS: {annotator} / {part} / '
          f'{len(aligned)} rows / sha256={sha256(path)}', flush=True)
    return aligned


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print('[1/5] Checking original V46 selection...', flush=True)
    package_summary = json.loads(
        (PACKAGE / 'PACKAGE_SUMMARY.json').read_text()
    )
    sealed_path = PACKAGE / 'SEALED_selection_reference.csv'
    require(sha256(sealed_path)
            == package_summary['sealed_selection_sha256'],
            'Original V46 selection changed')
    sealed = pd.read_csv(sealed_path, dtype=str,
                         keep_default_na=False)
    require(len(sealed) == 1500 and sealed.annotation_id.is_unique,
            'Sealed selection integrity failure')

    summary = {
        'status': 'annotation_agreement_scored_before_adjudication',
        'output_directory': str(OUT),
        'gold_test_used': False,
        'parts': {},
        'returned_file_sha256': {},
        'interpretation': (
            'Two-annotator agreement measures consistency, not proof '
            'of human identity or correctness. Disagreements require '
            'independent adjudication before training labels are frozen.'
        )
    }
    all_disagreements = []
    all_agreements = []

    print('[2/5] Verifying completed files and tweet text...', flush=True)
    for part, expected_n in PARTS.items():
        original_path = PACKAGE / f'annotate_{part}.csv'
        require(original_path.is_file(),
                f'Missing original annotation sheet: {original_path}')
        original = pd.read_csv(
            original_path, dtype=str, keep_default_na=False,
            encoding='utf-8-sig'
        )
        require(len(original) == expected_n,
                f'Original {part} row count changed')
        sealed_part = sealed[sealed['set'] == part]
        require(set(original.annotation_id)
                == set(sealed_part.annotation_id),
                f'Original {part} IDs disagree with sealed selection')

        files = {
            a: RETURNED / f'annotator_{a}_{part}.csv'
            for a in ('A', 'B')
        }
        a = load_sheet(files['A'], original, part, 'A')
        b = load_sheet(files['B'], original, part, 'B')
        for annotator, path in files.items():
            summary['returned_file_sha256'][
                f'{annotator}_{part}'
            ] = sha256(path)

        print(f'[3/5] Scoring {part} agreement...', flush=True)
        same = a.human_label.eq(b.human_label)
        cm = confusion_matrix(
            a.human_label, b.human_label, labels=LABELS
        )
        part_summary = {
            'rows': expected_n,
            'exact_agreement': round(float(same.mean()), 6),
            'cohen_kappa': round(float(cohen_kappa_score(
                a.human_label, b.human_label, labels=LABELS
            )), 6),
            'agreements': int(same.sum()),
            'disagreements': int((~same).sum()),
            'uncertain_A': int(a.uncertain.eq('1').sum()),
            'uncertain_B': int(b.uncertain.eq('1').sum()),
            'A_rows_B_columns': cm.tolist(),
            'class_order': LABELS,
            'label_counts_A': {
                x: int(a.human_label.eq(x).sum()) for x in LABELS
            },
            'label_counts_B': {
                x: int(b.human_label.eq(x).sum()) for x in LABELS
            }
        }
        summary['parts'][part] = part_summary
        print(json.dumps({part: part_summary}, indent=2),
              flush=True)

        for i in range(expected_n):
            record = {
                'set': part,
                'annotation_id': str(a.annotation_id.iloc[i]),
                'tweet': str(a.tweet.iloc[i]),
                'label_A': str(a.human_label.iloc[i]),
                'label_B': str(b.human_label.iloc[i]),
                'uncertain_A': str(a.uncertain.iloc[i]),
                'uncertain_B': str(b.uncertain.iloc[i]),
                'notes_A': str(a.notes.iloc[i]),
                'notes_B': str(b.notes.iloc[i])
            }
            if same.iloc[i]:
                all_agreements.append({
                    'set': part,
                    'annotation_id': record['annotation_id'],
                    'agreed_human_label': record['label_A']
                })
            else:
                all_disagreements.append(record)

    print('[4/5] Saving agreement and blinded adjudication files...',
          flush=True)
    pd.DataFrame(all_agreements).to_csv(
        OUT / 'agreed_labels.csv', index=False, encoding='utf-8-sig'
    )
    columns = [
        'set', 'annotation_id', 'tweet',
        'label_A', 'label_B',
        'uncertain_A', 'uncertain_B',
        'notes_A', 'notes_B',
        'adjudicated_label', 'adjudication_reason'
    ]
    disagreements = pd.DataFrame(
        all_disagreements,
        columns=columns[:-2]
    )
    disagreements['adjudicated_label'] = ''
    disagreements['adjudication_reason'] = ''
    disagreements.to_csv(
        OUT / 'adjudication_needed.csv',
        index=False, encoding='utf-8-sig'
    )
    summary['total_rows'] = 1500
    summary['total_agreements'] = len(all_agreements)
    summary['total_disagreements'] = len(all_disagreements)
    summary['adjudication_complete'] = (
        len(all_disagreements) == 0
    )
    (OUT / 'annotation_agreement_summary.json').write_text(
        json.dumps(summary, indent=2), encoding='utf-8'
    )

    print('[5/5] Complete.', flush=True)
    print('========== COPY SUMMARY START ==========', flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print('========== COPY SUMMARY END ==========', flush=True)
    print('ADJUDICATION FILE:',
          OUT / 'adjudication_needed.csv', flush=True)


if __name__ == '__main__':
    main()
