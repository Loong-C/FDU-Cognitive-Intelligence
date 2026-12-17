"""Rebuild the fixed, public ConTRoL development panel using only Python's stdlib."""

import argparse
import hashlib
import json
import statistics
import unicodedata
import urllib.request
from collections import Counter
from pathlib import Path


OUT = Path(__file__).resolve().parents[2] / 'outputs/general_nli/long_public'
REVISION = '2c5a0f3d8cefe4130aa8d341297181c0c12e5d0f'
URL = f'https://huggingface.co/datasets/tasksource/ConTRoL-nli/resolve/{REVISION}/dev.jsonl'
SOURCE_HASH = 'f71cfa597bf51b00116d572c45bc401926d4d0b60a8c25a30bedfcdc4e7d1288'
AUTHOR_REVISION = '41e39b79dc1be78dc6cfb248e20566fa044b6a38'
AUTHOR_URL = f'https://raw.githubusercontent.com/csitfun/ConTRoL-dataset/{AUTHOR_REVISION}/data/dev.jsonl'
AUTHOR_HASH = '7e88db63c197999916550f2aac2cae4bcffed1e8b58d2238bc7a535382884388'
SALT = 'control-development-panel-v1'
QUOTA = 16
MIN_WORDS = 150
LABELS = {'entailment': 'SUPPORTS', 'neutral': 'NOT ENOUGH INFO', 'contradiction': 'REFUTES'}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rank(uid, purpose):
    return digest(f'{SALT}|{purpose}|{uid}'.encode('utf-8'))


def normalized(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def save(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f'Frozen file differs: {path.name}')
        return
    path.write_bytes(data)


def encode_rows(rows):
    return ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows).encode('utf-8')


def read_source(path, url, expected_hash):
    if path.exists():
        data = path.read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=90) as response:
            data = response.read()
    if digest(data) != expected_hash:
        raise ValueError(f'Unexpected source digest for {path.name}')
    save(path, data)
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = read_source(OUT / 'source-dev.jsonl', URL, SOURCE_HASH)
    if len({r['uid'] for r in rows}) != len(rows):
        raise ValueError('Duplicate source UID')
    chosen = []
    counts = Counter()
    groups = set()
    for row in sorted(rows, key=lambda r: rank(r['uid'], 'select')):
        label = LABELS[row['label']]
        premise = row['premise']
        group = normalized(premise)
        if counts[label] >= QUOTA or len(premise.split()) < MIN_WORDS or group in groups:
            continue
        chosen.append(row)
        counts[label] += 1
        groups.add(group)
    if len(chosen) != QUOTA * len(LABELS):
        raise ValueError(f'Insufficient eligible groups: {counts}')

    inputs, gold, provenance = [], [], []
    for row in sorted(chosen, key=lambda r: rank(r['uid'], 'order')):
        item_id = 'control-' + row['uid']
        inputs.append({'id': item_id, 'claim': row['hypothesis'], 'evidence': row['premise']})
        gold.append({'id': item_id, 'label': LABELS[row['label']]})
        provenance.append({'id': item_id, 'source_uid': row['uid'],
                           'premise_sha256': digest(normalized(row['premise']).encode('utf-8'))})

    files = {'input.jsonl': encode_rows(inputs), 'gold.jsonl': encode_rows(gold),
             'provenance.jsonl': encode_rows(provenance)}
    for name, contents in files.items():
        save(OUT / name, contents)
    lengths = [len(r['evidence'].split()) for r in inputs]
    manifest = {
        'dataset': 'ConTRoL', 'split': 'dev', 'use': 'supplemental development only',
        'publication': 'https://doi.org/10.1609/aaai.v35i15.17580',
        'authors': ['Hanmeng Liu', 'Leyang Cui', 'Jian Liu', 'Yue Zhang'],
        'upstream': 'https://github.com/csitfun/ConTRoL-dataset',
        'license': 'CC BY-NC-SA 4.0', 'mirror_revision': REVISION, 'source_url': URL,
        'source_sha256': SOURCE_HASH, 'source_rows': len(rows),
        'selection': 'SHA256-ordered UID, at most one per NFKC/casefold/whitespace-normalized premise, first rows meeting each label quota',
        'seed': SALT, 'minimum_whitespace_words': MIN_WORDS, 'per_class': QUOTA,
        'labels': LABELS, 'rows': len(inputs), 'label_counts': dict(counts),
        'premise_whitespace_words': {'min': min(lengths), 'median': statistics.median(lengths), 'max': max(lengths)},
        'sha256': {name: digest(contents) for name, contents in files.items()},
    }
    save(OUT / 'manifest.json', (json.dumps(manifest, indent=2, ensure_ascii=False) + '\n').encode('utf-8'))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def audit():
    short_dir = OUT.parent / 'public_panel'
    source = read_source(OUT / 'source-dev.jsonl', URL, SOURCE_HASH)
    author = read_source(OUT / 'author-dev.jsonl', AUTHOR_URL, AUTHOR_HASH)
    input_rows = read_jsonl(OUT / 'input.jsonl')
    gold = read_jsonl(OUT / 'gold.jsonl')
    origin = read_jsonl(OUT / 'provenance.jsonl')
    manifest = json.loads((OUT / 'manifest.json').read_bytes())
    ids = [r['id'] for r in input_rows]
    premises = {normalized(r['evidence']) for r in input_rows}
    labels = Counter(r['label'] for r in gold)
    expected_labels = {'e': 'SUPPORTS', 'c': 'REFUTES', 'n': 'NOT ENOUGH INFO'}
    author_by_uid = {r['uid']: r for r in author}
    mirrors_agree = sum(
        a['uid'] == b['uid'] and a['premise'] == b['premise'] and
        a['hypothesis'] == b['hypothesis'] and expected_labels[a['label']] == LABELS[b['label']]
        for a, b in zip(author, source)
    )
    authentic = 0
    for row, answer, provenance in zip(input_rows, gold, origin):
        upstream = author_by_uid[provenance['source_uid']]
        authentic += (row['id'] == 'control-' + upstream['uid'] and
                      row['claim'] == upstream['hypothesis'] and row['evidence'] == upstream['premise'] and
                      answer['label'] == expected_labels[upstream['label']] and
                      provenance['premise_sha256'] == digest(normalized(row['evidence']).encode('utf-8')))
    hashes = {name: digest((OUT / name).read_bytes()) for name in manifest['sha256']}
    short = {}
    for split in ['dev', 'qual']:
        path = short_dir / f'{split}_input.jsonl'
        rows = read_jsonl(path)
        groups = {normalized(r['evidence']) for r in rows}
        short[split] = {'path': 'outputs/general_nli/public_panel/' + path.name,
                        'sha256': digest(path.read_bytes()), 'rows': len(rows),
                        'unique_normalized_premises': len(groups),
                        'overlapping_long_premises': len(premises & groups)}
    checks = {
        'input_fields': all(set(r) == {'id', 'claim', 'evidence'} and all(
            isinstance(v, str) and bool(v.strip()) for v in r.values()) for r in input_rows),
        'gold_fields': all(set(r) == {'id', 'label'} for r in gold),
        'aligned_unique_ids': len(ids) == len(set(ids)) == 48 and ids == [r['id'] for r in gold]
                             and ids == [r['id'] for r in origin],
        'balanced_labels': labels == {v: 16 for v in expected_labels.values()},
        'distinct_long_premises': len(premises) == 48,
        'length_floor': min(len(r['evidence'].split()) for r in input_rows) >= MIN_WORDS,
        'all_rows_match_author_source': authentic == 48,
        'complete_mirror_matches_author': mirrors_agree == len(source) == len(author) == 799,
        'manifest_hashes_match': hashes == manifest['sha256'],
        'no_shared_short_premises': all(s['rows'] == 144 and s['overlapping_long_premises'] == 0
                                       for s in short.values()),
    }
    report = {'pass': all(checks.values()), 'checks': checks, 'rows': len(input_rows),
              'label_counts': dict(labels), 'long_rows_matched_to_author': authentic,
              'matching_mirror_and_author_rows': mirrors_agree,
              'author_source': {'url': AUTHOR_URL, 'revision': AUTHOR_REVISION, 'sha256': AUTHOR_HASH},
              'mirror_source': {'url': URL, 'revision': REVISION, 'sha256': SOURCE_HASH},
              'normalization': 'Unicode NFKC, casefold, split on whitespace and rejoin with a single space',
              'overlap_scope': 'Exact normalized premise matches, excluding semantic and near duplicates',
              'unique_long_premises': len(premises), 'long_panel_sha256': hashes, 'short_panels': short}
    path = OUT.parents[2] / 'results/general_nli/long_panel_audit.json'
    if not report['pass']:
        raise ValueError(f'Long panel validation failed: {checks}')
    path.parent.mkdir(parents=True, exist_ok=True)
    save(path, (json.dumps(report, indent=2, ensure_ascii=False) + '\n').encode('utf-8'))
    print(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', action='store_true', help='Verify published files against the author data and short public panels')
    if parser.parse_args().audit:
        audit()
    else:
        main()
