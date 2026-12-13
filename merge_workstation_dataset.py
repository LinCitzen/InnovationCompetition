#!/usr/bin/env python3
"""Run from InnovationCompetition root. Copy selected PGM files; never change inputs."""
import argparse
import csv
import hashlib
import random
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

HEADER = b'P5\n64 64\n255\n'
CLASSES = ('empty', 'bottle', 'cup')
# label, source folder, expected count, dataset name, manifest path field
SOURCES = (
    ('empty', 'empty_candidates/empty', 50, 'coco', 'pgm_file'),
    ('bottle', 'openimages_extra/bottle', 20, 'openimages', 'output'),
    ('bottle', 'processed_images/bottle', 30, 'coco', 'output'),
    ('cup', 'processed_images/cup', 100, 'coco', 'output'),
)
FIELDS = ['file', 'label', 'label_id', 'subset', 'original_file', 'dataset',
          'image_id', 'source_split', 'source_url', 'original_url', 'license',
          'license_url', 'author', 'group', 'sha256']


def read_manifest(folder, field):
    path = folder / 'manifest.csv'
    if not path.exists():
        print(f'Warning: missing source manifest {path}; provenance limited to original path.')
        return {}
    with path.open(encoding='utf-8-sig', newline='') as f:
        return {str(Path(r[field])): r for r in csv.DictReader(f) if r.get(field)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--local', type=Path, default=Path('local'))
    p.add_argument('--output', type=Path, default=None)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    out = a.output or a.local / 'workstation-dataset'
    if out.exists():
        p.error(f'Output already exists: {out}. Choose a new --output; no files overwritten.')
    rows = []
    hashes = {}
    groups = {}
    for label, relative, expected, dataset, field in SOURCES:
        folder = a.local / relative
        files = sorted(f for f in folder.glob('*.pgm') if f.is_file() and f.name != 'last.pgm')
        if len(files) != expected:
            p.error(f'{folder}: expected {expected}, found {len(files)}')
        meta = read_manifest(folder.parent, field)
        for path in files:
            data = path.read_bytes()
            if len(data) != 4109 or not data.startswith(HEADER):
                p.error(f'Invalid P5 64x64 8-bit PGM: {path}')
            digest = hashlib.sha256(data[len(HEADER):]).hexdigest()
            if digest in hashes:
                p.error(f'Identical pixel data: {path} and {hashes[digest]}. Review before splitting.')
            hashes[digest] = path
            m = meta.get(str(path.relative_to(folder.parent)), {})
            iid = m.get('image_id') or m.get('coco_id') or ''
            group = f'{dataset}:{iid}' if iid else f'unknown:{path}'
            if not iid:
                print(f'Warning: missing source ID for {path}')
            if group in groups and groups[group] != label:
                p.error(f'One source image has conflicting labels: {group}')
            groups[group] = label
            rows.append(dict(label=label, label_id=CLASSES.index(label), original_file=str(path),
                             dataset=dataset, image_id=iid, source_split=m.get('split',''),
                             source_url=m.get('source_url',''), original_url=m.get('original_url') or m.get('flickr_url',''),
                             license=m.get('license_name') or m.get('license',''), license_url=m.get('license_url',''),
                             author=m.get('author',''), group=group, sha256=digest))
    # Stratify by class and source; keep every known source-image group together.
    rng = random.Random(a.seed)
    buckets = defaultdict(lambda: defaultdict(list))
    for row in rows:
        buckets[(row['label'], row['dataset'])][row['group']].append(row)
    for key, grouped in sorted(buckets.items()):
        units = list(grouped.values()); rng.shuffle(units)
        total = sum(map(len, units)); target = round(total * .2)
        # Subset sum: choose whole groups with closest achievable validation count.
        choices = {0: ()}
        for i, unit in enumerate(units):
            for n, ids in list(choices.items()):
                choices.setdefault(n + len(unit), ids + (i,))
        viable = [n for n in choices if 0 < n < total] or list(choices)
        best = min(viable, key=lambda n: (abs(n-target), n))
        valid = set(choices[best])
        for i, unit in enumerate(units):
            for row in unit:
                row['subset'] = 'val' if i in valid else 'train'
        print(f'{key}: train={total-best}, val={best}')
    counts = Counter((r['label'],r['subset']) for r in rows)
    if any(not counts[c,s] for c in CLASSES for s in ('train','val')):
        p.error('A class has no train/val samples after grouping.')
    # All checks before creating output. Time stamps refer to this import, not photography.
    out.mkdir(parents=True, exist_ok=False)
    start = datetime.now(timezone.utc)
    for c in CLASSES:
        (out / c).mkdir()
    for i, row in enumerate(rows):
        name = (start + timedelta(microseconds=i)).strftime('%Y%m%d-%H%M%S-%f') + '.pgm'
        row['file'] = f"{row['label']}/{name}"
        shutil.copyfile(row['original_file'], out / row['file'])
    with (out / 'manifest.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    print(f'Output: {out}; total={len(rows)}; train={sum(r["subset"]=="train" for r in rows)}; val={sum(r["subset"]=="val" for r in rows)}')

if __name__ == '__main__':
    main()
