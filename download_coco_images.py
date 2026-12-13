#!/usr/bin/env python3
"""Download selected COCO 2017 cup/bottle images, keeping source labels and licenses."""
import argparse
import csv
import json
import random
import shutil
import sys
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image

ANNOTATION_URL = 'https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip'
CLASSES = ('bottle', 'cup')


def fetch(url, path, retries=3):
    """Download to a temporary file; retry transient network failures."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.part')
    for attempt in range(retries):
        try:
            with urlopen(Request(url, headers={'User-Agent': 'COCO-Workstation-Dataset/1.0'}), timeout=60) as src, temp.open('wb') as dst:
                shutil.copyfileobj(src, dst)
            temp.replace(path)
            return
        except Exception:
            temp.unlink(missing_ok=True)
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def load_annotations(path, split):
    if path.suffix == '.json':
        with path.open(encoding='utf-8') as f:
            return json.load(f)
    with zipfile.ZipFile(path) as z:
        with z.open(f'annotations/instances_{split}.json') as f:
            return json.load(f)


def visible_bbox(box, width, height, min_size):
    """Check the final central square, as used by the simulated camera crop."""
    x, y, w, h = box
    if min(w, h, width, height) <= 0:
        return False
    s = min(width, height)
    left, top = (width - s) / 2, (height - s) / 2
    iw = max(0, min(x+w, left+s) - max(x, left))
    ih = max(0, min(y+h, top+s) - max(y, top))
    return iw * ih / (w*h) >= .85 and max(iw, ih) / s >= min_size and min(iw, ih) / s >= .07


def candidates(data, min_size, seed):
    ids = {c['name']: c['id'] for c in data['categories']}
    target = {ids[name]: name for name in CLASSES}
    # Treat wine glasses as ambiguous; avoid these images in either class.
    ambiguous = ids.get('wine glass')
    relevant = defaultdict(list)
    for ann in data['annotations']:
        if ann['category_id'] in target or ann['category_id'] == ambiguous:
            relevant[ann['image_id']].append(ann)
    licenses = {x['id']: x for x in data.get('licenses', [])}
    result = {name: [] for name in CLASSES}
    for img in data['images']:
        anns = relevant.get(img['id'], [])
        present = {a['category_id'] for a in anns}
        if len(present) != 1 or not present.intersection(target):
            continue
        good = [a for a in anns if not a.get('iscrowd', 0) and visible_bbox(a['bbox'], img['width'], img['height'], min_size)]
        if not good:
            continue
        best = max(good, key=lambda a: a['bbox'][2] * a['bbox'][3])
        label = target[best['category_id']]
        result[label].append((img, best, licenses.get(img.get('license'), {})))
    rng = random.Random(seed)
    for items in result.values():
        items.sort(key=lambda x: x[0]['id'])
        rng.shuffle(items)
    return result


def download_one(item, label, args):
    img, ann, license_info = item
    filename = f"{int(img['id']):012d}.jpg"
    path = args.output / label / filename
    url = f'https://s3.amazonaws.com/images.cocodataset.org/{args.split}/{filename}'
    try:
        cached = path.exists()
        if cached:
            try:
                with Image.open(path) as im:
                    im.verify()
            except Exception:
                path.unlink()
                cached = False
        if not cached:
            fetch(url, path)
        with Image.open(path) as im:
            im.load()
            if im.format != 'JPEG' or im.size != (img['width'], img['height']):
                raise ValueError('image format or dimensions differ from COCO metadata')
        return {'label': label, 'file': f'{label}/{filename}', 'image_id': img['id'],
                'split': args.split, 'source_url': url, 'flickr_url': img.get('flickr_url', ''),
                'license_id': img.get('license', ''), 'license_name': license_info.get('name', ''),
                'license_url': license_info.get('url', ''), 'bbox_xywh': json.dumps(ann['bbox'])}
    except Exception as exc:
        print(f'[失败] {url}: {exc}', file=sys.stderr)
        # Remove incomplete or invalid JPEGs so a later run can retry.
        path.unlink(missing_ok=True)
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--count', type=int, default=500, help='每类目标数量（默认500）')
    p.add_argument('--output', type=Path, default=Path('local/raw_images'))
    p.add_argument('--cache', type=Path, default=Path('local/coco_cache'))
    p.add_argument('--annotations', type=Path, help='可选：已下载的官方ZIP或对应split的JSON')
    p.add_argument('--split', choices=['train2017','val2017'], default='train2017')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--min-size', type=float, default=.25, help='目标长边占中央正方形的最小比例')
    args = p.parse_args()
    if args.count < 1 or args.workers < 1 or not 0 < args.min_size <= 1:
        p.error('count/workers 必须为正数，min-size 必须在 (0,1]')
    args.output.mkdir(parents=True, exist_ok=True)
    # Do not mix different selections in one directory: stale images could pollute labels/splits.
    config = {'split': args.split, 'seed': args.seed, 'min_size': args.min_size}
    config_path = args.output / 'selection.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        p.error('该输出目录曾用于其他 split/seed/min-size，请指定新的 --output')
    if not config_path.exists() and any((args.output / c).exists() and any((args.output / c).iterdir()) for c in CLASSES):
        p.error('输出目录已有图片但没有 selection.json，请指定新的 --output')
    config_path.write_text(json.dumps(config, indent=2), encoding='utf-8')
    path = args.annotations or args.cache / 'annotations_trainval2017.zip'
    if not path.exists():
        if args.annotations:
            p.error(f'标注文件不存在: {path}')
        print('首次下载 COCO 官方标注 ZIP（约241 MB），后续复用缓存。', flush=True)
        fetch(ANNOTATION_URL, path)
    print('读取标注并筛选图片……', flush=True)
    data = load_annotations(path, args.split)
    pool = candidates(data, args.min_size, args.seed)
    del data
    fields = ['label','file','image_id','split','source_url','flickr_url','license_id','license_name','license_url','bbox_xywh']
    totals = {}
    # Write manifest incrementally; only successfully verified files are listed.
    with (args.output / 'manifest.csv').open('w', newline='', encoding='utf-8') as f, ThreadPoolExecutor(max_workers=args.workers) as executor:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for label, items in pool.items():
            (args.output / label).mkdir(exist_ok=True)
            print(f'{label}: {len(items)} 个候选图像', flush=True)
            count = cursor = 0
            while count < args.count and cursor < len(items):
                batch = items[cursor:cursor+min(args.workers, args.count-count)]
                cursor += len(batch)
                for row in executor.map(lambda item: download_one(item, label, args), batch):
                    if row is not None:
                        writer.writerow(row)
                        f.flush()
                        count += 1
                        if count % 25 == 0 or count == args.count:
                            print(f'{label}: {count}/{args.count}', flush=True)
            totals[label] = count
    print(f'完成：{totals}；清单：{args.output / "manifest.csv"}')
    if any(n < args.count for n in totals.values()):
        print('未达到目标数量；可检查网络或在新的输出目录放宽 --min-size。', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
