#!/usr/bin/env python3
"""Select likely empty tables from COCO 2017 and write 64x64 P5 PGM candidates.
Requires Pillow. Run from the project root. Source and output are kept separate.
COCO annotations do NOT guarantee a truly empty tabletop: review the contact sheets.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import shutil
import time
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw

BASE = 'https://s3.amazonaws.com/images.cocodataset.org'
HEADER = b'P5\n64 64\n255\n'
FORBIDDEN = {'bottle', 'cup', 'wine glass'}
# These may be visible behind a table without constituting tabletop clutter.
BACKGROUND = {'chair', 'couch', 'bed', 'bench'}
FIELDS = ['coco_id','split','source_url','flickr_url','license','license_url',
          'raw_file','pgm_file','crop','table_coverage','clutter_fraction']


def fetch(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.part')
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={'User-Agent':'COCO-empty-table/1.0'}), timeout=45) as src, tmp.open('wb') as dst:
                shutil.copyfileobj(src, dst)
            tmp.replace(path)
            return
        except Exception:
            tmp.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def read_annotations(path, split):
    if path.suffix == '.json':
        return json.loads(path.read_text(encoding='utf-8'))
    with zipfile.ZipFile(path) as z, z.open(f'annotations/instances_{split}.json') as f:
        return json.load(f)


def bbox(ann):
    x,y,w,h = ann['bbox']
    return x,y,x+w,y+h


def overlap(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))


def table_mask(ann, size):
    # Polygon annotations describe visible table pixels, not necessarily just the top.
    seg = ann.get('segmentation')
    if not isinstance(seg,list) or not seg:
        return None
    m = Image.new('1',size)
    d = ImageDraw.Draw(m)
    for p in seg:
        if len(p) >= 6 and len(p)%2 == 0:
            d.polygon(list(zip(p[::2],p[1::2])),fill=1)
    return m


def best_crop(img, table, others, names, args):
    W,H = img['width'],img['height']
    x0,y0,x1,y1 = bbox(table)
    w,h = x1-x0,y1-y0
    if min(w,h) < args.min_side or table.get('area',0) < W*H*args.min_table_area:
        return None
    mask = table_mask(table,(W,H))
    if mask is None:
        return None
    best = None
    # Try several crop sizes/positions, preferring broad visible tabletop regions.
    for scale in (1.05,.85,.65,.5):
        side = min(W,H,round(max(w,h)*scale))
        if side < args.min_side:
            continue
        for fy in (.35,.5,.65):
            for fx in (.3,.5,.7):
                left = max(0,min(W-side,round(x0+w*fx-side/2)))
                top = max(0,min(H-side,round(y0+h*fy-side/2)))
                crop = (left,top,left+side,top+side)
                area = side*side
                coverage = mask.crop(crop).histogram()[1]/area
                if coverage < args.min_coverage:
                    continue
                # Conservative bounding-box overlap; may reject innocent background objects.
                clutter = 0.0
                bg = 0.0
                for ann in others:
                    ratio = overlap(crop,bbox(ann))/area
                    if names[ann['category_id']] in BACKGROUND:
                        bg += ratio
                    else:
                        clutter += ratio
                if clutter > args.max_clutter or bg > args.max_background:
                    continue
                score = coverage*.65 + min(side/max(w,h),1)*.35 - clutter - .15*bg
                if best is None or score > best[0]:
                    best = (score,crop,coverage,clutter)
    return best


def select(data,args):
    names = {a['id']:a['name'] for a in data['categories']}
    table_ids = {k for k,v in names.items() if v == 'dining table'}
    if not table_ids:
        raise ValueError('No dining table class in annotation file')
    ids = {a['image_id'] for a in data['annotations'] if a['category_id'] in table_ids}
    groups = defaultdict(list)
    for a in data['annotations']:
        if a['image_id'] in ids:
            groups[a['image_id']].append(a)
    licenses = {a['id']:a for a in data.get('licenses',[])}
    candidates=[]
    for img in data['images']:
        anns=groups.get(img['id'],[])
        if not anns or any(names[a['category_id']] in FORBIDDEN for a in anns):
            continue
        tables=[a for a in anns if a['category_id'] in table_ids]
        if len(tables)!=1 or tables[0].get('iscrowd',0):
            continue
        table=tables[0]
        other=[a for a in anns if a is not table]
        result=best_crop(img,table,other,names,args)
        if result:
            candidates.append((img,result,licenses.get(img.get('license'),{})))
    candidates.sort(key=lambda a:a[0]['id'])
    random.Random(args.seed).shuffle(candidates)
    return candidates


def convert(raw, crop, size):
    with Image.open(raw) as im:
        if im.size != size:
            raise ValueError(f'Image size mismatch: {im.size} vs {size}')
        im=im.crop(crop).convert('L').resize((64,64),Image.Resampling.LANCZOS)
        return HEADER+im.tobytes()


def previews(out,rows):
    for p in out.glob('preview_*.png'):
        p.unlink()
    live=[r for r in rows if (out/r['pgm_file']).is_file()]
    for start in range(0,len(live),50):
        batch=live[start:start+50]
        sheet=Image.new('RGB',(720,math.ceil(len(batch)/5)*166),'white')
        d=ImageDraw.Draw(sheet)
        for i,r in enumerate(batch):
            x=(i%5)*144+7;y=(i//5)*166+5
            with Image.open(out/r['pgm_file']) as im:
                sheet.paste(im.resize((128,128),Image.Resampling.NEAREST).convert('RGB'),(x,y))
            d.text((x,y+132),f"COCO {r['coco_id']}",fill='black')
        sheet.save(out/f'preview_{start//50+1:02d}.png')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--count',type=int,default=100,help='Desired number of currently present candidates, not number to add')
    p.add_argument('--annotations',type=Path,default=Path('local/coco_cache/annotations_trainval2017.zip'))
    p.add_argument('--split',choices=['train2017','val2017'],default='train2017')
    p.add_argument('--output',type=Path,default=Path('local/empty_candidates'))
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--min-side',type=int,default=96)
    p.add_argument('--min-table-area',type=float,default=.12)
    p.add_argument('--min-coverage',type=float,default=.55)
    p.add_argument('--max-clutter',type=float,default=.025)
    p.add_argument('--max-background',type=float,default=.20)
    p.add_argument('--exclude-ids',nargs='*',type=int,default=[])
    args=p.parse_args()
    if args.count<1 or args.min_side<64 or any(not 0<=x<=1 for x in (args.min_table_area,args.min_coverage,args.max_clutter,args.max_background)):
        p.error('Invalid count, size or fraction')
    out=args.output
    if out.resolve()==Path('local/processed_images').resolve():
        p.error('Use a separate candidate directory to protect curated data')
    (out/'empty').mkdir(parents=True,exist_ok=True)
    manifest=out/'manifest.csv'
    rows=[]
    if manifest.exists():
        with manifest.open(newline='',encoding='utf-8') as f:
            rows=list(csv.DictReader(f))
    used={(r['split'],int(r['coco_id'])) for r in rows}
    # Keep records even if the user manually deletes the PGM, preventing redownload.
    live=sum((out/r['pgm_file']).is_file() for r in rows)
    hashes=set()
    for folder in (out/'empty',Path('local/processed_images/empty'),Path('local/processed_images/bottle'),Path('local/processed_images/cup')):
        for photo in folder.glob('*.pgm'):
            raw=photo.read_bytes()
            if len(raw)==4109 and raw.startswith(HEADER): hashes.add(hashlib.sha256(raw).digest())
    if live>=args.count:
        previews(out,rows)
        print(f'Already have {live} candidates. Nothing downloaded.')
        return
    if not args.annotations.exists():
        if args.annotations.suffix!='.zip': p.error('Annotation JSON does not exist')
        print('Downloading COCO annotations (about 241 MB)...',flush=True)
        fetch(BASE+'/annotations/annotations_trainval2017.zip',args.annotations)
    print('Reading COCO annotations and screening tables...',flush=True)
    data=read_annotations(args.annotations,args.split)
    candidates=select(data,args)
    del data
    print(f'{len(candidates)} annotated candidates found.',flush=True)
    with manifest.open('a',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS)
        if f.tell()==0: writer.writeheader()
        for img,(_,crop,coverage,clutter),lic in candidates:
            if live>=args.count: break
            iid=int(img['id'])
            if (args.split,iid) in used or iid in args.exclude_ids: continue
            name=f'{iid:012d}.jpg'
            url=f'{BASE}/{args.split}/{name}'
            raw=out/'raw'/args.split/name
            try:
                if not raw.exists(): fetch(url,raw)
                pgm=convert(raw,crop,(img['width'],img['height']))
                digest=hashlib.sha256(pgm).digest()
                if digest in hashes: continue
                if len(pgm)!=4109: raise ValueError('Unexpected PGM size')
                while True:
                    dest=out/'empty'/datetime.now().strftime('%Y%m%d-%H%M%S-%f.pgm')
                    if not dest.exists(): break
                with dest.open('xb') as dest_file: dest_file.write(pgm)
                row=dict(coco_id=iid,split=args.split,source_url=url,flickr_url=img.get('flickr_url',''),license=lic.get('name',''),license_url=lic.get('url',''),raw_file=raw.relative_to(out).as_posix(),pgm_file=dest.relative_to(out).as_posix(),crop=json.dumps(crop),table_coverage=f'{coverage:.4f}',clutter_fraction=f'{clutter:.4f}')
                writer.writerow(row); f.flush(); rows.append(row)
                hashes.add(digest); used.add((args.split,iid)); live+=1
                print(f'[{live}/{args.count}] COCO {iid} -> {dest.name}',flush=True)
            except Exception as e:
                print(f'Skip COCO {iid}: {e}',flush=True)
    previews(out,rows)
    print(f'Current candidates: {live}; output: {out}')
    if live<args.count: print('Not enough candidates. Try val2017 or loosen --min-coverage / --max-clutter; review manually.')

if __name__=='__main__':
    main()
