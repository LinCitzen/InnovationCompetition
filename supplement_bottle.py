#!/usr/bin/env python3
"""补充 Open Images V7 瓶子样本。仅依赖 Pillow；不修改原有 COCO 数据。"""
import argparse
import csv
import math
import random
import re
import shutil
import time
from collections import defaultdict, Counter
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen, Request
from PIL import Image, ImageDraw

BASE = 'https://storage.googleapis.com/openimages/'
HEADER = b'P5\n64 64\n255\n'
FLAGS = ('IsOccluded', 'IsTruncated', 'IsGroupOf', 'IsDepiction', 'IsInside')
CUP_NAMES = {'cup', 'coffee cup', 'mug', 'wine glass', 'drinking cup', 'beer glass'}
FIELDS = ['source_type','image_id','split','output','source_url','original_url','landing_url','license','author','bbox','crop']

def fetch(url, path):
    if path.is_file() and path.stat().st_size:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.part')
    for attempt in range(3):
        try:
            print('下载:', url, flush=True) if path.suffix == '.csv' else None
            with urlopen(Request(url, headers={'User-Agent':'WorkstationDataset/1.0'}), timeout=45) as r, tmp.open('wb') as f:
                shutil.copyfileobj(r, f)
            tmp.replace(path)
            return
        except Exception:
            tmp.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(attempt + 1)

def class_ids(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        names = {r[0]:r[1].strip().casefold() for r in csv.reader(f) if len(r)>=2}
    bottles = {k for k,v in names.items() if v == 'bottle'}
    cups = {k for k,v in names.items() if v in CUP_NAMES}
    if not bottles or not cups:
        raise ValueError('未找到 Bottle 或杯子标注类别，请检查类别 CSV')
    return bottles,cups

def candidates(path, bottles, cups, min_ratio):
    targets = defaultdict(list)
    with path.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            if row['LabelName'] in bottles | cups:
                targets[row['ImageID']].append(row)
    out=[]
    for iid, rows in targets.items():
        if len(rows)!=1 or rows[0]['LabelName'] not in bottles:
            continue
        row=rows[0]
        if any(row.get(flag)!='0' for flag in FLAGS):
            continue
        try:
            x0,y0,x1,y1=(float(row[k]) for k in ('XMin','YMin','XMax','YMax'))
        except (ValueError, KeyError):
            continue
        if not (0<x0<x1<1 and 0<y0<y1<1):
            continue
        if (x1-x0)*(y1-y0)<min_ratio:
            continue
        if re.fullmatch('[0-9a-fA-F]{16}', iid):
            out.append((iid,(x0,y0,x1,y1)))
    return out

def make_pgm(path, box, fill):
    with Image.open(path) as im:
        if im.getexif().get(274,1)!=1:
            raise ValueError('nonstandard EXIF orientation')
        w,h=im.size
        x0,y0,x1,y1=box
        l,t,r,b=math.floor(x0*w),math.floor(y0*h),math.ceil(x1*w),math.ceil(y1*h)
        bw,bh=r-l,b-t
        if min(bw,bh)<40 or max(bw,bh)<100:
            raise ValueError('small bbox')
        side=math.ceil(max(bw,bh)/fill)
        if side>min(w,h) or min(bw,bh)*64/side<10:
            raise ValueError('square does not fit or target too thin')
        left=max(0,min(w-side,math.floor((l+r-side)/2)))
        top=max(0,min(h-side,math.floor((t+b-side)/2)))
        crop=(left,top,left+side,top+side)
        if not(left<=l<r<=left+side and top<=t<b<=top+side):
            raise ValueError('crop cuts target')
        blob=HEADER+im.crop(crop).convert('L').resize((64,64),Image.Resampling.LANCZOS).tobytes()
        assert len(blob)==4109
        return blob,crop

def metadata(path, wanted):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return {r['ImageID']:r for r in csv.DictReader(f) if r['ImageID'] in wanted}

def previews(out, rows):
    existing=[r for r in rows if (out/r['output']).is_file()]
    for old in out.glob('preview_*.png'):
        old.unlink()
    for start in range(0,len(existing),50):
        batch=existing[start:start+50]
        sheet=Image.new('RGB',(5*192,math.ceil(len(batch)/5)*174),'white')
        draw=ImageDraw.Draw(sheet)
        for i,r in enumerate(batch):
            x,y=i%5*192,i//5*174
            path=out/r['output']
            with Image.open(path) as im:
                sheet.paste(im.resize((128,128),Image.Resampling.NEAREST).convert('RGB'),(x+32,y+3))
            draw.text((x+4,y+134),path.stem,fill='black')
            draw.text((x+4,y+151),r['image_id'],fill='black')
        sheet.save(out/f'preview_{start//50+1:02d}.png')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--count',type=int,default=140,help='本次补充目录目标数量（人工筛选前）')
    p.add_argument('--output',type=Path,default=Path('local/openimages_extra'))
    p.add_argument('--cache',type=Path,default=Path('local/openimages_cache'))
    p.add_argument('--min-ratio',type=float,default=.05,help='目标边界框占原图的面积比例')
    p.add_argument('--fill',type=float,default=.85)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--splits',nargs='+',choices=['validation','test'],default=['validation','test'])
    a=p.parse_args()
    if a.count<1 or not(0<a.fill<1 and 0<a.min_ratio<1):
        p.error('count 必须为正，fill/min-ratio 必须在0和1之间')
    out,cache=a.output,a.cache
    (out/'bottle').mkdir(parents=True,exist_ok=True)
    manifest=out/'manifest.csv'
    rows=[]
    if manifest.exists():
        with manifest.open(encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
    seen={r['image_id'] for r in rows}
    # 人工删除过的照片不自动恢复；再次运行时选新的 ID。
    existing={p.read_bytes() for p in (out/'bottle').glob('*.pgm')}
    n=sum(1 for p in (out/'bottle').glob('*.pgm') if p.stat().st_size==4109)
    if n>=a.count:
        previews(out,rows); print('已达到目标数量:',n); return 0
    cls=cache/'classes.csv'
    fetch(BASE+'v7/oidv7-class-descriptions-boxable.csv',cls)
    bottles,cups=class_ids(cls)
    reasons=Counter()
    with manifest.open('a',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS)
        if f.tell()==0: writer.writeheader()
        for split in dict.fromkeys(a.splits):
            ann=cache/f'{split}-annotations-bbox.csv'
            fetch(BASE+f'v5/{split}-annotations-bbox.csv',ann)
            pool=candidates(ann,bottles,cups,a.min_ratio)
            random.Random(a.seed).shuffle(pool)
            print(f'{split}: {len(pool)} 个通过标注初筛的候选',flush=True)
            meta_path=cache/f'{split}-images-with-rotation.csv'
            fetch(BASE+f'2018_04/{split}/{split}-images-with-rotation.csv',meta_path)
            meta=metadata(meta_path,{iid for iid,_ in pool})
            for iid,box in pool:
                if n>=a.count: break
                if iid in seen: continue
                url=f'https://open-images-dataset.s3.amazonaws.com/{split}/{iid}.jpg'
                raw=cache/'images'/split/f'{iid}.jpg'
                try:
                    fetch(url,raw)
                    blob,crop=make_pgm(raw,box,a.fill)
                    if blob in existing:
                        reasons['duplicate_pixels']+=1; continue
                    name=datetime.now().strftime('%Y%m%d-%H%M%S-%f')+'.pgm'
                    path=out/'bottle'/name
                    with path.open('xb') as dest: dest.write(blob)
                except Exception as e:
                    reasons[str(e).split(':')[0]]+=1
                    print(f'跳过 {iid}: {e}',flush=True)
                    continue
                m=meta.get(iid,{})
                row=dict(source_type='openimages_web_crop',image_id=iid,split=split,output=str(path.relative_to(out)),source_url=url,original_url=m.get('OriginalURL',''),landing_url=m.get('OriginalLandingURL',''),license=m.get('License',''),author=m.get('Author',''),bbox=str(box),crop=str(crop))
                writer.writerow(row); f.flush(); rows.append(row); seen.add(iid); existing.add(blob)
                n+=1; print(f'[{n}/{a.count}] {iid} -> {name}',flush=True)
            if n>=a.count: break
    previews(out,rows)
    print('当前候选 PGM 数量:',n,'; 跳过原因:',dict(reasons))
    print('预览图和来源清单:',out)
    if n<a.count:
        print('候选不足；可以适当降低 --min-ratio，或补充真实拍摄。')
        return 1
    return 0

if __name__=='__main__':
    raise SystemExit(main())
