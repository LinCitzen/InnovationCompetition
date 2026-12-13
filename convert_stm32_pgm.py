#!/usr/bin/env python3
"""从 COCO 图片筛选单目标及疑似遮挡，紧凑裁剪，平铺输出 64×64 PGM。"""
import argparse
import csv
import json
import math
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from PIL import Image, ImageDraw, ImageChops

CLASSES = ('bottle', 'cup')
HEADER = b'P5\n64 64\n255\n'
SPLITS = ('train2017', 'val2017')


class Reject(Exception):
    """不符合质量标准的样本，而非程序错误。"""
    def __init__(self, reason, detail=""):
        super().__init__(reason)
        self.detail = detail


def load_index(path, split, wanted):
    """读取完整实例标注，只保留本次下载的图像及其中所有类别实例（用于遮挡检测）。"""
    if path.suffix.lower() == '.json':
        with path.open(encoding='utf-8') as f:
            data = json.load(f)
    else:
        with zipfile.ZipFile(path) as z, z.open(f'annotations/instances_{split}.json') as f:
            data = json.load(f)
    names = {int(c['id']): c['name'] for c in data['categories']}
    if not set(CLASSES).issubset(names.values()):
        raise ValueError('标注文件缺少 bottle/cup 类别')
    images = {int(i['id']): i for i in data['images'] if int(i['id']) in wanted}
    annotations = defaultdict(list)
    for ann in data['annotations']:
        iid = int(ann['image_id'])
        name = names.get(int(ann['category_id']))
        if iid in wanted and name is not None:
            annotations[iid].append((name, ann))
    return images, annotations


# 在目标 bbox 内统一栅格化，避免对大图逐像素遍历。
MASK_SIZE = 128


def polygon_mask(ann, bbox):
    """将 COCO polygon 投影至目标 bbox 的 128×128 坐标系。RLE 不在此解码。"""
    polys = ann.get('segmentation')
    if not isinstance(polys, list):
        return None
    x,y,w,h = bbox
    mask = Image.new('1', (MASK_SIZE,MASK_SIZE))
    draw = ImageDraw.Draw(mask)
    valid = False
    for poly in polys:
        if not isinstance(poly,list) or len(poly)<6 or len(poly)%2:
            continue
        pts = [((poly[i]-x)*MASK_SIZE/w, (poly[i+1]-y)*MASK_SIZE/h)
               for i in range(0,len(poly),2)]
        if not all(math.isfinite(v) for pair in pts for v in pair):
            continue
        draw.polygon(pts, fill=255)
        valid = True
    return mask if valid else None


def mask_count(mask):
    return sum(mask.histogram()[1:])  # count all nonzero pixels


def convex_hull(points):
    """Andrew monotone chain."""
    points=sorted(set(points))
    def cross(o,a,b):
        return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])
    if len(points)<=1:
        return points
    lo,hi=[],[]
    for seq,part in ((points,lo),(reversed(points),hi)):
        for pt in seq:
            while len(part)>=2 and cross(part[-2],part[-1],pt)<=0:
                part.pop()
            part.append(pt)
    return lo[:-1]+hi[:-1]


def mask_shape(mask):
    """可见轮廓凸包填充率及最大八连通分量占比。"""
    n=MASK_SIZE
    data=bytearray(1 if v else 0 for v in mask.convert('L').tobytes())
    total=sum(data)
    if not total:
        raise Reject('empty_segmentation')
    # 每行最左和最右的前景足以确定凸包。
    points=[]
    for y in range(n):
        row=data[y*n:(y+1)*n]
        if 1 in row:
            points.extend(((row.index(1),y),(n-1-row[::-1].index(1),y)))
    hull=convex_hull(points)
    if len(hull)<3:
        raise Reject('degenerate_segmentation')
    hm=Image.new('1',(n,n))
    ImageDraw.Draw(hm).polygon(hull,fill=255)
    solidity=total/max(total,mask_count(hm))
    largest=0
    for i in range(n*n):
        if not data[i]:
            continue
        data[i]=0
        stack=[i]
        size=0
        while stack:
            j=stack.pop(); size+=1
            yy,xx=divmod(j,n)
            for ny in range(max(0,yy-1),min(n,yy+2)):
                for nx in range(max(0,xx-1),min(n,xx+2)):
                    k=ny*n+nx
                    if data[k]:
                        data[k]=0; stack.append(k)
        largest=max(largest,size)
    return solidity,largest/total


def occlusion_checks(ann, others, bbox, args):
    """启发式质量指标，不是实际遮挡比例（COCO 无完整隐藏轮廓）。"""
    x,y,w,h=bbox
    fill=min(1.0,float(ann['area'])/(w*h))
    metrics={'bbox_fill':round(fill,6)}
    if fill < args.min_mask_fill:
        raise Reject('low_mask_fill',f'{fill:.3f} < {args.min_mask_fill}')
    mask=polygon_mask(ann,bbox)
    if mask is None:
        raise Reject('missing_target_polygon')
    solidity,connected=mask_shape(mask)
    metrics.update(solidity=round(solidity,6),connected_ratio=round(connected,6))
    if solidity < args.min_solidity:
        raise Reject('low_solidity',f'{solidity:.3f} < {args.min_solidity}')
    if connected < args.min_connected:
        raise Reject('fragmented_mask',f'{connected:.3f} < {args.min_connected}')
    # 检查目标 bbox 中不属于可见目标、却被其它物体标注覆盖的区域。
    # 这可能是遮挡，也可能是背景/杯把空隙，故只作为保守筛选线索。
    person=Image.new('1',mask.size)
    other=Image.new('1',mask.size)
    for name,a in others:
        if a is ann:
            continue
        ox,oy,ow,oh=map(float,a['bbox'])
        if min(x+w,ox+ow)<=max(x,ox) or min(y+h,oy+oh)<=max(y,oy):
            continue
        om=polygon_mask(a,bbox)
        if om is None:
            # crowd RLE 不猜测遮挡面积；缺少多边形时跳过此项。
            continue
        if name=='person':
            person=ImageChops.logical_or(person,om)
        else:
            other=ImageChops.logical_or(other,om)
    outside=ImageChops.invert(mask)
    person_ratio=mask_count(ImageChops.logical_and(outside,person))/(MASK_SIZE**2)
    other_ratio=mask_count(ImageChops.logical_and(outside,other))/(MASK_SIZE**2)
    metrics.update(person_overlap=round(person_ratio,6),other_overlap=round(other_ratio,6))
    if person_ratio > args.max_person_overlap:
        raise Reject('suspected_person_occlusion',f'{person_ratio:.3f} > {args.max_person_overlap}')
    if other_ratio > args.max_other_overlap:
        raise Reject('suspected_object_occlusion',f'{other_ratio:.3f} > {args.max_other_overlap}')
    return metrics


def choose_crop(anns, label, width, height, args):
    """计数在原图上完成；只有一个可靠目标才允许裁剪。"""
    others = anns
    anns = [(name,a) for name,a in anns if name in (*CLASSES, 'wine glass')]
    if any(a.get('iscrowd', 0) for _, a in anns):
        raise Reject('crowd')
    if len(anns) != 1:
        raise Reject('multiple_targets' if len(anns) > 1 else 'no_target')
    name, ann = anns[0]
    if name != label:
        raise Reject('wrong_or_ambiguous_class')
    x, y, w, h = map(float, ann['bbox'])
    area = float(ann.get('area', 0))
    if not all(math.isfinite(v) for v in (x, y, w, h, area)) or min(w, h, area) <= 0:
        raise Reject('invalid_annotation')
    if area < args.min_area or area / (width * height) < args.min_ratio:
        raise Reject('small_mask_area')
    if min(w, h) < args.min_short or max(w, h) < args.min_long:
        raise Reject('small_bbox')
    # 靠图像边缘的实例可能已被截断；保守舍弃，不尝试补全物体。
    if x < 1 or y < 1 or x+w > width-1 or y+h > height-1:
        raise Reject('touches_image_edge')
    # 整数外包矩形：保证任何浮点标注边缘都不被向内取整裁掉。
    left, top, right, bottom = math.floor(x), math.floor(y), math.ceil(x+w), math.ceil(y+h)
    bw, bh = right-left, bottom-top
    # 长边目标占正方形裁剪边长的 fill 比例。默认 .80，即约 51 像素。
    side = math.ceil(max(bw, bh) / args.fill)
    # 不拉伸、不给图像添人造背景，也不截断物体。
    if side > min(width, height):
        raise Reject('square_does_not_fit')
    cx, cy = (left+right)/2, (top+bottom)/2
    l = max(0, min(width-side, math.floor(cx-side/2)))
    t = max(0, min(height-side, math.floor(cy-side/2)))
    if not (l <= left < right <= l+side and t <= top < bottom <= t+side):
        raise Reject('crop_would_cut_object')
    if min(w, h) * 64 / side < args.min_final_short:
        raise Reject('too_thin_after_resize')
    metrics = occlusion_checks(ann, others, (x,y,w,h), args)
    return (l, t, l+side, t+side), (x, y, w, h), area, metrics


def preview_sheet(samples, target):
    if not samples:
        return
    cols = 5
    rows = (len(samples)+cols-1)//cols
    sheet = Image.new('RGB', (cols*144, rows*164), 'white')
    draw = ImageDraw.Draw(sheet)
    for i, (path, iid) in enumerate(samples):
        x, y = (i%cols)*144, (i//cols)*164
        with Image.open(path) as im:
            sheet.paste(im.resize((128,128), Image.Resampling.NEAREST).convert('RGB'), (x+8,y+5))
        draw.text((x+8,y+137), f'COCO {iid}', fill='black')
    sheet.save(target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=Path('local/raw_images'))
    p.add_argument('--output', type=Path, default=Path('local/processed_images'))
    p.add_argument('--annotations', type=Path, default=Path('local/coco_cache/annotations_trainval2017.zip'), help='COCO 官方 ZIP 或对应 split 的 instances JSON')
    p.add_argument('--min-area', type=float, default=1500, help='目标分割面积最少像素数（默认1500）')
    p.add_argument('--min-ratio', type=float, default=.015, help='目标分割面积占原图比例（默认0.015）')
    p.add_argument('--min-short', type=float, default=24, help='原始边界框最短边像素数（默认24）')
    p.add_argument('--min-long', type=float, default=64, help='原始边界框最长边像素数（默认64）')
    p.add_argument('--min-final-short', type=float, default=6, help='转换后边界框最短边像素数（默认6）')
    p.add_argument('--fill', type=float, default=.80, help='目标长边占裁剪图边长比例（默认0.80）')
    p.add_argument('--min-mask-fill', type=float, default=.55, help='可见分割面积/bbox 面积下限（默认0.55）')
    p.add_argument('--min-solidity', type=float, default=.82, help='可见轮廓面积/凸包面积下限（默认0.82）')
    p.add_argument('--min-connected', type=float, default=.90, help='最大连通区域占可见轮廓比例下限（默认0.90）')
    p.add_argument('--max-person-overlap', type=float, default=.12, help='人体多边形覆盖 bbox 内非目标区域上限（默认0.12）')
    p.add_argument('--max-other-overlap', type=float, default=.25, help='其它物体多边形覆盖 bbox 内非目标区域上限（默认0.25）')
    p.add_argument('--exclude-ids', type=int, nargs='+', default=[], help='人工排除的 COCO 图像 ID，以空格分隔')
    p.add_argument('--limit', type=int, default=0, help='每类最多保留多少张；0=不限')
    p.add_argument('--preview-count', type=int, default=50, help='每类预览图最多显示多少样本；0=不生成')
    args = p.parse_args()
    if not (0 < args.fill < 1 and 0 <= args.min_ratio <= 1 and min(args.min_area,args.min_short,args.min_long,args.min_final_short)>0 and args.min_final_short <= 64 and args.limit>=0 and args.preview_count>=0):
        p.error('检查阈值、fill (0,1)、limit/preview-count (>=0)')
    if not all(0 <= v <= 1 for v in (args.min_mask_fill,args.min_solidity,args.min_connected,args.max_person_overlap,args.max_other_overlap)):
        p.error('遮挡筛选阈值必须在 [0,1] 内')
    excluded = set(args.exclude_ids)
    manifest = args.input / 'manifest.csv'
    if not manifest.is_file() or not args.annotations.is_file():
        p.error(f'需要原下载清单 {manifest} 和完整标注 {args.annotations}，不能只凭单个 bbox 判断多个物体')
    src, dst = args.input.resolve(), args.output.resolve()
    if src == dst or src in dst.parents or dst in src.parents:
        p.error('输入输出目录不能相同或相互包含')
    if dst.exists() and any(dst.iterdir()):
        p.error('输出目录非空，请使用新的 --output，避免混入旧样本')
    with manifest.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not {'label','file','image_id','split'}.issubset(reader.fieldnames or []):
            p.error('manifest.csv 缺少 label/file/image_id/split')
        rows = [r for r in reader if r['label'] in CLASSES]
    if not rows:
        p.error('清单中没有 bottle/cup 样本')
    wanted = defaultdict(set)
    for row in rows:
        if row['split'] not in SPLITS:
            p.error(f'不支持 split: {row["split"]}')
        wanted[row['split']].add(int(row['image_id']))
    if args.annotations.suffix.lower()=='.json' and len(wanted)>1:
        p.error('单个 JSON 只支持一个 split；混合输入请用官方 ZIP')
    indexes = {}
    for split, ids in wanted.items():
        print(f'读取 {split} 完整 COCO 标注……', flush=True)
        indexes[split] = load_index(args.annotations, split, ids)
    dst.mkdir(parents=True, exist_ok=True)
    for c in CLASSES:
        (dst/c).mkdir(exist_ok=True)
    (dst/'settings.json').write_text(json.dumps({k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}, ensure_ascii=False, indent=2), encoding='utf-8')
    counts, rejected, errors = Counter(), Counter(), 0
    previews = defaultdict(list)
    seen = set()
    start = datetime.now()
    serial = 0
    fields = ['label','source','image_id','split','output','scene','bbox_xywh','mask_area','mask_ratio','crop_ltrb','source_url','license_id','license_name','license_url','lighting','source_type','bbox_fill','solidity','connected_ratio','person_overlap','other_overlap']
    with (dst/'manifest.csv').open('w',encoding='utf-8',newline='') as good, (dst/'rejected.csv').open('w',encoding='utf-8',newline='') as bad:
        gw, rw = csv.DictWriter(good,fieldnames=fields), csv.writer(bad)
        gw.writeheader(); rw.writerow(['label','source','image_id','split','reason','detail'])
        for row in rows:
            label, split, iid = row['label'], row['split'], int(row['image_id'])
            if args.limit and counts[label]>=args.limit:
                continue
            target = None
            try:
                if iid in excluded:
                    raise Reject('manual_exclusion')
                rel = Path(row['file'])
                path = (src/rel).resolve()
                if rel.is_absolute() or '..' in rel.parts or not rel.parts or rel.parts[0]!=label or not path.is_relative_to(src):
                    raise ValueError('unsafe manifest path')
                if (split,iid) in seen:
                    raise Reject('duplicate_source')
                seen.add((split,iid))
                images, anns = indexes[split]
                if iid not in images:
                    raise ValueError('image_id missing in annotation file (check split)')
                meta = images[iid]
                w,h = int(meta['width']),int(meta['height'])
                crop,bbox,area,metrics = choose_crop(anns.get(iid,[]),label,w,h,args)
                with Image.open(path) as im:
                    # COCO 框基于原 JPEG 像素坐标，不额外做 EXIF 旋转。
                    if im.size != (w,h):
                        raise ValueError(f'JPEG size {im.size} differs from COCO {(w,h)}')
                    # 拒绝方向不正常的 EXIF，避免潜在的坐标和视角不一致。
                    if im.getexif().get(274,1) != 1:
                        raise Reject('nonstandard_exif_orientation')
                    gray = im.crop(crop).convert('L').resize((64,64),Image.Resampling.LANCZOS)
                    payload = gray.tobytes()
                blob = HEADER + payload
                if len(blob)!=4109:
                    raise ValueError('PGM length is not 4109')
                # 模拟项目文件命名；这是转换时间，不是原照片拍摄时间。
                stamp = (start+timedelta(microseconds=serial)).strftime('%Y%m%d-%H%M%S-%f')
                serial += 1
                scene = f'coco-{split}-{iid:012d}'
                target = dst/label/f'{stamp}.pgm'
                target.parent.mkdir(parents=True,exist_ok=True)
                with target.open('xb') as f:
                    f.write(blob)
                gw.writerow({'label':label,'source':str(rel),'image_id':iid,'split':split,'output':str(target.relative_to(dst)),'scene':scene,'bbox_xywh':json.dumps(bbox),'mask_area':area,'mask_ratio':round(area/(w*h),6),'crop_ltrb':json.dumps(crop),'source_url':row.get('source_url',''),'license_id':row.get('license_id',''),'license_name':row.get('license_name',''),'license_url':row.get('license_url',''),'lighting':'unknown','source_type':'coco_web_crop',**metrics})
                counts[label]+=1
                if len(previews[label])<args.preview_count:
                    previews[label].append((target,iid))
            except Reject as exc:
                rejected[str(exc)]+=1
                rw.writerow([label,row['file'],iid,split,str(exc),exc.detail])
            except Exception as exc:
                errors+=1
                if target is not None:
                    target.unlink(missing_ok=True)
                rw.writerow([label,row['file'],iid,split,'error',str(exc)])
                print(f'[ERROR] {row["file"]}: {exc}',file=sys.stderr)
    for label,samples in previews.items():
        preview_sheet(samples,dst/f'preview_{label}.png')
    print('保留:', {c:counts[c] for c in CLASSES})
    print('舍弃:', dict(rejected), '错误:',errors)
    print('输出:',dst)
    print('检查 preview_bottle.png / preview_cup.png 和 rejected.csv')
    if any(counts[c]==0 for c in CLASSES):
        print('警告：至少一个类别没有保留样本，请检查拒绝原因或补充数据。',file=sys.stderr)
    return int(errors>0 or any(counts[c]==0 for c in CLASSES))


if __name__=='__main__':
    raise SystemExit(main())
