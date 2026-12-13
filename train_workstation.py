#!/usr/bin/env python3
"""Train the repository's unmodified WorkstationCNN on merged PGM images (CPU)."""
import argparse
import csv
import json
import random
import hashlib
from collections import Counter
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from edge.rk3588.workstation.model import WorkstationCNN, CLASS_NAMES, IMAGE_SIZE

HEADER = b'P5\n64 64\n255\n'


def load_data(root):
    with (root / 'manifest.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    images = {'train': [], 'val': []}; labels = {'train': [], 'val': []}
    groups = {}; hashes = set()
    for r in rows:
        c, s = r['label'], r['subset']; path = root / r['file']
        if c not in CLASS_NAMES or s not in images or int(r['label_id']) != CLASS_NAMES.index(c):
            raise ValueError(f'Invalid label or subset: {r}')
        if Path(r['file']).parent != Path(c):
            raise ValueError(f'Class/path mismatch: {path}')
        if r['group'] in groups and groups[r['group']] != s:
            raise ValueError(f'Source group leakage: {r["group"]}')
        groups[r['group']] = s
        raw = path.read_bytes()
        if not raw.startswith(HEADER) or len(raw) != 4109:
            raise ValueError(f'Invalid PGM: {path}')
        digest = hashlib.sha256(raw[len(HEADER):]).hexdigest()
        if digest in hashes or digest != r['sha256']:
            raise ValueError(f'Duplicate or changed image: {path}')
        hashes.add(digest)
        images[s].append(torch.tensor(list(raw[len(HEADER):]), dtype=torch.float32).reshape(1,64,64) / 255.)
        labels[s].append(CLASS_NAMES.index(c))
    datasets = {}
    for s in images:
        if set(labels[s]) != set(range(len(CLASS_NAMES))):
            raise ValueError(f'Missing classes in {s}')
        datasets[s] = TensorDataset(torch.stack(images[s]), torch.tensor(labels[s],dtype=torch.long))
    return datasets


@torch.inference_mode()
def evaluate(model, loader):
    model.eval(); cm = torch.zeros((3,3), dtype=torch.long); total_loss = 0.; n = 0
    for x, y in loader:
        logits = model(x); pred = logits.argmax(dim=1)
        cm += torch.bincount(y*3+pred, minlength=9).reshape(3,3)
        total_loss += nn.functional.cross_entropy(logits, y, reduction='sum').item(); n += len(y)
    recalls = (cm.diag().float()/cm.sum(1).clamp_min(1)).tolist()
    return {'loss':total_loss/n,'accuracy':cm.diag().sum().item()/n,
            'balanced_accuracy':sum(recalls)/3,'recall':dict(zip(CLASS_NAMES,recalls)),
            'confusion_matrix':cm.tolist()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=Path('local/workstation-dataset'))
    p.add_argument('--checkpoint',type=Path,default=Path('local/workstation-trained.pt'))
    p.add_argument('--report-dir',type=Path,default=Path('local/workstation-training'))
    p.add_argument('--epochs',type=int,default=50)
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--unweighted',action='store_true')
    a = p.parse_args()
    if a.epochs<1 or a.batch_size<1 or a.lr<=0 or a.threads<1:
        p.error('Training parameters must be positive.')
    if a.checkpoint.exists() or a.report_dir.exists():
        p.error('Checkpoint/report already exists; choose new --checkpoint and --report-dir.')
    if tuple(CLASS_NAMES)!=('empty','bottle','cup') or IMAGE_SIZE!=64:
        raise ValueError('Repository model interface changed.')
    random.seed(a.seed); torch.manual_seed(a.seed); torch.set_num_threads(a.threads)
    sets = load_data(a.dataset)
    train = DataLoader(sets['train'],batch_size=a.batch_size,shuffle=True,generator=torch.Generator().manual_seed(a.seed))
    train_eval = DataLoader(sets['train'],batch_size=a.batch_size)
    val = DataLoader(sets['val'],batch_size=a.batch_size)
    counts = torch.bincount(sets['train'].tensors[1],minlength=3)
    weights = counts.sum()/(3*counts.float())
    criterion = nn.CrossEntropyLoss(weight=None if a.unweighted else weights)
    model = WorkstationCNN(); optimizer = torch.optim.Adam(model.parameters(),lr=a.lr)
    a.checkpoint.parent.mkdir(parents=True,exist_ok=True); a.report_dir.mkdir(parents=True,exist_ok=False)
    print('Class order:', CLASS_NAMES, 'train counts:',counts.tolist(),'val counts:',torch.bincount(sets['val'].tensors[1],minlength=3).tolist())
    print('Class weights:', None if a.unweighted else weights.tolist())
    best = (-1.,float('-inf')); best_epoch=0
    with (a.report_dir/'history.csv').open('w',newline='',encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['epoch','train_loss','train_accuracy','val_loss','val_accuracy','val_balanced_accuracy'])
        for epoch in range(1,a.epochs+1):
            model.train()
            for x,y in train:
                optimizer.zero_grad(); loss=criterion(model(x),y); loss.backward(); optimizer.step()
            tr=evaluate(model,train_eval); va=evaluate(model,val)
            w.writerow([epoch,tr['loss'],tr['accuracy'],va['loss'],va['accuracy'],va['balanced_accuracy']]); f.flush()
            print(f"Epoch {epoch:03d} | train loss {tr['loss']:.4f} acc {tr['accuracy']:.1%} | val loss {va['loss']:.4f} acc {va['accuracy']:.1%} balanced {va['balanced_accuracy']:.1%}")
            score=(va['balanced_accuracy'],-va['loss'])
            if score>best:
                best=score; best_epoch=epoch; torch.save(model.state_dict(),a.checkpoint)
    model.load_state_dict(torch.load(a.checkpoint,map_location='cpu',weights_only=True)); result=evaluate(model,val)
    result.update(best_epoch=best_epoch,classes=list(CLASS_NAMES),train_counts=counts.tolist(),
                  val_counts=torch.bincount(sets['val'].tensors[1],minlength=3).tolist(),
                  class_weights=None if a.unweighted else weights.tolist(),seed=a.seed,epochs=a.epochs,
                  batch_size=a.batch_size,lr=a.lr,checkpoint=str(a.checkpoint),dataset=str(a.dataset))
    (a.report_dir/'validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('Best epoch:',best_epoch,'validation accuracy:',f"{result['accuracy']:.1%}",'balanced:',f"{result['balanced_accuracy']:.1%}")
    print('Confusion matrix (rows actual, columns predicted):')
    print('             empty bottle cup')
    for c,row in zip(CLASS_NAMES,result['confusion_matrix']):
        print(f'{c:>10}:',row)
    print('Per-class recall:',result['recall']); print('Checkpoint:',a.checkpoint)

if __name__=='__main__':
    main()
