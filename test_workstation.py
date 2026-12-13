#!/usr/bin/env python3
"""Evaluate trained WorkstationCNN on independent STM32 PGM captures."""
import argparse
import csv
from pathlib import Path
import torch
from edge.rk3588.workstation.model import WorkstationCNN, CLASS_NAMES, IMAGE_SIZE

HEADER = b'P5\n64 64\n255\n'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, default=Path('local/workstation-real-test'))
    p.add_argument('--checkpoint', type=Path, default=Path('local/workstation-trained.pt'))
    p.add_argument('--report', type=Path, default=Path('local/workstation-real-test-results.csv'))
    args = p.parse_args()
    classes = tuple(CLASS_NAMES)
    if classes != ('empty', 'bottle', 'cup') or IMAGE_SIZE != 64:
        p.error('Unexpected model interface.')
    torch.set_num_threads(4)
    model = WorkstationCNN()
    model.load_state_dict(torch.load(args.checkpoint, map_location='cpu', weights_only=True))
    model.eval()
    samples = []
    for actual, label in enumerate(classes):
        paths = sorted(f for f in (args.dataset / label).rglob('*.pgm') if f.name != 'last.pgm')
        if not paths:
            p.error(f'No archived PGM images for {label}')
        samples.extend((actual, f) for f in paths)
    cm = torch.zeros((3, 3), dtype=torch.int64)
    rows = []
    with torch.inference_mode():
        for actual, path in samples:
            raw = path.read_bytes()
            if len(raw) != 4109 or not raw.startswith(HEADER):
                raise ValueError(f'Invalid PGM: {path}')
            image = torch.tensor(list(raw[len(HEADER):]), dtype=torch.float32).reshape(1, 1, 64, 64) / 255.
            logits = model(image)[0]
            probs = logits.softmax(dim=0)
            pred = int(probs.argmax())
            cm[actual, pred] += 1
            rows.append([str(path.relative_to(args.dataset)), classes[actual], classes[pred], int(actual == pred), *logits.tolist(), *probs.tolist()])
            print(f'{path.relative_to(args.dataset)}: {classes[actual]} -> {classes[pred]} ({probs[pred]:.1%}) {"OK" if actual == pred else "WRONG"}')
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['file', 'actual', 'predicted', 'correct', *[f'logit_{c}' for c in classes], *[f'prob_{c}' for c in classes]])
        writer.writerows(rows)
    recall = cm.diag().float() / cm.sum(1)
    print('\nConfusion matrix (rows actual, columns predicted):')
    print('           empty bottle cup')
    for label, row, r in zip(classes, cm.tolist(), recall.tolist()):
        print(f'{label:>10}: {row} | recall={r:.1%}')
    print(f'Accuracy: {cm.diag().sum().item()}/{len(samples)} = {cm.diag().sum().item()/len(samples):.1%}')
    print(f'Balanced accuracy: {recall.mean().item():.1%}')
    print(f'Report: {args.report}')


if __name__ == '__main__':
    main()
