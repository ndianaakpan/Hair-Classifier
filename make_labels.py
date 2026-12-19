import csv, random, re
from collections import Counter
from pathlib import Path

ROOT = Path('Figaro1k')
CLASSES = ['straight', 'wavy', 'curly', 'kinky']   # Andre Walker types 1-4
FRAMES_PER_CLASS = 150                              # frames 1-150, 151-300, ...
IMG_EXT = {'.jpg', '.jpeg', '.png', '.pbm', '.bmp'}

def frame_number(path):
    m = re.search(r'\d+', path.stem)
    return int(m.group()) if m else None

# Masks, keyed by frame number (frame numbers are unique across splits)
masks = {}
for p in (ROOT / 'GT').rglob('*'):
    if p.is_file() and p.suffix.lower() in IMG_EXT and frame_number(p) is not None:
        masks[frame_number(p)] = p

rows, missing = [], 0
for split in ['Training', 'Testing']:
    for p in sorted((ROOT / 'Original' / split).iterdir()):
        if p.suffix.lower() not in IMG_EXT:
            continue                                # skips .DS_Store etc.
        n = frame_number(p)
        label = (n - 1) // FRAMES_PER_CLASS
        if label > 3:                               # keep only the first four classes
            continue
        if n not in masks:
            missing += 1
        rows.append({'image': str(p.relative_to(ROOT)),
                     'mask': str(masks[n].relative_to(ROOT)) if n in masks else '',
                     'label': label, 'class': CLASSES[label],
                     'split': 'test' if split == 'Testing' else 'train'})

# Take 15% of each class's training images as validation (fixed seed)
rng = random.Random(0)
for label in range(4):
    idx = [i for i, r in enumerate(rows) if r['label'] == label and r['split'] == 'train']
    rng.shuffle(idx)
    for i in idx[:round(0.15 * len(idx))]:
        rows[i]['split'] = 'val'

with open('labels.csv', 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print('images without a mask:', missing)
for split in ['train', 'val', 'test']:
    print(split, {c: sum(1 for r in rows if r['split'] == split and r['class'] == c) for c in CLASSES})