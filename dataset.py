"""Dataset and transforms for Figaro-1K hair texture classification.

Usage (check that the hair masks have the right polarity, run once):
    python dataset.py --root Figaro1k --csv labels.csv
and open mask_check.png. Column 2 (the mask) should be WHITE on the hair.
If it is white on the background instead, set HAIR_IS_WHITE = False below.
"""
import argparse
import csv
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

CLASSES = ['straight', 'wavy', 'curly', 'kinky']  # Andre Walker types 1-4
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Set to False if mask_check.png shows the mask white on the background.
HAIR_IS_WHITE = True

# none: full image | mask: background set to black | crop: bounding box of hair mask
MASK_MODES = ('none', 'mask', 'crop')


def get_transforms(train, size=224):
    """Train: texture-preserving augmentation. Eval: resize + normalize only."""
    normalize = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if train:
        return T.Compose([
            T.RandomResizedCrop(size, scale=(0.6, 1.0), ratio=(0.8, 1.25)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02),
            T.ToTensor(),
            normalize,
        ])
    return T.Compose([T.Resize((size, size)), T.ToTensor(), normalize])


class HairDataset(Dataset):
    """
    Arg(s):
        root : str
            folder that contains Original/ and GT/ (the inner Figaro1k folder)
        csv_path : str
            labels.csv with columns image, mask, label, class, split
        split : str
            'train', 'val' or 'test'
        transform : callable or None
            applied to the PIL image
        mask_mode : str
            'none', 'mask' or 'crop'
    """

    def __init__(self, root, csv_path, split, transform=None, mask_mode='none'):
        if mask_mode not in MASK_MODES:
            raise ValueError(f'mask_mode must be one of {MASK_MODES}')
        self.root = Path(root)
        self.transform = transform
        self.mask_mode = mask_mode

        with open(csv_path, newline='') as f:
            self.rows = [r for r in csv.DictReader(f) if r['split'] == split]
        if not self.rows:
            raise ValueError(f'No rows with split={split!r} in {csv_path}')

    def __len__(self):
        return len(self.rows)

    @staticmethod
    def load_hair_mask(path, size):
        """Binary mask (mode L, 255 = hair) resized to `size` = (width, height)."""
        mask = Image.open(path).convert('L').resize(size, Image.NEAREST)
        return mask.point(lambda v: 255 if (v > 127) == HAIR_IS_WHITE else 0)

    def __getitem__(self, index):
        row = self.rows[index]
        image = Image.open(self.root / row['image']).convert('RGB')

        if self.mask_mode != 'none':
            hair = self.load_hair_mask(self.root / row['mask'], image.size)
            if self.mask_mode == 'mask':
                image = Image.composite(image, Image.new('RGB', image.size), hair)
            else:  # crop
                box = hair.getbbox()
                if box is not None:  # empty mask: keep the full image
                    image = image.crop(box)

        if self.transform is not None:
            image = self.transform(image)
        return image, int(row['label'])


def check_masks(root, csv_path, out='mask_check.png', thumb=256):
    """One training image per class: image | hair mask used | masked image."""
    dataset = HairDataset(root, csv_path, 'train')
    picks = {}
    for i, row in enumerate(dataset.rows):
        picks.setdefault(int(row['label']), i)
        if len(picks) == len(CLASSES):
            break

    canvas = Image.new('RGB', (thumb * 3, thumb * len(picks)))
    for r, (_, i) in enumerate(sorted(picks.items())):
        row = dataset.rows[i]
        image = Image.open(dataset.root / row['image']).convert('RGB')
        hair = HairDataset.load_hair_mask(dataset.root / row['mask'], image.size)
        masked = Image.composite(image, Image.new('RGB', image.size), hair)
        for c, im in enumerate([image, hair.convert('RGB'), masked]):
            canvas.paste(im.resize((thumb, thumb)), (c * thumb, r * thumb))
    canvas.save(out)
    print(f'Saved {out}: columns are image | hair mask | masked image')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='Figaro1k')
    parser.add_argument('--csv', default='labels.csv')
    parser.add_argument('--out', default='mask_check.png')
    args = parser.parse_args()
    check_masks(args.root, args.csv, args.out)
    for split in ('train', 'val', 'test'):
        print(split, len(HairDataset(args.root, args.csv, split)))
