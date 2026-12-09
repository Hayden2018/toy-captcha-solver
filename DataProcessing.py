from pathlib import Path
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from CaptchaReducer import CaptchaReducer
from Generator.captcha_generator import CaptchaSynthesizer

PROJECT_DIR = Path(__file__).resolve().parent

CHAR_TO_IDX = {
    'a': 0, 'b': 1, 'c': 2, 'd': 3, 'e': 4, 'f': 5, 'g': 6, 'h': 7, 'i': 8,
    'j': 9, 'k': 10, 'l': 11, 'm': 12, 'n': 13, 'o': 14, 'p': 15, 'q': 16,
    'r': 17, 's': 18, 't': 19, 'u': 20, 'v': 21, 'w': 22, 'x': 23, 'y': 24,
    'z': 25, '0': 26, '1': 27, '2': 28, '3': 29, '4': 30, '5': 31, '6': 32,
    '7': 33, '8': 34, '9': 35,
}
IDX_TO_CHAR = {v: k for k, v in CHAR_TO_IDX.items()}
ref = CHAR_TO_IDX  # Backward-compatible alias


def encode_label(text):
    return torch.tensor([CHAR_TO_IDX[c] for c in text], dtype=torch.long)


def decode_label(indices):
    return ''.join(IDX_TO_CHAR[int(i)] for i in indices)


def _random_shift(binary_img, max_shift_y=2, max_shift_x=3):
    dy = random.randint(-max_shift_y, max_shift_y)
    dx = random.randint(-max_shift_x, max_shift_x)
    if dy == 0 and dx == 0:
        return binary_img
    h, w = binary_img.shape
    shifted = np.zeros_like(binary_img)
    ys = slice(max(0, -dy), h - max(0, dy))
    xs = slice(max(0, -dx), w - max(0, dx))
    yd = slice(max(0, dy), h - max(0, -dy))
    xd = slice(max(0, dx), w - max(0, -dx))
    shifted[yd, xd] = binary_img[ys, xs]
    return shifted


class SyntheticCaptchaDataset(Dataset):
    """Generates and reduces synthetic 50x200 CAPTCHAs directly in memory (no disk cache)."""

    def __init__(self, num_samples=40000, background_path=None, jitter=True):
        self.num_samples = num_samples
        self.jitter = jitter
        bg = Path(background_path) if background_path is not None else PROJECT_DIR / 'background.png'
        self.synth = CaptchaSynthesizer()
        self.reducer = CaptchaReducer(bg)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        rgb_img, text = self.synth.generate(jitter=self.jitter)
        reduced = self.reducer(rgb_img)
        tensor = torch.from_numpy(reduced).unsqueeze(0).float() / 255.0
        return tensor, encode_label(text)


class RealCaptchaDataset(Dataset):
    """Loads manually labeled 5-character PNG CAPTCHAs directly from Raw/ with a
    deterministic seeded random split (train / val / test) to prevent alphabetical bias."""

    def __init__(
        self,
        split='all',
        raw_dir=None,
        background_path=None,
        val_size=60,
        test_size=100,
        seed=42,
        augment=False,
    ):
        raw_root = Path(raw_dir) if raw_dir is not None else PROJECT_DIR / 'Raw'
        bg = Path(background_path) if background_path is not None else PROJECT_DIR / 'background.png'
        if not raw_root.is_dir():
            raise FileNotFoundError(f'Real CAPTCHA directory not found: {raw_root}')

        valid_files = [
            p for p in sorted(raw_root.glob('*.png'))
            if len(p.stem) == 5 and all(c in CHAR_TO_IDX for c in p.stem.lower())
        ]
        rng = random.Random(seed)
        shuffled = list(valid_files)
        rng.shuffle(shuffled)

        test_files = shuffled[:test_size]
        val_files = shuffled[test_size:test_size + val_size]
        train_files = shuffled[test_size + val_size:]

        splits = {
            'train': train_files,
            'val': val_files,
            'test': test_files,
            'all': valid_files,
        }
        if split not in splits:
            raise ValueError(f"Unknown split '{split}'; expected one of {list(splits)}")

        self.files = splits[split]
        self.augment = augment
        self.reducer = CaptchaReducer(bg)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        reduced = self.reducer(path)
        if self.augment:
            reduced = _random_shift(reduced)
        tensor = torch.from_numpy(reduced).unsqueeze(0).float() / 255.0
        return tensor, encode_label(path.stem.lower())


def show(img, title=None):
    plt.figure()
    if title:
        plt.title(title)
    if img.ndim == 2:
        plt.imshow(img, cmap='gray')
    else:
        plt.imshow(img)
    plt.axis('off')
    plt.show()


def ToArray(x, type=0):
    x = x.cpu().detach()
    if type == 'image':
        if len(x.shape) == 3:
            x = x.permute(1, 2, 0)
        elif len(x.shape) == 4:
            x = x.permute(0, 2, 3, 1)
    if type == 'label':
        x = x.argmax(dim=-3)
    return x.numpy()
