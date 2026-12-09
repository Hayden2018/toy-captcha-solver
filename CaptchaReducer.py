from pathlib import Path
import numpy as np
from PIL import Image


class CaptchaReducer:
    """Removes dark crossing lines and static background from 50x200 RGB CAPTCHAs,
    returning a 50x200 uint8 binary image (0 = background, 255 = foreground)."""

    def __init__(self, bg, line_threshold=10, bg_threshold=10):
        self.bg = np.asarray(Image.open(bg).convert('RGB'), dtype=np.int16)
        self.line_threshold = line_threshold
        self.bg_threshold = bg_threshold

    def __call__(self, image_or_path, save_in_place=False):
        if isinstance(image_or_path, np.ndarray):
            rgb = np.asarray(image_or_path, dtype=np.int16)
            if rgb.ndim == 3 and rgb.shape[2] == 4:
                rgb = rgb[:, :, :3]
            return self.reduce_rgb(rgb)

        if isinstance(image_or_path, Image.Image):
            rgb = np.asarray(image_or_path.convert('RGB'), dtype=np.int16)
            return self.reduce_rgb(rgb)

        path = Path(image_or_path)
        with Image.open(path) as im:
            rgb = np.asarray(im.convert('RGB'), dtype=np.int16)
        reduced = self.reduce_rgb(rgb)
        if save_in_place:
            Image.fromarray(reduced, mode='L').save(path)
            print('Saved as:', path)
        return reduced

    def remove_line(self, captcha_rgb):
        """Replace dark line pixels and their 8-connected neighbors with white (255)."""
        t = self.line_threshold
        is_black = (
            (np.abs(captcha_rgb[:, :, 0]) < t)
            & (np.abs(captcha_rgb[:, :, 1]) < t)
            & (np.abs(captcha_rgb[:, :, 2]) < t)
        )
        # Only interior black pixels trigger neighbor dilation (matching original bounds)
        interior = np.zeros_like(is_black)
        interior[1:-1, 1:-1] = is_black[1:-1, 1:-1]

        near_black = is_black.copy()
        h, w = is_black.shape
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ys = slice(max(0, -dy), h - max(0, dy))
                xs = slice(max(0, -dx), w - max(0, dx))
                yd = slice(max(0, dy), h - max(0, -dy))
                xd = slice(max(0, dx), w - max(0, -dx))
                near_black[yd, xd] |= interior[ys, xs]

        cleaned = captcha_rgb.copy()
        cleaned[near_black] = 255
        return cleaned

    def remove_background(self, captcha_rgb):
        """Mask white and background-matching pixels to black (0), text to white (255)."""
        t = self.bg_threshold
        is_white = (
            (np.abs(captcha_rgb[:, :, 0] - 255) < t)
            & (np.abs(captcha_rgb[:, :, 1] - 255) < t)
            & (np.abs(captcha_rgb[:, :, 2] - 255) < t)
        )
        is_bg = (
            (np.abs(captcha_rgb[:, :, 0] - self.bg[:, :, 0]) < t)
            & (np.abs(captcha_rgb[:, :, 1] - self.bg[:, :, 1]) < t)
            & (np.abs(captcha_rgb[:, :, 2] - self.bg[:, :, 2]) < t)
        )
        return np.where(is_white | is_bg, 0, 255).astype(np.uint8)

    def reduce_rgb(self, captcha_rgb):
        cleaned = self.remove_line(captcha_rgb)
        return self.remove_background(cleaned)
