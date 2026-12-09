import argparse
from pathlib import Path
from random import choice, randint

from PIL import Image, ImageDraw, ImageFont

DATA_DIR = Path(__file__).resolve().parent / 'data'
WORD_LIST = '23456789abcdefghkmnprwxy'
TEXT_COLORS = [
    (130, 130, 255, 191),  # Blue
    (20, 20, 20, 170),     # Dark gray / black
]


class Line:
    """Applies a randomly flipped crossing line overlay onto an RGBA CAPTCHA."""

    def __init__(self, image):
        self.vflip = randint(0, 1)
        self.hflip = randint(0, 1)
        self.image = image

    def draw(self, image):
        overlay = self.image
        if self.vflip:
            overlay = overlay.transpose(Image.FLIP_TOP_BOTTOM)
        if self.hflip:
            overlay = overlay.transpose(Image.FLIP_LEFT_RIGHT)
        return Image.alpha_composite(image, overlay)


class CaptchaText:
    """Draws hollow outlined 5-character CAPTCHA text onto an RGBA canvas."""

    def __init__(self, text, font, colour, x_offset=11, y_offset=5):
        self.text = text
        self.font = font
        self.colour = colour
        self.x_offset = x_offset
        self.y_offset = y_offset

    def draw(self, image):
        layer = Image.new('RGBA', (200, 50), (0, 0, 0, 0))
        draw_canvas = ImageDraw.Draw(layer)

        bbox = self.font.getbbox(self.text)
        x = self.x_offset
        y = self.y_offset - bbox[1]

        # Draw 1-px outline in all four diagonal offsets, then hollow out the center
        draw_canvas.text((x - 1, y - 1), self.text, fill=self.colour, font=self.font)
        draw_canvas.text((x + 1, y - 1), self.text, fill=self.colour, font=self.font)
        draw_canvas.text((x - 1, y + 1), self.text, fill=self.colour, font=self.font)
        draw_canvas.text((x + 1, y + 1), self.text, fill=self.colour, font=self.font)
        draw_canvas.text((x, y), self.text, fill=(0, 0, 0, 0), font=self.font)

        return Image.alpha_composite(image, layer)


class CaptchaSynthesizer:
    """In-memory synthetic CAPTCHA generator preloading fonts, lines, and background."""

    def __init__(self, data_dir=None, font_size=45):
        root = Path(data_dir) if data_dir is not None else DATA_DIR
        self.background = Image.open(root / 'background.png').convert('RGBA')
        self.fonts = [
            ImageFont.truetype(str(p), font_size)
            for p in sorted((root / 'fonts').iterdir())
            if p.suffix.lower() == '.ttf'
        ]
        self.lines = [
            Image.open(p).convert('RGBA')
            for p in sorted((root / 'line').iterdir())
            if p.suffix.lower() == '.png'
        ]
        if not self.fonts or not self.lines:
            raise FileNotFoundError(f'Missing font or line assets in {root}')

    def generate(self, text=None, jitter=True):
        if text is None:
            text = ''.join(choice(WORD_LIST) for _ in range(5))

        captcha = Image.alpha_composite(Image.new('RGBA', (200, 50)), self.background)
        font = choice(self.fonts)
        colour = choice(TEXT_COLORS)
        x_off = 11 + (randint(-2, 2) if jitter else 0)
        y_off = 5 + (randint(-2, 2) if jitter else 0)
        captcha = CaptchaText(text, font, colour, x_offset=x_off, y_offset=y_off).draw(captcha)
        captcha = Line(choice(self.lines)).draw(captcha)
        return captcha.convert('RGB'), text


def captcha_generator(n, out_dir=None):
    save_dir = Path(out_dir) if out_dir is not None else DATA_DIR / 'captcha'
    save_dir.mkdir(parents=True, exist_ok=True)
    synth = CaptchaSynthesizer()
    for i in range(n):
        img, text = synth.generate(jitter=False)
        out_path = save_dir / f'{text}.png'
        img.save(out_path, 'PNG')
        if (i + 1) % 500 == 0 or i + 1 == n:
            print(f'Generated {i + 1}/{n} CAPTCHAs -> {save_dir}')


def main():
    parser = argparse.ArgumentParser(description='Generate synthetic CAPTCHA PNGs.')
    parser.add_argument('-n', type=int, default=100, help='Number of CAPTCHAs to generate')
    parser.add_argument('--out-dir', type=Path, default=DATA_DIR / 'captcha', help='Output directory')
    args = parser.parse_args()
    captcha_generator(args.n, args.out_dir)


if __name__ == '__main__':
    main()
