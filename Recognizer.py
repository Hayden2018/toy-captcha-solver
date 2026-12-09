import argparse
from pathlib import Path

import torch

from CaptchaReducer import CaptchaReducer
from DataProcessing import PROJECT_DIR, decode_label, show
from Models import Classifier, Encoder

_DEFAULT_WEIGHTS = PROJECT_DIR / 'captcha_solver.pt'
_DEFAULT_BG = PROJECT_DIR / 'background.png'

_MODEL_CACHE = {}


def _load_models(weights_path=_DEFAULT_WEIGHTS, bg_path=_DEFAULT_BG):
    key = (str(weights_path), str(bg_path))
    if key not in _MODEL_CACHE:
        ckpt = torch.load(weights_path, map_location='cpu', weights_only=True)
        encoder = Encoder().eval()
        classifier = Classifier().eval()
        encoder.load_state_dict(ckpt['encoder'])
        classifier.load_state_dict(ckpt['classifier'])
        reducer = CaptchaReducer(bg_path)
        _MODEL_CACHE[key] = (encoder, classifier, reducer)
    return _MODEL_CACHE[key]


def getIMG(path, bg_path=_DEFAULT_BG):
    _, _, reducer = _load_models(_DEFAULT_WEIGHTS, bg_path)
    return reducer(path)


def recognize(x, weights_path=_DEFAULT_WEIGHTS):
    """Recognize a reduced 50x200 CAPTCHA image (tensor or numpy array) and return a 5-char string."""
    encoder, classifier, _ = _load_models(weights_path)
    tensor = torch.as_tensor(x, dtype=torch.float32)
    if tensor.max() > 1.0:
        tensor = tensor / 255.0
    tensor = tensor.view(1, 1, 50, 200)
    with torch.no_grad():
        logits = classifier(encoder(tensor))
        preds = logits.argmax(dim=1).view(5)
    return decode_label(preds.tolist())


def main():
    parser = argparse.ArgumentParser(description='Recognize a single 5-character CAPTCHA image.')
    parser.add_argument('image', nargs='?', type=Path, default=PROJECT_DIR / 'captcha.png', help='Path to CAPTCHA PNG')
    parser.add_argument('--weights', type=Path, default=_DEFAULT_WEIGHTS, help='Path to saved .pt weights')
    parser.add_argument('--no-show', action='store_true', help='Skip matplotlib visualization window')
    args = parser.parse_args()

    reduced = getIMG(args.image)
    prediction = recognize(reduced, weights_path=args.weights)
    print(f'{args.image.name} -> {prediction}')
    if not args.no_show:
        show(reduced, title=f'Predicted: {prediction}')


if __name__ == '__main__':
    main()
