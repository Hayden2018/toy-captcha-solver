import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from DataProcessing import PROJECT_DIR, RealCaptchaDataset, decode_label
from Models import Classifier, Decoder, Encoder


def main():
    parser = argparse.ArgumentParser(description='Evaluate saved CAPTCHA solver .pt weights on held-out Raw/ PNGs.')
    parser.add_argument('--weights', type=Path, default=PROJECT_DIR / 'captcha_solver.pt', help='Saved .pt checkpoint path')
    parser.add_argument('--split', choices=['test', 'val', 'all'], default='test', help='Dataset split to evaluate')
    parser.add_argument('--show-samples', type=int, default=5, help='Number of sample predictions to print')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(args.weights, map_location=device, weights_only=True)

    encoder = Encoder().to(device).eval()
    classifier = Classifier().to(device).eval()
    decoder = Decoder().to(device).eval()
    encoder.load_state_dict(ckpt['encoder'])
    classifier.load_state_dict(ckpt['classifier'])
    decoder.load_state_dict(ckpt['decoder'])

    dataset = RealCaptchaDataset(split=args.split, augment=False)
    loader = DataLoader(dataset, batch_size=32, shuffle=False)

    char_correct = 0
    char_total = 0
    full_correct = 0
    full_total = 0
    samples = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = classifier(encoder(x))
            preds = logits.argmax(dim=1)
            matches = (preds == y)
            char_correct += matches.sum().item()
            char_total += y.numel()
            full_correct += matches.all(dim=1).sum().item()
            full_total += y.size(0)
            for gt, pr in zip(y.cpu().tolist(), preds.cpu().tolist()):
                if len(samples) < args.show_samples:
                    samples.append((decode_label(gt), decode_label(pr)))

    print(
        f'Evaluated {args.weights.name} on split="{args.split}" (n={full_total}, {device}):\n'
        f'  Per-character accuracy : {char_correct / max(char_total, 1):.4f} ({char_correct}/{char_total})\n'
        f'  Full-CAPTCHA accuracy  : {full_correct / max(full_total, 1):.4f} ({full_correct}/{full_total})'
    )
    if samples:
        print('Sample predictions (ground truth -> predicted):')
        for gt, pr in samples:
            mark = 'OK' if gt == pr else 'MISS'
            print(f'  {gt} -> {pr} [{mark}]')


if __name__ == '__main__':
    main()
