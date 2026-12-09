import argparse
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from DataProcessing import PROJECT_DIR, RealCaptchaDataset, SyntheticCaptchaDataset
from Models import Classifier, Decoder, Encoder


class CaptchaTrainer(nn.Module):

    def __init__(self, recon_weight=0.1):
        super().__init__()
        self.Net = Encoder()
        self.Cls = Classifier()
        self.Dec = Decoder()
        self.CLoss = nn.CrossEntropyLoss()
        self.RLoss = nn.MSELoss()
        self.recon_weight = recon_weight

    def forward(self, x, y):
        feat = self.Net(x)
        logits = self.Cls(feat)
        cls_loss = self.CLoss(logits, y)
        recon = self.Dec(feat)
        rec_loss = self.recon_weight * self.RLoss(recon, x)
        return cls_loss, rec_loss, logits


def evaluate(trainer, loader, device):
    trainer.eval()
    char_correct = 0
    char_total = 0
    full_correct = 0
    full_total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            preds = trainer.Cls(trainer.Net(x)).argmax(dim=1)
            matches = (preds == y)
            char_correct += matches.sum().item()
            char_total += y.numel()
            full_correct += matches.all(dim=1).sum().item()
            full_total += y.size(0)
    return char_correct / max(char_total, 1), full_correct / max(full_total, 1)


def build_synthetic_tensors(num_samples, jitter=True):
    from DataProcessing import CHAR_TO_IDX

    ds = SyntheticCaptchaDataset(num_samples=num_samples, jitter=jitter)
    xs = torch.empty((num_samples, 1, 50, 200), dtype=torch.uint8)
    ys = torch.empty((num_samples, 5), dtype=torch.long)
    for i in range(num_samples):
        rgb_img, text = ds.synth.generate(jitter=jitter)
        xs[i, 0] = torch.from_numpy(ds.reducer(rgb_img))
        ys[i] = torch.tensor([CHAR_TO_IDX[c] for c in text], dtype=torch.long)
    return xs, ys


def main():
    parser = argparse.ArgumentParser(description='Pretrain CAPTCHA CNN directly on in-memory synthetic CAPTCHAs.')
    parser.add_argument('--samples', type=int, default=30000, help='Number of synthetic CAPTCHAs generated in RAM')
    parser.add_argument('--epochs', type=int, default=35, help='Training epochs over the synthetic pool')
    parser.add_argument('--batch-size', type=int, default=128, help='Batch size')
    parser.add_argument('--lr', type=float, default=1.5e-3, help='Initial Adam learning rate')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--output', type=Path, default=PROJECT_DIR / 'captcha_pretrain.pt', help='Output .pt checkpoint')
    parser.add_argument('--no-show', action='store_true', help='Skip loss plot window')
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True

    t0 = time.time()
    xs, ys = build_synthetic_tensors(args.samples, jitter=True)
    print(f'Synthesized {args.samples} CAPTCHAs in memory in {time.time() - t0:.1f}s (uint8 RAM: {xs.numel() / 1e6:.1f} MB)')

    train_loader = DataLoader(TensorDataset(xs, ys), batch_size=args.batch_size, shuffle=True, pin_memory=(device.type == 'cuda'))
    val_ds = RealCaptchaDataset(split='val')
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

    trainer = CaptchaTrainer(recon_weight=0.1).to(device)
    optimizer = torch.optim.Adam(trainer.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=5e-5)

    print(f'Device: {device} | Epochs: {args.epochs} | Real val: {len(val_ds)}')
    start = time.time()
    losses = []

    for epoch in range(1, args.epochs + 1):
        trainer.train()
        running_loss = 0.0
        n_batches = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True).float() / 255.0
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad()
            cls_loss, rec_loss, _ = trainer(x, y)
            loss = cls_loss + rec_loss
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            n_batches += 1
        scheduler.step()
        avg_loss = running_loss / max(n_batches, 1)
        losses.append(avg_loss)

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            val_char, val_full = evaluate(trainer, val_loader, device)
            print(
                f'Epoch {epoch:2d}/{args.epochs} | Loss: {avg_loss:.4f} | '
                f'Real Val Char Acc: {val_char:.4f} | Full Acc: {val_full:.4f}'
            )

    checkpoint = {
        'encoder': trainer.Net.state_dict(),
        'classifier': trainer.Cls.state_dict(),
        'decoder': trainer.Dec.state_dict(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.output)
    print(f'Pretraining complete in {time.time() - start:.1f}s. Saved {args.output}')

    if not args.no_show:
        plt.figure()
        plt.plot(range(1, len(losses) + 1), losses)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Synthetic Pretraining Loss')
        plt.show()


if __name__ == '__main__':
    main()
