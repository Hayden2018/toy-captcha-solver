import argparse
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from DataProcessing import PROJECT_DIR, RealCaptchaDataset
from ModelTrain import CaptchaTrainer, evaluate


def main():
    parser = argparse.ArgumentParser(description='Fine-tune pretrained CAPTCHA CNN directly on Raw/ PNGs.')
    parser.add_argument('--pretrained', type=Path, default=PROJECT_DIR / 'captcha_pretrain.pt', help='Pretrained .pt path')
    parser.add_argument('--output', type=Path, default=PROJECT_DIR / 'captcha_solver.pt', help='Fine-tuned .pt output path')
    parser.add_argument('--epochs', type=int, default=60, help='Fine-tuning epochs')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=3e-4, help='Initial Adam learning rate')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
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

    train_ds = RealCaptchaDataset(split='train', augment=True)
    val_ds = RealCaptchaDataset(split='val', augment=False)
    test_ds = RealCaptchaDataset(split='test', augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, pin_memory=(device.type == 'cuda'))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    trainer = CaptchaTrainer(recon_weight=0.1).to(device)
    ckpt = torch.load(args.pretrained, map_location=device, weights_only=True)
    trainer.Net.load_state_dict(ckpt['encoder'])
    trainer.Cls.load_state_dict(ckpt['classifier'])
    trainer.Dec.load_state_dict(ckpt['decoder'])

    optimizer = torch.optim.Adam(trainer.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    print(
        f'Device: {device} | Real split -> train: {len(train_ds)}, val: {len(val_ds)}, test: {len(test_ds)}'
    )
    start = time.time()
    best_score = (-1.0, -1.0)
    best_state = None
    losses = []

    for epoch in range(1, args.epochs + 1):
        trainer.train()
        running_loss = 0.0
        n_batches = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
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

        val_char, val_full = evaluate(trainer, val_loader, device)
        score = (val_char, val_full)
        if score > best_score:
            best_score = score
            best_state = {
                'encoder': {k: v.detach().cpu().clone() for k, v in trainer.Net.state_dict().items()},
                'classifier': {k: v.detach().cpu().clone() for k, v in trainer.Cls.state_dict().items()},
                'decoder': {k: v.detach().cpu().clone() for k, v in trainer.Dec.state_dict().items()},
            }

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f'Epoch {epoch:2d}/{args.epochs} | Loss: {avg_loss:.4f} | '
                f'Val Char Acc: {val_char:.4f} | Val Full Acc: {val_full:.4f}'
            )

    if best_state is not None:
        trainer.Net.load_state_dict(best_state['encoder'])
        trainer.Cls.load_state_dict(best_state['classifier'])
        trainer.Dec.load_state_dict(best_state['decoder'])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, args.output)

    test_char, test_full = evaluate(trainer, test_loader, device)
    print(
        f'\nFine-tuning complete in {time.time() - start:.1f}s. Saved best weights to {args.output}\n'
        f'Held-out Test (n={len(test_ds)}): Char Acc = {test_char:.4f} | Full CAPTCHA Acc = {test_full:.4f}'
    )

    if not args.no_show:
        plt.figure()
        plt.plot(range(1, len(losses) + 1), losses)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Fine-Tuning Loss')
        plt.show()


if __name__ == '__main__':
    main()
