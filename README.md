# toy-captcha-solver

A PyTorch convolutional neural network with autoencoder regularization built to recognize 5-character CAPTCHAs originally from an HKUST booking portal (`https://w6.ab.ust.hk/fbs_user/html/main.htm`). Because the original website is no longer online, this project is now preserved as a curiosity.

## Approach & Performance

Rather than manually labeling thousands of real CAPTCHAs, the model uses a two-stage training pipeline:

1. **Synthetic pretraining (`ModelTrain.py`):** Generates 50×200 synthetic CAPTCHAs directly in memory from the fonts, crossing lines, and background under `Generator/data/`, preprocesses them with `CaptchaReducer`, and trains the encoder + classifier + decoder autoencoder.
2. **Transfer fine-tuning (`ModelTransfer.py`):** Fine-tunes the pretrained weights directly on ~700 manually labeled real CAPTCHAs in `Raw/` (split deterministically into train / val / test).

On the 100 held-out real test CAPTCHAs, the saved `captcha_solver.pt` checkpoint achieves **88.6% per-character accuracy** and **58.0% full 5-character exact-match accuracy**.

## Project Structure

- `Models.py` — `Encoder`, `Classifier`, and regularization `Decoder` PyTorch modules.
- `CaptchaReducer.py` — Removes crossing dark lines and static background from 50×200 RGB CAPTCHAs.
- `DataProcessing.py` — On-the-fly `SyntheticCaptchaDataset` and `RealCaptchaDataset` reading directly from raw images.
- `Generator/` — Synthetic CAPTCHA generator (`captcha_generator.py`) and font/line/background assets (`data/`).
- `Raw/` — Manually labeled real 5-character CAPTCHA PNGs.
- `ModelTrain.py` — Stage 1 synthetic pretraining → `captcha_pretrain.pt`.
- `ModelTransfer.py` — Stage 2 fine-tuning on `Raw/` → `captcha_solver.pt`.
- `ModelTest.py` — Evaluates `captcha_solver.pt` on the held-out real test split.
- `Recognizer.py` — Single-image inference CLI & Python helper (`getIMG`, `recognize`).
- `captcha_pretrain.pt` / `captcha_solver.pt` — Pretrained and fine-tuned PyTorch weights.

## Usage

Requires Python 3, PyTorch, NumPy, Pillow, and Matplotlib.

```bash
# Recognize a single CAPTCHA image (defaults to captcha.png)
python Recognizer.py captcha.png --no-show

# Evaluate saved weights on the 100 held-out real CAPTCHAs
python ModelTest.py

# Retrain from scratch (Stage 1 synthetic pretraining -> Stage 2 real fine-tuning)
python ModelTrain.py --no-show
python ModelTransfer.py --no-show
```
