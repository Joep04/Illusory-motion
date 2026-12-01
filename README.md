# PredNet (PyTorch) – illusory motion & video prediction

PyTorch port of the PredNet code from Watanabe et al. (2018),
*"Illusory Motion Reproduced by Deep Neural Networks Trained for Prediction"*
(Frontiers in Psychology), trained on **<describe your footage>**.

> Original Chainer code: authors' figshare release (see [Credits](#credits)).
> This repo: PyTorch port + new trained weights.

## Contents

- [How it works](#how-it-works)
- [Installation](#installation)
- [Download the trained model](#download-the-trained-model)
- [Quick start: predict frames](#quick-start-predict-frames)
- [Using your own footage](#using-your-own-footage)
- [Training from scratch](#training-from-scratch)
- [Testing illusory motion](#testing-illusory-motion)
- [Repository layout](#repository-layout)
- [Troubleshooting](#troubleshooting)
- [Credits](#credits)

## How it works

PredNet is a recurrent network that, at every time step, tries to **predict the
next video frame**. Each layer holds a representation, makes a prediction,
compares it with what it receives, and passes the **prediction error** up the
hierarchy. Training minimizes that error, so the network learns the temporal
structure of the footage. Fed a static illusion image, the learned
predictions can contain motion, which is the effect studied in the paper.

Input: a sequence of frames, size `<H>x<W>`, RGB, values in [0, 1].
Output: the predicted next frame for each input frame.

## Installation

```bash
git clone https://github.com/<user>/<repo>.git
cd <repo>

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Install PyTorch for YOUR hardware first: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

Tested with: Python `<x.y>`, PyTorch `<x.y>`, `<CUDA / ROCm / CPU>`.

## Download the trained model

Weights are **not** stored in the git history (files > 100 MB are rejected by
GitHub). Download them from the latest
[Release](https://github.com/<user>/<repo>/releases):

```bash
mkdir -p models
# download prednet_final.pt into ./models/
```

| File | Description |
|---|---|
| `prednet_final.pt` | Trained weights (state dict) |
| `config.json` | Hyperparameters used for training (layer sizes, image size, ...) |

## Quick start: predict frames

```python
import json, torch
from prednet import PredNet            # <- adjust to your module name

cfg = json.load(open("models/config.json"))
model = PredNet(**cfg)
model.load_state_dict(torch.load("models/prednet_final.pt", map_location="cpu"))
model.eval()

# x: (batch, time, channels, height, width), values in [0, 1]
x = torch.rand(1, 10, 3, cfg["height"], cfg["width"])
with torch.no_grad():
    pred = model(x)                    # same shape as x: predicted next frames
```

Or via the command line:

```bash
python generate.py --weights models/prednet_final.pt \
                   --input path/to/image_or_frames/ \
                   --output results/
```

The output folder contains the input, the prediction and the error image for
each time step.

## Using your own footage

1. Put your videos in `data/raw/`.
2. Extract and resize frames:
   ```bash
   python tools/extract_frames.py --input data/raw --output data/frames --size <W> <H> --fps <N>
   ```
3. Make a file list (one sequence per line):
   ```bash
   python tools/make_filelist.py --frames data/frames --output data/train.txt
   ```

Keep the frame size identical to training, otherwise the weights will not fit.

## Training from scratch

```bash
python train.py --data data/train.txt --epochs <N> --batch-size <B> \
                --lr <LR> --out models/
```

Reference run for the released weights: `<GPU>`, `<hours>` h, `<epochs>` epochs,
batch size `<B>`, final loss `<value>`.

Resume from a checkpoint with `--resume models/checkpoint.pt`.

## Testing illusory motion

```bash
python generate.py --weights models/prednet_final.pt \
                   --input examples/<illusion>.png \
                   --repeat 20 \
                   --output results/illusion/
```

`--repeat` feeds the same static image `N` times. If the network has learned
the relevant motion statistics, the predicted frames show apparent motion.
Compare the result with `results/illusion_control/` (a non-illusory control).

## Repository layout

```
prednet.py        model definition
train.py          training loop
generate.py       inference / prediction
tools/            frame extraction, file lists
models/           weights (download, not in git)
examples/         sample inputs
```

## Troubleshooting

- **Size mismatch when loading weights**: `config.json` or image size differs from training.
- **CUDA / ROCm out of memory**: lower `--batch-size` or the sequence length.
- **Blurry predictions**: expected at early training; PredNet outputs are smooth by nature.

## Credits

- Watanabe, E., Kitaoka, A., Sakamoto, K., Yasugi, M., & Tanaka, K. (2018).
  *Illusory motion reproduced by deep neural networks trained for prediction.*
  Frontiers in Psychology.
- Lotter, W., Kreiman, G., & Cox, D. (2017). *Deep predictive coding networks
  for video prediction and unsupervised learning.* ICLR.

## License

Derived from the authors' released code; see [LICENSE](LICENSE) (original
license retained) and note any changes you made.
