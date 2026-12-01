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

You don't need to clone the whole repo. To **use** the trained model you only
need these files, all in one folder:

| File | What it is | Needed? |
|---|---|---|
| `120000.pt` | trained weights (from the Releases page) | yes |
| `net.py` | model definition; the `.pt` only holds numbers, this file tells PyTorch how to build the network they belong to | yes |
| `generate_image.py` | script that loads the weights and produces predictions | yes |
| `requirements.txt` | Python dependencies | yes |
| `main.py` | training script | only to train yourself |
| `convert_chainer.py` | converts the original Chainer weights to PyTorch | only if you start from the original model |
| `log.csv`, `log.txt` | training logs | no |

Click a file on GitHub, then the **Download raw file** button (or
`curl -O https://raw.githubusercontent.com/<user>/<repo>/main/<file>`).
The weights are on the [Releases page](https://github.com/<user>/<repo>/releases),
not in the file list.

Resulting layout:

```
my_prednet/
├── net.py
├── generate_image.py
├── requirements.txt
└── 120000.pt
```

Then set up Python:

```bash
cd my_prednet
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Install PyTorch for YOUR hardware first: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

Tested with: Python `<x.y>`, PyTorch `<x.y>`, `<CUDA / ROCm / CPU>`.

## Download the trained model

The weights (`120000.pt`) are **not** in the file list (GitHub rejects files
> 100 MB). Download them from the latest
[Release](https://github.com/<user>/<repo>/releases) and put the file in the
same folder as `net.py` and `generate_image.py`. The `.pt` file only contains
the learned numbers, so `net.py` is always needed to use it.

## Quick start: predict frames

```python
import torch
from net import PredNet            # <- adjust to the class name in net.py

# Use the same settings (channels, image size, ...) as in training
model = PredNet(<same arguments as in main.py>)
model.load_state_dict(torch.load("120000.pt", map_location="cpu"))
model.eval()

# x: (batch, time, channels, height, width), values in [0, 1]
x = torch.rand(1, 10, 3, <H>, <W>)
with torch.no_grad():
    pred = model(x)                    # same shape as x: predicted next frames
```

Or via the command line:

```bash
python generate_image.py --weights 120000.pt \
                   --input path/to/image_or_frames/ \
                   --output results/
```

The output folder contains the input, the prediction and the error image for
each time step.

## Using your own footage

1. Put your videos in `data/raw/`.
2. Extract and resize frames to the training size, e.g. with ffmpeg:
   ```bash
   ffmpeg -i data/raw/video.mp4 -vf "fps=<N>,scale=<W>:<H>" data/frames/%05d.png
   ```
3. Point `generate_image.py` (or `main.py` for training) at that folder.

Keep the frame size identical to training, otherwise the weights will not fit.

## Training from scratch

```bash
python main.py --data data/train.txt --epochs <N> --batch-size <B> \
                --lr <LR>
```

Reference run for the released weights: `<GPU>`, `<hours>` h, `<epochs>` epochs,
batch size `<B>`, final loss `<value>`.

## Testing illusory motion

```bash
python generate_image.py --weights 120000.pt \
                   --input examples/<illusion>.png \
                   --repeat 20 \
                   --output results/illusion/
```

`--repeat` feeds the same static image `N` times. If the network has learned
the relevant motion statistics, the predicted frames show apparent motion.
Compare the result with `results/illusion_control/` (a non-illusory control).

## Repository layout

```
net.py              model definition
main.py             training loop
generate_image.py   inference / prediction
convert_chainer.py  Chainer -> PyTorch weight conversion
requirements.txt    dependencies
log.csv, log.txt    training logs
```

## Troubleshooting

- **Size mismatch when loading weights**: model settings or image size differ from training.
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
