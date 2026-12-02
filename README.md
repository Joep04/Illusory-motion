# PredNet (PyTorch) – illusory motion & video prediction

PyTorch port of the PredNet code from Watanabe et al. (2018), *"Illusory Motion Reproduced by Deep Neural Networks Trained for Prediction"* (Frontiers in Psychology, doi:10.3389/fpsyg.2018.00345). The network is trained to predict the next video frame; fed a static illusion image, its predictions can contain apparent motion.

The training procedure follows the original Chainer code (batch size 1, truncated backpropagation through time, Adam). See [Training](#training) for the exact semantics. The original code is the authors' figshare release (see [Credits](#credits)).

## Contents

- [How it works](#how-it-works)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Preparing data from a video](#preparing-data-from-a-video)
- [Training](#training)
- [Testing and illusory motion](#testing-and-illusory-motion)
- [Using the model from Python](#using-the-model-from-python)
- [Performance notes](#performance-notes)
- [Troubleshooting](#troubleshooting)
- [Credits](#credits)
- [License](#license)

## How it works

PredNet is a recurrent network. At every time step it receives the current frame and outputs a prediction of the **next** frame. Each layer keeps a representation, makes a prediction, compares it with its input and passes the prediction error up the hierarchy. Training minimizes the prediction error, so the network learns the temporal structure of its footage.

- Input: one frame at a time, RGB, shape `1 x 3 x H x W`, values in [0, 1].
- Output: the predicted next frame, same shape.
- The recurrent state is reset at the start of every sequence (`model.reset_state()`) and detached after every weight update (`model.detach_state()`).

## Repository layout

```
net.py              PredNet model: net.PredNet(width, height, channels)
main.py             training and testing script
convert_chainer.py  loads weights saved by the original Chainer code
generate_image.py   frame helper (resizing frames), run `python generate_image.py --help`
requirements.txt    Python dependencies (torch, numpy, pillow, opencv-python)
log.csv, log.txt    training logs (log.txt is overwritten by every training run)
```

## Installation

Requirements: Python 3.10+ (3.12 on Ubuntu 24.04), a PyTorch build for your hardware, and the packages in `requirements.txt`. The code selects the GPU automatically (`--device auto`) and falls back to the CPU.

```bash
git clone https://github.com/Joep04/Illusory-motion.git
cd Illusory-motion
python3 -m venv ~/prednet-env
source ~/prednet-env/bin/activate

# 1. Install PyTorch for YOUR hardware first (see below)
# 2. Then the rest. `torch` is already satisfied, so pip leaves your build alone:
pip install -r requirements.txt
```

**NVIDIA (CUDA):** install PyTorch from <https://pytorch.org/get-started/locally/>.

**AMD (ROCm):** use AMD's own guides, because version numbers change with every ROCm release:

1. [Install Radeon software for Linux with ROCm](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/native_linux/install-radeon.html)
2. [Install PyTorch for Radeon GPUs](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/native_linux/install-pytorch.html)

Install the wheels inside the virtual environment. PyTorch on ROCm still uses the `cuda` device name, so no code changes are needed. WSL2 is a different setup (AMD has a separate WSL guide, with an extra step that swaps a runtime library); a native Linux install is simpler.

Check the installation:

```bash
python3 -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

If this prints `False`, training will run on the CPU.

## Preparing data from a video

`main.py` reads **image files**, not videos. It needs (1) frames and (2) a text file listing them, one path per line, in time order.

```bash
sudo apt install -y ffmpeg
mkdir -p data/raw data/frames
cp /path/to/video.mp4 data/raw/

# Extract all frames. Use %06d (six digits): longer videos overflow %05d
# and then the file names no longer sort in time order.
ffmpeg -hide_banner -i data/raw/video.mp4 -an -fps_mode passthrough data/frames/%06d.png

# Create the list file (sorted = time order)
find data/frames -name '*.png' | LC_ALL=C sort > data/train_list.txt
```

- Frame size: the model works on `--size width,height` (default `160,120`). Frames are **center-cropped** to that size (shifted by `--offset x,y`). Frames that are *smaller* than `--size` raise an error. If your video has a different size, scale it while extracting: `-vf "scale=160:120"`.
- Do not use an `fps=` filter unless you want to change the frame rate on purpose; consecutive frames should be consecutive video frames.
- Disk space: PNG frames take much more space than the video. Keep `data/`, `models/`, `result/` and `xyz_images/` in `.gitignore`.

## Training

```bash
python main.py --images data/train_list.txt --root . --device cuda --save 20000
```

`--images` takes ONE list file. If you have several separate clips, make one list per clip and pass a file that lists those list files with `--sequences`.

### Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--images`, `-i` | | Path to ONE image list file |
| `--sequences`, `-seq` | | File listing several image list files (processed in turn) |
| `--root`, `-r` | `.` | Directory the paths in the list files are relative to |
| `--device` | `auto` | `auto`, `cpu`, `cuda` or `cuda:0` |
| `--size`, `-s` | `160,120` | Frame width,height in pixels |
| `--channels`, `-c` | `3,48,96,192` | Channels per layer (first value is the image channels) |
| `--offset`, `-o` | `0,0` | Center-crop offset x,y in pixels |
| `--bprop` | `20` | Backpropagation length in frames |
| `--period` | `1000000` | Training length in frames (total, over all sequences) |
| `--save` | `10000` | Write a checkpoint every N frames |
| `--xyz` | `0` | `1`: save input / prediction / target images in `xyz_images/` |
| `--initmodel` | | Initial weights: PyTorch `.pt`/`.pth` or a Chainer `.model`/`.npz` |
| `--resume` | | Full PyTorch checkpoint (model + optimizer) |
| `--seed` | | Random seed |
| `--test` | | Test mode, see below |

### What happens during training

- Batch size 1. The sequence is processed frame by frame: the input at step *t* is the real frame *t*, the target is the real frame *t+1*.
- The loss is the **sum** of the per-step MSE over a window of `--bprop` frames. Then backward, one Adam step (default learning rate 1e-3) and the recurrent state is detached (truncated BPTT).
- The state is reset at the start of every sequence. With one list file, the list is simply repeated until `--period` frames have been processed.
- Output:
  - `models/<frame count>.pt`: checkpoint (model, optimizer, count) every `--save` frames, plus `models/initial.pt`
  - `log.txt`: `frame count, loss`, every `--bprop` frames
  - `xyz_images/`: only with `--xyz 1`

Standard output prints one line per frame. For long runs, redirect it and follow the log file instead:

```bash
python main.py --images data/train_list.txt --root . --device cuda --save 20000 > train_out.txt 2>&1
# in a second terminal:
tail -f log.txt
```

### Quick smoke test (about 2000 frames)

```bash
mkdir -p data/frames_test
ffmpeg -hide_banner -loglevel error -i data/raw/video.mp4 -an -frames:v 2000 -fps_mode passthrough data/frames_test/%06d.png
find data/frames_test -name '*.png' | LC_ALL=C sort > data/test_list.txt
time python main.py --images data/test_list.txt --root . --device cuda --period 1999 --save 1000 --xyz 1
rm -rf models xyz_images result      # clean up before the real run
```

The first line should say `Running on cuda`. `loss:` values should be finite numbers. Time per frame = total time / 1999. The full training time is roughly that times `--period`.

### Resuming

`--resume models/<n>.pt` restores model and optimizer, but the **frame counter starts again at 0**. New checkpoints would overwrite `models/0.pt`, `models/20000.pt`, ... of the earlier run, and `log.txt` is recreated. Move the old results first:

```bash
mv models models_run1 && cp log.txt log_run1.txt
python main.py --images data/train_list.txt --root . --device cuda \
    --resume models_run1/<n>.pt --period <remaining frames> --save 20000
```

### Starting from the original Chainer weights

`--initmodel path/to/original.npz` (or `.model`) converts and loads the authors' Chainer weights through `convert_chainer.py`.

## Testing and illusory motion

```bash
python main.py --test --images data/test_list.txt --initmodel models/500000.pt --input_len 20 --ext 2
```

For every frame *i* in the list the script writes:

- `result/test_<i>x.jpg`: the input frame
- `result/test_<i>y_0.jpg`: the prediction of the next frame
- `loss_prediction.txt`: `i, MSE` between prediction and the real next frame

Every `--input_len` frames it also runs an **extended prediction**: it feeds the network its own predictions for `--ext` more steps and writes `result/test_<i>y_<j>.jpg` (j = 1 ... ext).

**Static illusion images.** A list file can contain the same path many times, which presents a static image as a constant stream of identical frames:

```bash
yes data/illusion/my_illusion.png | head -n 100 > data/illusion_list.txt
python main.py --test --images data/illusion_list.txt --root . \
    --initmodel models/500000.pt --input_len 20 --ext 2
```

Images must be at least `--size` large; they are center-cropped to it.

## Using the model from Python

```python
import torch
import net

model = net.PredNet(160, 120, [3, 48, 96, 192]).eval()   # width, height, channels
ckpt = torch.load("models/500000.pt", map_location="cpu")
model.load_state_dict(ckpt["model"])

model.reset_state()                   # start of a new sequence
x = torch.rand(1, 3, 120, 160)        # one frame, values in [0, 1]
with torch.no_grad():
    pred = model(x)                   # prediction of the NEXT frame, same shape
```

Use the same `--size` and `--channels` as in training, otherwise the weights do not fit.

## Performance notes

- Training uses batch size 1 and many small operations per frame. The speed is therefore limited more by per-operation overhead and the CPU than by raw GPU compute, and GPU utilization will look low. This is expected.
- Frames are read from disk one by one inside the training loop. Keep the data on a fast local SSD in the Linux filesystem (not on a mounted Windows drive such as `/mnt/c`).
- Mixed precision is not used. The training code runs in fp32.

## Troubleshooting

- **`Running on cpu`**: PyTorch has no GPU support. Check `torch.cuda.is_available()` (see [Installation](#installation)).
- **`... is smaller than --size; resize frames first`**: the frames are smaller than `--size`. Extract them at the right size (`-vf "scale=W:H"`).
- **Size mismatch when loading weights**: `--size` or `--channels` differ from the values used in training.
- **File names do not sort in time order**: the frame numbers have different lengths. Extract with `%06d` (or more digits) and sort with `LC_ALL=C sort`.
- **`import cv2` fails with `libGL.so.1`**: `sudo apt install -y libgl1`.
- **NumPy errors with an older PyTorch build**: `pip install "numpy<2"`.
- **`models/` files were overwritten after resuming**: see [Resuming](#resuming).

## Credits

- Watanabe, E., Kitaoka, A., Sakamoto, K., Yasugi, M., & Tanaka, K. (2018). *Illusory motion reproduced by deep neural networks trained for prediction.* Frontiers in Psychology, 9, 345.
- Lotter, W., Kreiman, G., & Cox, D. (2017). *Deep predictive coding networks for video prediction and unsupervised learning.* ICLR.

## License

Derived from the authors' Apache-2.0 licensed Chainer code. See [LICENSE](LICENSE) (original license retained). This port changes the framework (Chainer to PyTorch) and the command-line interface.
