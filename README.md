# PredNet (PyTorch) – illusory motion & video prediction

PyTorch port of the PredNet code from Watanabe et al. (2018), *"Illusory Motion Reproduced by Deep Neural Networks Trained for Prediction"* (Frontiers in Psychology, doi:10.3389/fpsyg.2018.00345). The network is trained to predict the next video frame; fed a static illusion image, its predictions can contain apparent motion. The experiment is described in [Running the model on an illusion](#running-the-model-on-an-illusion).

The training procedure follows the original Chainer code (batch size 1, truncated backpropagation through time, Adam). See [Training](#training) for the exact semantics. The original code is the authors' figshare release (see [Credits](#credits)).

## Contents

- [Quick reference (after a reboot)](#quick-reference-after-a-reboot)
- [Where files end up and what gets overwritten](#where-files-end-up-and-what-gets-overwritten)
- [How it works](#how-it-works)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Preparing data from a video](#preparing-data-from-a-video)
- [Training](#training)
- [Pretrained weights](#pretrained-weights)
- [Running the model on an illusion](#running-the-model-on-an-illusion)
- [Using the model from Python](#using-the-model-from-python)
- [Performance notes](#performance-notes)
- [Troubleshooting](#troubleshooting)
- [Credits](#credits)
- [License](#license)

## Quick reference (after a reboot)

Run everything in a terminal. Frames and list files only have to be made once per dataset. Read [what gets overwritten](#what-gets-overwritten) before you train or test a second time.

### 0. Every time: activate the environment

```bash
source ~/prednet-env/bin/activate
cd ~/Illusory-motion
python -c "import torch; [print(i, torch.cuda.get_device_name(i)) for i in range(torch.cuda.device_count())]"
```

Device 0 must be your discrete GPU. If it is the integrated GPU, run `export HIP_VISIBLE_DEVICES=<index of your GPU>` first.

### 1. Train again on the SAME data

The frames (`data/frames/`) and `data/train_list.txt` already exist. Do not make them again.

```bash
# Keep the previous results first. Use a NEW name every time (run2, run3, ...).
mv models models_run1
mv log.txt log_run1.txt

python main.py --images data/train_list.txt --root . --device cuda --save 20000 > train_out_run2.txt 2>&1
```

Follow the progress in a second terminal with `tail -f log.txt`. To start from existing weights instead of from scratch, add `--initmodel pretrained/980000.pt` (see [Pretrained weights](#pretrained-weights)).

**Continue an interrupted run.** The frame counter restarts at 0 and the list starts again at its first frame (see the warnings below):

```bash
mv models models_run1 && cp log.txt log_run1.txt
python main.py --images data/train_list.txt --root . --device cuda \
    --resume models_run1/<n>.pt --period <frames still to do> --save 20000 > train_out_run2.txt 2>&1
```

`<n>` is the highest checkpoint number in `models_run1/`.

### 2. Train on NEW data

```bash
# a) New video: use a NEW file name and a NEW frames folder
cp /path/to/new_video.mp4 data/raw/new_video.mp4
mkdir -p data/frames_new
ffmpeg -hide_banner -i data/raw/new_video.mp4 -an -fps_mode passthrough data/frames_new/%06d.png
find data/frames_new -name '*.png' | LC_ALL=C sort > data/train_list_new.txt

# b) Keep the previous results (new name every time)
mv models models_run1
mv log.txt log_run1.txt

# c) Train
python main.py --images data/train_list_new.txt --root . --device cuda --save 20000 > train_out_new.txt 2>&1
```

If the new video is not 160x120, add `-vf "scale=160:120"` to the ffmpeg command, or train with a matching `--size`. Weights only fit when `--size` and `--channels` are the same as in training.

### 3. Run the model on an illusion

Full explanation in [Running the model on an illusion](#running-the-model-on-an-illusion).

```bash
# a) Illusion image -> frame size, and a list that repeats it 100 times
mkdir -p data/illusion
ffmpeg -hide_banner -i /path/to/illusion.png -vf "scale=160:120" -frames:v 1 -update 1 data/illusion/snakes.png
yes data/illusion/snakes.png | head -n 100 > data/illusion_snakes.txt

# b) Run the model (checkpoint from the group, or one of your own: models/<n>.pt)
python main.py --test --images data/illusion_snakes.txt --root . \
    --initmodel pretrained/980000.pt --input_len 20 --ext 2

# c) Make the overview images, then rename the results so the next run does not overwrite them
python view_results.py
mv result result_snakes && mv result_view view_snakes && mv loss_prediction.txt loss_prediction_snakes.txt
```

Look at `view_snakes/panel_*.png` first.

## Where files end up and what gets overwritten

### Where is what

| Step | What is created | Where |
| --- | --- | --- |
| Copy the video | the video | `data/raw/` |
| `ffmpeg` | PNG frames | `data/frames/` (or the folder you chose) |
| `find ... sort` | list of frame paths | `data/train_list.txt` (or the name you chose) |
| Training | checkpoints | `models/<frame count>.pt` every `--save` frames, plus `models/initial.pt` |
| Training | loss log (`frame count, loss`) | `log.txt` |
| Training | console output | `train_out*.txt` (if you redirect it) |
| Training with `--xyz 1` | input / prediction / target images | `xyz_images/` |
| Illusion run (`--test`) | input frames, predicted next frames, extended predictions | `result/` |
| Illusion run (`--test`) | MSE between prediction and the real next frame | `loss_prediction.txt` (in the repository folder) |
| `view_results.py` | overview images and flow summary | `result_view/` |
| Downloaded weights | `980000.pt` | `pretrained/` |

### What gets overwritten

These commands replace existing files **without asking**:

- **Every training run** (new, resumed, or with `--initmodel`) rewrites `models/initial.pt` and `log.txt`, and replaces any `models/<n>.pt` with the same number. Move the old ones first (`mv models models_runN`, `mv log.txt log_runN.txt`) and use a new name every time. If `models_runN` already exists, `mv` puts `models` *inside* it.
- **`--resume`** restarts the frame counter at 0 and starts the list again at its first frame. New checkpoints (`0.pt`, `20000.pt`, ...) overwrite the same-numbered ones of the old run unless you moved them.
- **Every illusion run** (`--test`) overwrites `result/`, `loss_prediction.txt` **and `models/initial.pt`**, and `view_results.py` overwrites `result_view/`. Rename them after every run (`mv result result_<name>`, `mv result_view view_<name>`, `mv loss_prediction.txt loss_prediction_<name>.txt`).
- **`> train_out.txt`** replaces the file. Use a new name per run.
- **`ffmpeg` into a folder that already has frames:** ffmpeg asks before replacing a file, but `-y` or answering `y` replaces frames with the same number. If the new video is shorter, the old frames beyond its length stay in the folder and `find` adds them to the list. Use a new folder per video and do not use `-y`.
- **`cp video.mp4 data/raw/`** replaces a video with the same name.
- **`rm -rf models xyz_images result`** (smoke test) deletes real results. Use it only before the first real run.

## How it works

PredNet is a recurrent network. At every time step it receives the current frame and outputs a prediction of the **next** frame. Each layer keeps a representation, makes a prediction, compares it with its input and passes the prediction error up the hierarchy. Training minimizes the prediction error, so the network learns the temporal structure of its footage.

- Input: one frame at a time, RGB, shape `1 x 3 x H x W`, values in [0, 1].
- Output: the predicted next frame, same shape.
- The recurrent state is reset at the start of every sequence (`model.reset_state()`) and detached after every weight update (`model.detach_state()`).

## Repository layout

```
net.py              PredNet model: net.PredNet(width, height, channels)
main.py             training script and (with --test) the script that runs the model on images
convert_chainer.py  loads weights saved by the original Chainer code
generate_image.py   frame helper (resizing frames), run `python generate_image.py --help`
view_results.py     turns the output of the illusion run into overview images and a flow summary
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
- Disk space: PNG frames take much more space than the video. Keep `data/`, `models/`, `result/`, `xyz_images/` and `pretrained/` in `.gitignore`.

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
| `--amp` | off | Training only: bf16 autocast for the forward pass (see [Mixed precision](#mixed-precision-bf16)) |
| `--test` | | Run the trained model on the images in the list instead of training (see [Running the model on an illusion](#running-the-model-on-an-illusion)) |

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
# Clean up before the FIRST real run. WARNING: this deletes models/, xyz_images/
# and result/. Never run it after a real training or test run.
rm -rf models xyz_images result
```

The first line should say `Running on cuda`. `loss:` values should be finite numbers. Time per frame = total time / 1999. The full training time is roughly that times `--period`.

### Resuming

`--resume models/<n>.pt` restores model and optimizer, but the **frame counter starts again at 0**. New checkpoints would overwrite `models/0.pt`, `models/20000.pt`, ... of the earlier run, and `log.txt` is recreated. Move the old results first:

```bash
mv models models_run1 && cp log.txt log_run1.txt
python main.py --images data/train_list.txt --root . --device cuda \
    --resume models_run1/<n>.pt --period <remaining frames> --save 20000
```

A checkpoint written by an fp32 run can be resumed with `--amp` (weights and optimizer state are stored in fp32), and the other way round.

### Mixed precision (bf16)

`--amp` runs the forward pass in bf16 (`torch.autocast`); the loss and the weights stay in fp32. On an RX 7800 XT (ROCm) it was about 1.4x faster than fp32 on 2000 frames, with the same loss. Over 50,000 frames, however, the bf16 loss was higher in every 5000-frame block: between 1% and 8%, about 5% on average. For the final runs of an experiment, train in fp32 unless you have checked that this difference does not matter for your result. `--amp` only affects training; `--test` always runs in fp32.

### Starting from the original Chainer weights

`--initmodel path/to/original.npz` (or `.model`) converts and loads the authors' Chainer weights through `convert_chainer.py`.

## Pretrained weights

A trained checkpoint, `980000.pt`, is shared on the group OneDrive: **[OneDrive link: add here]**. Trained on: **[describe the footage: add here]**. It is not in the repository.

- Download it into `pretrained/` (`mkdir -p pretrained`). Do not put it in `models/`, because training overwrites that folder.
- Run the illusion experiment with it: `--initmodel pretrained/980000.pt` (see [Running the model on an illusion](#running-the-model-on-an-illusion)).
- Continue training from it: add `--initmodel pretrained/980000.pt` to the training command. Only the weights are loaded and the optimizer starts fresh. `--resume` needs a full checkpoint written by this `main.py`.
- Use the same `--size` and `--channels` as it was trained with (the defaults are `160,120` and `3,48,96,192`).

## Running the model on an illusion

This is the experiment of the paper: show the trained network a static illusion image (or a short video) and look at what it predicts for the next frames. If the prediction differs from the input in a systematic way, the network "expects" motion that is not in the image. The script flag for this mode is called `--test`, but it is not a performance test: it runs the trained network over the images in a list and saves what it predicts.

### 1. Prepare the input

**An illusion image.** Frames are **center-cropped, not scaled**, to `--size` (default 160x120). A large illusion image would therefore be cut down to its middle part. Scale it to the frame size first:

```bash
mkdir -p data/illusion
# stretches the image to 160x120
ffmpeg -hide_banner -i /path/to/illusion.png -vf "scale=160:120" -frames:v 1 -update 1 data/illusion/snakes.png
# or: keep the aspect ratio and pad with grey
ffmpeg -hide_banner -i /path/to/illusion.png \
  -vf "scale=160:120:force_original_aspect_ratio=decrease,pad=160:120:(ow-iw)/2:(oh-ih)/2:color=gray" \
  -frames:v 1 -update 1 data/illusion/snakes.png
```

A list file can contain the same path many times. That presents the static image as a constant stream of identical frames:

```bash
yes data/illusion/snakes.png | head -n 100 > data/illusion_snakes.txt
```

**A short video.** Extract the frames at the training size and list them, as in [Preparing data from a video](#preparing-data-from-a-video):

```bash
mkdir -p data/frames_short
ffmpeg -hide_banner -i short.mp4 -an -vf "scale=160:120" -fps_mode passthrough data/frames_short/%06d.png
find data/frames_short -name '*.png' | LC_ALL=C sort > data/short_list.txt
```

### 2. Run it

```bash
python main.py --test --images data/illusion_snakes.txt --root . \
    --initmodel pretrained/980000.pt --input_len 20 --ext 2
```

Use `--initmodel models/<n>.pt` for a model you trained yourself, with the same `--size` and `--channels` as in training. The recurrent state is reset at the start of the list, so frame 0 is predicted from a fresh state; later frames are predicted after the network has seen the image several times.

For every frame *i* in the list (except the last) the script writes:

- `result/test_<i>x.jpg`: the input frame
- `result/test_<i>y_0.jpg`: the network's prediction of the **next** frame
- `loss_prediction.txt`: `i, MSE` between the prediction and the real next frame. For a static image the real next frame is the input itself.

**Extended prediction.** Every `--input_len` frames (frame 20, 40, ... with `--input_len 20`) the script also feeds the network its own predictions `--ext` times and writes `result/test_<i>y_<j>.jpg` (j = 1 ... ext): the predicted frames further ahead. After that the state is reset, so the list needs at least `--input_len + 2` entries for this to happen at all.

### 3. Look at the results - THIS WAS ADDED BY CLAUDE ITS LIKE OPTICAL FLOW AND CAN ALSO BE USED BUT TO CLAIM OWNERSHIP WE SHOULD CREATE OUR OWN VERSION

```bash
python view_results.py
```

This reads `result/` and writes to `result_view/`:

- `panel_<i>.png`: input | prediction | difference (amplified) | optical flow from the input to the prediction. In the flow image the hue is the direction of the apparent motion and the brightness is its size.
- `ext_<i>.png`: the input and the extended predictions side by side (only for the frames where an extended prediction was made).
- `flow_summary.csv`: per frame the mean flow `dx`, `dy` (pixels; x to the right, y downwards) and the mean magnitude.

Make a video of the panels:

```bash
ffmpeg -framerate 10 -i result_view/panel_%06d.png -pix_fmt yuv420p result_view/overview.mp4
```

Options of `view_results.py`: `--result` and `--out` for other folders, `--gain` for the amplification of the difference image (default 8), `--flow_ref` for the flow size shown at full brightness (default 0.5 pixel), `--scale` for the enlargement (default 3).

**Reading the results.**
- Compare with a control: run the same steps with a similar image that does **not** produce the illusion, and with a plain video of a static scene. Differences between prediction and input that also appear there are not illusory motion.
- The files in `result/` are 8-bit JPEGs, so very small differences are partly compression noise. For a quantitative analysis, compute the flow from the tensors in your own script (see [Using the model from Python](#using-the-model-from-python)).
- A mean flow close to zero does not mean there is no motion: in a rotating pattern the vectors point in different directions and cancel. Look at the flow image, not only at the mean.
- Which frames to analyse (the first prediction or those after many repeated frames, the number of repeats, the flow method) is part of the method of the paper. Check its methods section before comparing numbers.

## Using the model from Python

```python
import torch
import net

model = net.PredNet(160, 120, [3, 48, 96, 192]).eval()   # width, height, channels
ckpt = torch.load("pretrained/980000.pt", map_location="cpu")
model.load_state_dict(ckpt["model"])

model.reset_state()                   # start of a new sequence
x = torch.rand(1, 3, 120, 160)        # one frame, values in [0, 1]
with torch.no_grad():
    pred = model(x)                   # prediction of the NEXT frame, same shape
```

Use the same `--size` and `--channels` as in training, otherwise the weights do not fit.

## Performance notes

- Training uses batch size 1: one frame at a time. Do not expect a large speed-up from a newer GPU in fp32. On an RX 7800 XT the GPU showed 100% utilisation in `rocm-smi` during training, so the run is limited by the GPU and not by reading frames.
- Frames are read from disk one by one inside the training loop. Keep the data on a fast local SSD in the Linux filesystem (not on a mounted Windows drive such as `/mnt/c`).
- `--amp` (bf16) is faster but slightly less accurate, see [Mixed precision](#mixed-precision-bf16). The default is fp32.

## Troubleshooting

- **`Running on cpu`**: PyTorch has no GPU support. Check `torch.cuda.is_available()` (see [Installation](#installation)).
- **`... is smaller than --size; resize frames first`**: the frames are smaller than `--size`. Extract them at the right size (`-vf "scale=W:H"`).
- **Size mismatch when loading weights**: `--size` or `--channels` differ from the values used in training.
- **File names do not sort in time order**: the frame numbers have different lengths. Extract with `%06d` (or more digits) and sort with `LC_ALL=C sort`.
- **`import cv2` fails with `libGL.so.1`**: `sudo apt install -y libgl1`.
- **NumPy errors with an older PyTorch build**: `pip install "numpy<2"`.
- **`models/` files were overwritten after resuming**: see [Resuming](#resuming).
- **The illusion image looks cut off in `result/`**: frames are cropped, not scaled. Scale the image to the frame size first (see [Running the model on an illusion](#running-the-model-on-an-illusion)).
- **`view_results.py` says there are no `test_<i>x.jpg` files**: run `main.py --test` first, or pass the right folder with `--result`.

## Credits

- Watanabe, E., Kitaoka, A., Sakamoto, K., Yasugi, M., & Tanaka, K. (2018). *Illusory motion reproduced by deep neural networks trained for prediction.* Frontiers in Psychology, 9, 345.
- Lotter, W., Kreiman, G., & Cox, D. (2017). *Deep predictive coding networks for video prediction and unsupervised learning.* ICLR.

## License

Derived from the authors' Apache-2.0 licensed Chainer code. See [LICENSE](LICENSE) (original license retained). This port changes the framework (Chainer to PyTorch) and the command-line interface.
