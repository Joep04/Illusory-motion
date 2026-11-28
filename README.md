# PredNet (PyTorch port)

Made with claude for the chat see: https://claude.ai/share/2cc94fae-6525-41fd-9283-6de3e6788bd5 \\
PyTorch port of the PredNet code from Watanabe et al. (2018), "Illusory Motion
Reproduced by Deep Neural Networks Trained for Prediction",
Front. Psychol. 9:345, https://doi.org/10.3389/fpsyg.2018.00345.
Derived from the authors' Chainer code (Apache-2.0, see LICENSE); PredNet itself is
from Lotter, Kreiman & Cox (2016), arXiv:1605.08104.

## Usage
1. Extract frames (160x120) with the authors' `generate_image.py`:
   `mkdir data && python generate_image.py video.mp4 -d data -p vid1 -w 160 -g 120`
   (writes `data/train_list.txt` and `data/test_list.txt`).
2. Train (list several `train_list.txt` paths in `sequences.txt`, one per line):
   `python main.py --sequences sequences.txt --save 20000 --period 1000000`
3. Predict / extended prediction on a frame list:
   `python main.py --test --images data/test_list.txt --initmodel models/500000.pt --input_len 20 --ext 2`
4. Convert weights from the original Chainer code:
   `python convert_chainer.py models/500000.model prednet_500k.pt`
