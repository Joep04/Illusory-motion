"""PyTorch port of the Chainer PredNet used in Watanabe et al. (2018),
"Illusory Motion Reproduced by Deep Neural Networks Trained for Prediction"
(doi:10.3389/fpsyg.2018.00345). Derived from their Apache-2.0 licensed net.py.

Module and parameter names deliberately mirror the Chainer version
(ConvA1, ConvP0, ConvLSTM0.x_i0, ConvLSTM0.h_i, ConvLSTM0.c_i, ...) so that
Chainer checkpoints can be converted with convert_chainer.py.

Differences from a "textbook" PredNet that are kept on purpose:
  * the ConvLSTM has peephole connections (EltFilter on the cell state);
  * the output gate peeks at the OLD cell state, not the updated one;
  * layer 0 prediction is clipped to [0, 1], higher layers use plain ReLU;
  * the error E at each step is computed from the PREVIOUS step's prediction P.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv(in_ch, out_ch, k=3, bias=True):
    """3x3 conv with Chainer-1.x style init: N(0, sqrt(1 / (k*k*in_ch))), bias 0."""
    conv = nn.Conv2d(in_ch, out_ch, k, padding=k // 2, bias=bias)
    nn.init.normal_(conv.weight, 0.0, math.sqrt(1.0 / (k * k * in_ch)))
    if bias:
        nn.init.zeros_(conv.bias)
    return conv


class EltFilter(nn.Module):
    """Element-wise (per-position, per-channel) weight: y = x * W, no bias."""

    def __init__(self, width, height, channels):
        super().__init__()
        std = math.sqrt(1.0 / (width * height * channels))
        self.W = nn.Parameter(torch.randn(1, channels, height, width) * std)

    def forward(self, x):
        return x * self.W


class ConvLSTM(nn.Module):
    def __init__(self, width, height, in_channels, out_channels):
        super().__init__()
        self.in_channels = tuple(in_channels)
        self.state_size = (out_channels, height, width)

        for g in 'ifco':
            setattr(self, f'h_{g}', _conv(out_channels, out_channels))
        for g in 'ifo':  # no peephole for the candidate cell
            setattr(self, f'c_{g}', EltFilter(width, height, out_channels))
        for n, ch in enumerate(self.in_channels):
            for g in 'ifco':
                setattr(self, f'x_{g}{n}', _conv(ch, out_channels, bias=False))

        self.h = None
        self.c = None

    def reset_state(self):
        self.h = None
        self.c = None

    def detach_state(self):
        if self.h is not None:
            self.h = self.h.detach()
            self.c = self.c.detach()

    def _x(self, gate, xs):
        out = getattr(self, f'x_{gate}0')(xs[0])
        for n in range(1, len(self.in_channels)):
            out = out + getattr(self, f'x_{gate}{n}')(xs[n])
        return out

    def forward(self, xs):
        if self.h is None:
            shape = (xs[0].shape[0],) + self.state_size
            self.h = xs[0].new_zeros(shape)
            self.c = xs[0].new_zeros(shape)
        h, c = self.h, self.c

        i = torch.sigmoid(self._x('i', xs) + self.h_i(h) + self.c_i(c))
        f = torch.sigmoid(self._x('f', xs) + self.h_f(h) + self.c_f(c))
        g = torch.tanh(self._x('c', xs) + self.h_c(h))
        c_new = f * c + i * g
        # As in the original net.py: output gate uses the OLD cell state c.
        o = torch.sigmoid(self._x('o', xs) + self.h_o(h) + self.c_o(c))
        h_new = o * torch.tanh(c_new)

        self.c, self.h = c_new, h_new
        return h_new


class PredNet(nn.Module):
    def __init__(self, width, height, channels, r_channels=None):
        super().__init__()
        channels = list(channels)
        r_channels = list(r_channels) if r_channels is not None else list(channels)
        self.layers = len(channels)
        if width % (2 ** (self.layers - 1)) or height % (2 ** (self.layers - 1)):
            raise ValueError('width and height must be divisible by %d for %d layers'
                             % (2 ** (self.layers - 1), self.layers))

        self.sizes = []  # (channels, height, width) per layer
        w, h = width, height
        for n in range(self.layers):
            self.sizes.append((channels[n], h, w))
            w, h = w // 2, h // 2

        for n in range(self.layers):
            ch, h, w = self.sizes[n]
            if n != 0:
                setattr(self, f'ConvA{n}', _conv(channels[n - 1] * 2, ch))
            setattr(self, f'ConvP{n}', _conv(r_channels[n], ch))
            if n == self.layers - 1:
                in_ch = (ch * 2,)
            else:
                in_ch = (ch * 2, r_channels[n + 1])
            setattr(self, f'ConvLSTM{n}', ConvLSTM(w, h, in_ch, r_channels[n]))

        self.P = [None] * self.layers

    def reset_state(self):
        self.P = [None] * self.layers
        for n in range(self.layers):
            getattr(self, f'ConvLSTM{n}').reset_state()

    def detach_state(self):
        """Cut the graph (truncated BPTT); call after each backward()."""
        self.P = [p.detach() if p is not None else None for p in self.P]
        for n in range(self.layers):
            getattr(self, f'ConvLSTM{n}').detach_state()

    def forward(self, x):
        for n in range(self.layers):
            if self.P[n] is None:
                self.P[n] = x.new_zeros((x.shape[0],) + self.sizes[n])

        # Bottom-up: errors against the previous predictions.
        E = [None] * self.layers
        for n in range(self.layers):
            if n == 0:
                A = x
            else:
                A = F.max_pool2d(F.relu(getattr(self, f'ConvA{n}')(E[n - 1])), 2, 2)
            E[n] = torch.cat((F.relu(A - self.P[n]), F.relu(self.P[n] - A)), 1)

        # Top-down: update the ConvLSTM states and make new predictions.
        R = [None] * self.layers
        for n in reversed(range(self.layers)):
            lstm = getattr(self, f'ConvLSTM{n}')
            if n == self.layers - 1:
                R[n] = lstm((E[n],))
            else:
                upR = F.interpolate(R[n + 1], scale_factor=2, mode='nearest')
                R[n] = lstm((E[n], upR))
            p = getattr(self, f'ConvP{n}')(R[n])
            self.P[n] = torch.clamp(p, 0.0, 1.0) if n == 0 else F.relu(p)

        return self.P[0]


if __name__ == '__main__':
    model = PredNet(160, 120, [3, 48, 96, 192])
    x = torch.rand(1, 3, 120, 160)
    print(model(x).shape, sum(p.numel() for p in model.parameters()), 'parameters')
