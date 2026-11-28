"""Load weights saved by the original Chainer code (models/*.model, npz format)
into the PyTorch PredNet.

Chainer keys look like 'predictor/ConvLSTM0/x_i0/W'. They map to PyTorch names
by dropping 'predictor/', turning '/' into '.', and renaming W->weight, b->bias
for convolutions (EltFilter peephole weights c_i/c_f/c_o keep the name 'W').

Usage:
    python convert_chainer.py models/500000.model prednet_500k.pt
"""
import argparse

import numpy as np
import torch

import net


def chainer_key_to_torch(key):
    parts = key.split('/')
    if parts[0] == 'predictor':
        parts = parts[1:]
    *mods, name = parts
    if mods[-1] in ('c_i', 'c_f', 'c_o'):
        pname = 'W'
    else:
        pname = {'W': 'weight', 'b': 'bias'}[name]
    return '.'.join(mods + [pname])


def load_chainer_npz(model, path):
    data = np.load(path)
    state = model.state_dict()
    used = set()
    for key in data.files:
        tkey = chainer_key_to_torch(key)
        if tkey not in state:
            raise KeyError('Chainer key %r -> %r not found in the PyTorch model '
                           '(different --size/--channels?)' % (key, tkey))
        arr = torch.from_numpy(np.asarray(data[key], dtype=np.float32))
        if arr.shape != state[tkey].shape:
            raise ValueError('Shape mismatch for %s: file %s vs model %s'
                             % (tkey, tuple(arr.shape), tuple(state[tkey].shape)))
        state[tkey] = arr
        used.add(tkey)
    missing = sorted(set(state) - used)
    if missing:
        raise KeyError('Parameters not found in the Chainer file: %s' % missing[:5])
    model.load_state_dict(state)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Convert a Chainer PredNet .model file to PyTorch')
    p.add_argument('input')
    p.add_argument('output')
    p.add_argument('--size', '-s', default='160,120', help='width,height')
    p.add_argument('--channels', '-c', default='3,48,96,192')
    a = p.parse_args()
    w, h = (int(v) for v in a.size.split(','))
    model = net.PredNet(w, h, [int(v) for v in a.channels.split(',')])
    load_chainer_npz(model, a.input)
    torch.save({'model': model.state_dict()}, a.output)
    print('saved', a.output)
