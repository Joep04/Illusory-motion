"""PyTorch port of main.py from Watanabe et al. (2018), doi:10.3389/fpsyg.2018.00345
(derived from their Apache-2.0 licensed Chainer code).

Training semantics are kept the same as the original:
  * batch size 1, one sequence of frames processed step by step;
  * the input at step t is the REAL frame t, the target is the real frame t+1;
  * the loss is the SUM of per-step MSE over a window of --bprop frames,
    then backward + Adam step, then the recurrent state is detached
    (truncated BPTT);
  * the state is reset at the start of every sequence.

Examples:
    python main.py --sequences train_sequences.txt --root . --save 20000
    python main.py --test --images data/test_list.txt --initmodel models/500000.pt --input_len 20 --ext 2
"""
import argparse
import contextlib
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import net
from convert_chainer import load_chainer_npz


def parse_args():
    p = argparse.ArgumentParser(description='PredNet (PyTorch)')
    p.add_argument('--images', '-i', default='', help='Path to ONE image list file')
    p.add_argument('--sequences', '-seq', default='',
                   help='Path to a file listing several image list files')
    p.add_argument('--device', default='auto', help="'auto', 'cpu', 'cuda' or 'cuda:0'")
    p.add_argument('--root', '-r', default='.', help='Root directory of list/image files')
    p.add_argument('--initmodel', default='',
                   help='Initial weights: .pt/.pth (PyTorch) or Chainer .model/.npz')
    p.add_argument('--resume', default='', help='Full PyTorch checkpoint (model+optimizer)')
    p.add_argument('--size', '-s', default='160,120', help='width,height (pixels)')
    p.add_argument('--channels', '-c', default='3,48,96,192')
    p.add_argument('--offset', '-o', default='0,0', help='Center-crop offset x,y (pixels)')
    p.add_argument('--input_len', '-l', type=int, default=50,
                   help='Test: run extended prediction every N frames')
    p.add_argument('--ext', '-e', type=int, default=10,
                   help='Test: number of extended prediction frames')
    p.add_argument('--bprop', type=int, default=20, help='Backprop length (frames)')
    p.add_argument('--save', type=int, default=10000, help='Checkpoint period (frames)')
    p.add_argument('--period', type=int, default=1000000, help='Training length (frames)')
    p.add_argument('--xyz', type=int, default=0, help='1: save input/prediction/target images')
    p.add_argument('--seed', type=int, default=None)
    p.add_argument('--test', action='store_true')
    p.add_argument('--amp', action='store_true',
                   help='bf16 autocast for the forward pass (training only, experimental)')
    args = p.parse_args()
    if not args.images and not args.sequences:
        p.error('Please specify --images or --sequences')
    args.size = [int(v) for v in args.size.split(',')]
    args.channels = [int(v) for v in args.channels.split(',')]
    args.offset = [int(v) for v in args.offset.split(',')]
    return args


def load_list(path, root):
    with open(path) as f:
        return [os.path.join(root, line.split()[0]) for line in f if line.strip()]


def read_image(path, size, offset):
    """Center crop (+offset) to size=(width,height); returns float tensor 1x3xHxW in [0,1]."""
    img = np.asarray(Image.open(path).convert('RGB')).transpose(2, 0, 1)
    top = offset[1] + (img.shape[1] - size[1]) // 2
    left = offset[0] + (img.shape[2] - size[0]) // 2
    if top < 0 or left < 0:
        raise ValueError('%s is smaller than --size; resize frames first '
                         '(generate_image.py -w 160 -g 120)' % path)
    img = img[:, top:top + size[1], left:left + size[0]].astype(np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(img)).unsqueeze(0)


def write_image(t, path):
    """t: CxHxW tensor in [0,1]. Truncates to uint8 like the original."""
    arr = (t.detach().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8).transpose(1, 2, 0)
    Image.fromarray(arr).save(path)


def load_weights(model, path, device):
    if path.endswith(('.pt', '.pth')):
        ckpt = torch.load(path, map_location=device)
        model.load_state_dict(ckpt['model'] if 'model' in ckpt else ckpt)
    else:
        load_chainer_npz(model, path)


def save_checkpoint(path, model, optimizer, count):
    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                'count': count}, path)


def train(args, model, optimizer, sequencelist, device):
    logf = open('log.txt', 'w')
    amp_ctx = ((lambda: torch.autocast(device_type=device.type, dtype=torch.bfloat16))
               if args.amp else contextlib.nullcontext)
    count = 0
    seq = 0
    while count < args.period:
        imagelist = load_list(sequencelist[seq], args.root)
        if not imagelist:
            print('Not found images.')
            break
        model.reset_state()
        loss = 0
        x = read_image(imagelist[0], args.size, args.offset).to(device)

        for i in range(1, len(imagelist)):
            y = read_image(imagelist[i], args.size, args.offset).to(device)
            with amp_ctx():
                pred = model(x)
            pred = pred.float()
            step_loss = F.mse_loss(pred, y)
            loss = loss + step_loss
            print('frameNo:%d' % i)

            if (i + 1) % args.bprop == 0:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                model.detach_state()
                loss = 0
                if args.xyz == 1:
                    tag = 'xyz_images/%d_%d_%d' % (count, seq, i)
                    write_image(x[0], tag + 'x.jpg')
                    write_image(pred[0], tag + 'y.jpg')
                    write_image(y[0], tag + 'z.jpg')
                print('loss:%f' % step_loss.item())
                logf.write('%d, %f\n' % (count, step_loss.item()))
                logf.flush()

            if count % args.save == 0:
                print('save the model and optimizer')
                save_checkpoint('models/%d.pt' % count, model, optimizer, count)

            x = y
            count += 1
            if count >= args.period:
                break
        seq = (seq + 1) % len(sequencelist)


@torch.no_grad()
def test(args, model, sequencelist, device):
    logf = open('loss_prediction.txt', 'w')
    for seq_path in sequencelist:
        imagelist = load_list(seq_path, args.root)
        model.reset_state()
        for i in range(len(imagelist) - 1):
            print('frameNo:%d' % i)
            x = read_image(imagelist[i], args.size, args.offset).to(device)
            y = read_image(imagelist[i + 1], args.size, args.offset).to(device)
            pred = model(x)
            write_image(x[0], 'result/test_%dx.jpg' % i)
            write_image(pred[0], 'result/test_%dy_0.jpg' % i)
            logf.write('%d, %f\n' % (i, F.mse_loss(pred, y).item()))
            logf.flush()

            if i == 0 or (args.input_len > 0 and i % args.input_len != 0):
                continue
            # Extended prediction: feed the model its own predictions.
            x = pred.clone()
            for j in range(args.ext):
                print('extended frameNo:%d' % (j + 1))
                pred = model(x)
                write_image(pred[0], 'result/test_%dy_%d.jpg' % (i, j + 1))
                x = pred.clone()
            model.reset_state()


def main():
    args = parse_args()
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
    device = torch.device('cuda' if (args.device == 'auto' and torch.cuda.is_available())
                          else ('cpu' if args.device == 'auto' else args.device))
    print('Running on', device)
    torch.backends.cudnn.benchmark = True

    model = net.PredNet(args.size[0], args.size[1], args.channels).to(device)
    optimizer = torch.optim.Adam(model.parameters())  # lr=1e-3, same as Chainer's Adam()

    if args.initmodel:
        print('Load model from', args.initmodel)
        load_weights(model, args.initmodel, device)
    if args.resume:
        print('Resume from', args.resume)
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])

    os.makedirs('models', exist_ok=True)
    os.makedirs('result', exist_ok=True)
    if args.xyz == 1:
        os.makedirs('xyz_images', exist_ok=True)

    if args.images:
        sequencelist = [args.images]
    else:
        sequencelist = load_list(args.sequences, args.root)

    print('save the initial model')
    torch.save({'model': model.state_dict()}, 'models/initial.pt')

    if args.test:
        test(args, model, sequencelist, device)
    else:
        train(args, model, optimizer, sequencelist, device)


if __name__ == '__main__':
    main()
