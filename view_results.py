#!/usr/bin/env python3
"""Make overview images from the output of `python main.py --test ...`.

main.py --test writes, per list entry i, into result/:
    test_<i>x.jpg      the input frame
    test_<i>y_0.jpg    the network's prediction of the NEXT frame
    test_<i>y_<j>.jpg  extended predictions (j = 1..--ext), every --input_len frames

This script reads those files and writes into --out (default result_view/):
    panel_<i>.png   input | prediction | |prediction - input| (amplified) | optical flow
                    (flow from the input to the prediction: hue = direction, brightness = size)
    ext_<i>.png     input, prediction, and the extended predictions side by side
    flow_summary.csv   i, mean_dx, mean_dy, mean_magnitude of that flow (pixels)

For a static illusion image the real next frame equals the input, so everything the
network "adds" in the prediction is apparent motion that the network expects.

Note: the files in result/ are 8-bit JPEGs, so very small differences are partly
compression noise. Compare against a control image without illusion to see the noise level.

Usage:
    python view_results.py
    python view_results.py --result result_snakes --out view_snakes --gain 10 --flow_ref 0.3
"""
import argparse
import csv
import glob
import os
import re

import cv2
import numpy as np


def load(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)  # BGR uint8
    if img is None:
        raise FileNotFoundError(path)
    return img


def upscale(img, scale):
    if scale == 1:
        return img
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)


def label(img, text, scale):
    out = img.copy()
    fs, th = 0.4 * scale, max(1, scale // 2)
    pos = (4 * scale, 14 * scale)
    cv2.putText(out, text, pos, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.putText(out, text, pos, cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th, cv2.LINE_AA)
    return out


def optical_flow(a, b):
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    return cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 3, 15, 3, 5, 1.2, 0)


def flow_to_bgr(flow, ref):
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.zeros(flow.shape[:2] + (3,), np.uint8)
    hsv[..., 0] = np.clip(ang * 90 / np.pi, 0, 179).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(mag / ref * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--result', default='result', help='folder written by main.py --test')
    ap.add_argument('--out', default='result_view', help='folder for the overview images')
    ap.add_argument('--gain', type=float, default=8.0, help='amplification of the difference image')
    ap.add_argument('--flow_ref', type=float, default=0.5,
                    help='flow size (pixels) shown at full brightness')
    ap.add_argument('--scale', type=int, default=3, help='integer enlargement of the images')
    args = ap.parse_args()

    indices = []
    for p in glob.glob(os.path.join(args.result, 'test_*x.jpg')):
        m = re.search(r'test_(\d+)x\.jpg$', p)
        if m:
            indices.append(int(m.group(1)))
    indices.sort()
    if not indices:
        raise SystemExit('No test_<i>x.jpg files in %s. Run main.py --test first.' % args.result)

    os.makedirs(args.out, exist_ok=True)
    s = args.scale
    rows = []
    for i in indices:
        xp = os.path.join(args.result, 'test_%dx.jpg' % i)
        yp = os.path.join(args.result, 'test_%dy_0.jpg' % i)
        if not os.path.exists(yp):
            continue
        x, y0 = load(xp), load(yp)

        diff = np.clip(np.abs(y0.astype(np.int16) - x.astype(np.int16)) * args.gain, 0, 255).astype(np.uint8)
        flow = optical_flow(x, y0)
        mag = np.hypot(flow[..., 0], flow[..., 1])
        rows.append([i, float(flow[..., 0].mean()), float(flow[..., 1].mean()), float(mag.mean())])

        tiles = [label(upscale(x, s), 'input', s),
                 label(upscale(y0, s), 'prediction', s),
                 label(upscale(diff, s), 'diff x%g' % args.gain, s),
                 label(upscale(flow_to_bgr(flow, args.flow_ref), s), 'flow', s)]
        cv2.imwrite(os.path.join(args.out, 'panel_%06d.png' % i), np.hstack(tiles))

        # extended predictions (only exist for some i)
        ext = [y0]
        j = 1
        while os.path.exists(os.path.join(args.result, 'test_%dy_%d.jpg' % (i, j))):
            ext.append(load(os.path.join(args.result, 'test_%dy_%d.jpg' % (i, j))))
            j += 1
        if len(ext) > 1:
            names = ['input'] + ['pred +%d' % (k + 1) for k in range(len(ext))]
            tiles = [label(upscale(im, s), n, s) for im, n in zip([x] + ext, names)]
            cv2.imwrite(os.path.join(args.out, 'ext_%06d.png' % i), np.hstack(tiles))

    with open(os.path.join(args.out, 'flow_summary.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['i', 'mean_dx', 'mean_dy', 'mean_magnitude'])
        w.writerows(rows)

    print('Wrote %d panels to %s/ (see also flow_summary.csv)' % (len(rows), args.out))
    print('Make a video:  ffmpeg -framerate 10 -i %s/panel_%%06d.png -pix_fmt yuv420p %s/overview.mp4'
          % (args.out, args.out))


if __name__ == '__main__':
    main()
