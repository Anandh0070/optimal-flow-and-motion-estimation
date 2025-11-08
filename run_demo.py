#!/usr/bin/env python3
"""
CLI demo to run optical flow on a pair of images or a sequence folder.

Examples:
  python scripts/run_demo.py --method farneback --input data/sequence --output experiments/out_farneback.png
  python scripts/run_demo.py --method lucas_kanade --input "img1.png,img2.png" --output out_lk.png
"""

import argparse
import os
import cv2
import numpy as np

from src.utils import read_image_gray, read_image_color, flow_to_color, ensure_dir_for_file, draw_arrowed_flow
from src.classical.farneback import farneback_flow
from src.classical.lucas_kanade import sparse_lk
from src.classical.horn_schunck import horn_schunck

def run_pair(prev_path, next_path, method='farneback', out_path=None, draw_arrows=False):
    prev = read_image_gray(prev_path)
    nxt = read_image_gray(next_path)

    if method == 'farneback':
        flow = farneback_flow(prev, nxt)
    elif method == 'lucas_kanade':
        p0, p1, st = sparse_lk(prev, nxt)
        flow = np.zeros((prev.shape[0], prev.shape[1], 2), dtype='float32')
        if p0 is not None and p1 is not None:
            for (x0, y0), (x1, y1), s in zip(p0.reshape(-1,2), p1.reshape(-1,2), st.reshape(-1)):
                if s:
                    # store flow at nearest integer pixel of the source point
                    ix = int(round(x0)); iy = int(round(y0))
                    if 0 <= iy < flow.shape[0] and 0 <= ix < flow.shape[1]:
                        flow[iy, ix, 0] = (x1 - x0)
                        flow[iy, ix, 1] = (y1 - y0)
    elif method == 'horn_schunck':
        im1 = prev.astype('float32') / 255.0
        im2 = nxt.astype('float32') / 255.0
        flow = horn_schunck(im1, im2, alpha=1.0, niter=100)
    else:
        raise ValueError("Unknown method: " + method)

    color = flow_to_color(flow)
    if draw_arrows:
        # overlay arrows on top of the color image
        bgr = color.copy()
        arrows = draw_arrowed_flow(bgr, flow, step=16)
        color = arrows

    if out_path:
        ensure_dir_for_file(out_path)
        cv2.imwrite(out_path, color)
    return flow, color

def parse_input_path(inp):
    """
    If inp is a directory, choose first two images inside.
    If inp contains a comma, split into two paths "img1,img2".
    """
    if os.path.isdir(inp):
        imgs = sorted([os.path.join(inp, f) for f in os.listdir(inp) if f.lower().endswith(('.png','.jpg','.jpeg'))])
        if len(imgs) < 2:
            raise RuntimeError("Need at least two images in directory")
        return imgs[0], imgs[1]
    if ',' in inp:
        a, b = inp.split(',', 1)
        a = a.strip(); b = b.strip()
        if not (os.path.exists(a) and os.path.exists(b)):
            raise FileNotFoundError("One of the provided files does not exist")
        return a, b
    raise RuntimeError("Input must be a directory or two image paths separated by a comma")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', choices=['farneback', 'lucas_kanade', 'horn_schunck'], default='farneback')
    parser.add_argument('--input', required=True, help='directory (sequence) or two images separated by comma: img1.png,img2.png')
    parser.add_argument('--output', default=None, help='output visualization path')
    parser.add_argument('--arrows', action='store_true', help='draw arrow visualization overlay')
    args = parser.parse_args()

    prev_path, next_path = parse_input_path(args.input)
    flow, vis = run_pair(prev_path, next_path, method=args.method, out_path=args.output, draw_arrows=args.arrows)
    print("Done. Output saved to:", args.output)
