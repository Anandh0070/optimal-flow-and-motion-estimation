#!/usr/bin/env python3
"""
Evaluate a method (currently Farneback) on a directory of image sequences.
If ground-truth .flo files are provided (matching basenames), compute mean EPE.
"""

import argparse
import os
from glob import glob
import numpy as np
import struct

from src.utils import read_image_gray
from src.classical.farneback import farneback_flow
from src.evaluate import endpoint_error

def read_flo(path):
    """
    Read Middlebury .flo file (PIEH) format
    Returns H x W x 2 float32
    """
    with open(path, 'rb') as f:
        magic = f.read(4)
        if magic != b'PIEH':
            raise ValueError("Invalid .flo file (missing PIEH)")
        w = struct.unpack('<i', f.read(4))[0]
        h = struct.unpack('<i', f.read(4))[0]
        data = np.frombuffer(f.read(), dtype=np.float32)
        if data.size != (h * w * 2):
            raise ValueError(f"Size mismatch in .flo: expected {h*w*2}, got {data.size}")
        data = data.reshape((h, w, 2))
        return data

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help='dir with image sequence (at least two images)')
    parser.add_argument('--gt', default=None, help='dir with ground truth .flo files (optional)')
    parser.add_argument('--method', default='farneback', choices=['farneback'])
    args = parser.parse_args()

    imgs = sorted([p for p in glob(os.path.join(args.input, '*')) if p.lower().endswith(('.png','.jpg','.jpeg'))])
    if len(imgs) < 2:
        raise RuntimeError("Need at least two images in input directory")

    epe_vals = []
    for i in range(len(imgs) - 1):
        a = imgs[i]; b = imgs[i+1]
        ga = read_image_gray(a)
        gb = read_image_gray(b)
        if args.method == 'farneback':
            pred = farneback_flow(ga, gb)
        else:
            raise RuntimeError("Method not supported in this evaluator")

        if args.gt:
            base = os.path.basename(a).rsplit('.', 1)[0]
            gt_path = os.path.join(args.gt, base + '.flo')
            if os.path.exists(gt_path):
                gt = read_flo(gt_path)
                mean_epe, _ = endpoint_error(pred, gt)
                epe_vals.append(mean_epe)

    if epe_vals:
        print(f"Mean EPE over dataset: {float(np.mean(epe_vals)):.4f}")
    else:
        print("No ground truth .flo files found; no EPE computed.")
