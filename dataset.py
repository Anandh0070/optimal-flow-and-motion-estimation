import os
from glob import glob
from typing import List, Tuple

def load_image_pairs_from_dir(dir_path, exts=('.png', '.jpg', '.jpeg', '.bmp')):
    """
    Return list of (prev, next) sorted image path pairs found in `dir_path`.
    If filenames are a sequence (0001.png, 0002.png, ...), pairs are (i, i+1).
    """
    files = sorted([p for p in glob(os.path.join(dir_path, '*')) if p.lower().endswith(exts)])
    pairs = []
    if len(files) >= 2:
        for i in range(len(files) - 1):
            pairs.append((files[i], files[i+1]))
    return pairs
