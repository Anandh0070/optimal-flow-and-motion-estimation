import cv2
import numpy as np

def sparse_lk(prev_gray, next_gray, max_corners=1000, quality=0.01, min_dist=7, block_size=7):
    """
    Sparse Lucas-Kanade: detect good features in prev_gray and track to next_gray.
    Returns:
      p0: Nx1x2 float32 initial points (as returned by goodFeaturesToTrack)
      p1: Nx1x2 float32 tracked points (as returned by calcOpticalFlowPyrLK)
      status: Nx1 status array (1 = tracked, 0 = lost)
    """
    p0 = cv2.goodFeaturesToTrack(prev_gray, maxCorners=max_corners, qualityLevel=quality, minDistance=min_dist, blockSize=block_size)
    if p0 is None:
        return None, None, None
    p1, st, err = cv2.calcOpticalFlowPyrLK(prev_gray, next_gray, p0, None)
    return p0, p1, st
