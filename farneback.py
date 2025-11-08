import cv2
import numpy as np

def farneback_flow(prev_gray, next_gray, **kwargs):
    """
    Dense optical flow via Farneback.
    prev_gray, next_gray: single-channel uint8 images
    kwargs: overrides for parameters; defaults chosen for moderate quality.
    Returns: HxWx2 float32 flow
    """
    pyr_scale = kwargs.get('pyr_scale', 0.5)
    levels = kwargs.get('levels', 3)
    winsize = kwargs.get('winsize', 15)
    iterations = kwargs.get('iterations', 3)
    poly_n = kwargs.get('poly_n', 5)
    poly_sigma = kwargs.get('poly_sigma', 1.2)
    flags = kwargs.get('flags', 0)
    flow = cv2.calcOpticalFlowFarneback(prev_gray, next_gray, None,
                                        pyr_scale, levels, winsize,
                                        iterations, poly_n, poly_sigma, flags)
    return flow.astype('float32')
