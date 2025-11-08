import numpy as np
from scipy.ndimage import convolve

def horn_schunck(im1, im2, alpha=1.0, niter=100):
    """
    A simple Horn-Schunck implementation.
    im1, im2: grayscale float images normalized to [0,1]
    alpha: regularization weight
    niter: number of iterations
    Returns: HxWx2 float32 flow (u,v)
    """
    # initialize
    u = np.zeros_like(im1)
    v = np.zeros_like(im1)

    # derivatives (simple finite differences via kernels)
    fx = convolve(im1, [[-1,1],[-1,1]]) * 0.25 + convolve(im2, [[-1,1],[-1,1]]) * 0.25
    fy = convolve(im1, [[-1,-1],[1,1]]) * 0.25 + convolve(im2, [[-1,-1],[1,1]]) * 0.25
    ft = convolve(im2, np.ones((2,2))) * 0.25 - convolve(im1, np.ones((2,2))) * 0.25

    kernel = np.array([[0,1,0],[1,0,1],[0,1,0]], dtype=float) / 4.0

    for _ in range(niter):
        u_bar = convolve(u, kernel)
        v_bar = convolve(v, kernel)
        denom = alpha**2 + fx**2 + fy**2
        # avoid division by zero
        denom[denom == 0] = 1e-9
        term = (fx * u_bar + fy * v_bar + ft) / denom
        u = u_bar - fx * term
        v = v_bar - fy * term

    flow = np.stack([u, v], axis=-1).astype('float32')
    return flow
