import cv2
import numpy as np
import os

def read_image_gray(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img

def read_image_color(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img

def flow_to_color(flow):
    """
    Convert flow (HxWx2) to a color visualization (BGR uint8).
    """
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1], angleInDegrees=True)
    hsv = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
    hsv[..., 0] = (ang / 2).astype(np.uint8)        # Hue: 0-180
    hsv[..., 1] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    hsv[..., 2] = 255
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return bgr

def draw_arrowed_flow(img, flow, step=16, color=(0,255,0), thickness=1):
    """
    Draw arrows on a copy of `img` representing flow vectors sampled every `step`.
    img: BGR image (HxWx3) or gray expanded to 3 channels
    flow: HxWx2 float
    """
    import numpy as np
    h, w = flow.shape[:2]
    viz = img.copy()
    ys, xs = np.mgrid[step//2:h:step, step//2:w:step].astype(int)
    fx = flow[ys, xs, 0]
    fy = flow[ys, xs, 1]
    for (x, y, u, v) in zip(xs.flatten(), ys.flatten(), fx.flatten(), fy.flatten()):
        pt1 = (int(x), int(y))
        pt2 = (int(round(x + u)), int(round(y + v)))
        cv2.arrowedLine(viz, pt1, pt2, color, thickness, tipLength=0.3)
    return viz

def ensure_dir_for_file(path):
    d = os.path.dirname(path)
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)
