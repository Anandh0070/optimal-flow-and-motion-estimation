import numpy as np

def endpoint_error(pred_flow, gt_flow, valid_mask=None):
    """
    Compute EPE (End-Point Error) between predicted and ground-truth flow.
    pred_flow, gt_flow: HxWx2 float arrays
    valid_mask: optional HxW boolean or 0/1 mask to indicate valid pixels
    Returns: (mean_epe, epe_map)
    """
    assert pred_flow.shape == gt_flow.shape, "Flow shapes must match"
    epe_map = np.linalg.norm(pred_flow - gt_flow, axis=2)
    if valid_mask is not None:
        valid = valid_mask > 0
        if valid.sum() == 0:
            return float('nan'), epe_map
        return float(np.mean(epe_map[valid])), epe_map
    else:
        return float(np.mean(epe_map)), epe_map
