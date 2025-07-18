# File: utils/evaluation_helpers.py

def _metric_containers():
    """Create empty metric containers."""
    return dict(
        loss             = 0.,
        iou_025_correct  = 0, iou_025_failed  = 0,
        iou_050_correct  = 0, iou_050_failed  = 0,
        giou_025_correct = 0, giou_025_failed = 0,
        giou_050_correct = 0, giou_050_failed = 0
    )

def _update_metric_dict(m, key, inc=1): 
    """Update metric dictionary."""
    m[key] += inc