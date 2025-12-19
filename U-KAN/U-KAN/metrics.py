import numpy as np
import torch
import torch.nn.functional as F

from medpy.metric.binary import jc, dc, hd, hd95, recall, specificity, precision


def _to_numpy(output, target):
    if torch.is_tensor(output):
        output = torch.sigmoid(output).data.cpu().numpy()
    if torch.is_tensor(target):
        target = target.data.cpu().numpy()
    return output, target


def iou_score(output, target):
    """Compute mean IoU/Dice over samples that contain foreground.

    Background-only masks (all zeros) are ignored, returning None metrics and 0 valid count.
    """
    smooth = 1e-5

    output, target = _to_numpy(output, target)
    output_ = output > 0.5
    target_ = target > 0.5

    ious, dices, hd95s = [], [], []
    for out, tgt in zip(output_, target_):
        if tgt.sum() == 0:
            # skip pure background patch
            continue

        intersection = (out & tgt).sum()
        union = (out | tgt).sum()
        iou = (intersection + smooth) / (union + smooth)
        dice = (2 * iou) / (iou + 1)
        try:
            hd95_val = hd95(out, tgt)
        except Exception:
            hd95_val = 0.0

        ious.append(iou)
        dices.append(dice)
        hd95s.append(hd95_val)

    if len(ious) == 0:
        return None, None, None, 0

    return float(np.mean(ious)), float(np.mean(dices)), float(np.mean(hd95s)), len(ious)


def dice_coef(output, target):
    smooth = 1e-5

    output = torch.sigmoid(output).view(-1).data.cpu().numpy()
    target = target.view(-1).data.cpu().numpy()
    intersection = (output * target).sum()

    return (2. * intersection + smooth) / \
        (output.sum() + target.sum() + smooth)

def indicators(output, target):
    """Compute medpy metrics only on samples with foreground in target."""
    output, target = _to_numpy(output, target)
    output_ = output > 0.5
    target_ = target > 0.5

    ious, dices, hds, hd95s, recalls, specs, precs = ([] for _ in range(7))

    for out, tgt in zip(output_, target_):
        if tgt.sum() == 0:
            # skip pure background patch
            continue
        ious.append(jc(out, tgt))
        dices.append(dc(out, tgt))
        try:
            hds.append(hd(out, tgt))
            hd95s.append(hd95(out, tgt))
        except RuntimeError:
            hds.append(0.0)
            hd95s.append(0.0)
        recalls.append(recall(out, tgt))
        specs.append(specificity(out, tgt))
        precs.append(precision(out, tgt))

    if len(ious) == 0:
        return (None, None, None, None, None, None, None, 0)

    return (
        float(np.mean(ious)),
        float(np.mean(dices)),
        float(np.mean(hds)),
        float(np.mean(hd95s)),
        float(np.mean(recalls)),
        float(np.mean(specs)),
        float(np.mean(precs)),
        len(ious),
    )
