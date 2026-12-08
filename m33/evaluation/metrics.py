"""Semantic segmentation evaluation metrics: mIoU, mAcc, aAcc, Head/Medium/Tail groups, and Boundary F1."""

import numpy as np

from m33.core.labels import CLASS_GROUPS, CLASS_TO_ID, CLASSES, IGNORE

try:
    import cv2
except ImportError:
    cv2 = None


def _dilate_binary(mask_bool, radius):
    """Binary morphological dilation with circular/ellipse structuring element of given pixel radius."""
    if radius <= 0 or not mask_bool.any():
        return mask_bool
    if cv2 is not None:
        k = 2 * int(radius) + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        return cv2.dilate(mask_bool.astype(np.uint8), kernel, iterations=1) > 0
    # Pure NumPy fallback (Manhattan/square neighborhood)
    h, w = mask_bool.shape
    padded = np.pad(mask_bool, radius, mode="constant", constant_values=False)
    out = np.zeros_like(mask_bool, dtype=bool)
    r2 = radius * radius
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy <= r2:
                out |= padded[radius + dy : radius + dy + h, radius + dx : radius + dx + w]
    return out


def extract_class_boundary(binary_mask):
    """Return 1-pixel inner/outer contour pixels of a boolean class mask."""
    if not binary_mask.any():
        return np.zeros_like(binary_mask, dtype=bool)
    if cv2 is not None:
        u8 = binary_mask.astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        eroded = cv2.erode(u8, kernel, iterations=1)
        return (u8 - eroded) > 0
    # 4-connected erosion fallback
    padded = np.pad(binary_mask, 1, mode="constant", constant_values=False)
    eroded = (
        padded[1:-1, 1:-1]
        & padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    return binary_mask & (~eroded)


def compute_boundary_f1_pair(target, prediction, tolerance_px=4, valid_mask=None):
    """Compute per-class boundary match counts (gt_matched, gt_total, pred_matched, pred_total) on one image."""
    if target.shape != prediction.shape:
        raise ValueError(f"Target shape {target.shape} != prediction shape {prediction.shape}.")
    num_cls = len(CLASSES)
    gt_match = np.zeros(num_cls, dtype=np.int64)
    gt_total = np.zeros(num_cls, dtype=np.int64)
    pr_match = np.zeros(num_cls, dtype=np.int64)
    pr_total = np.zeros(num_cls, dtype=np.int64)

    valid = (target != IGNORE) if valid_mask is None else ((target != IGNORE) & valid_mask)
    if not valid.any():
        return gt_match, gt_total, pr_match, pr_total

    present_gt = set(int(x) for x in np.unique(target[valid]) if 0 <= int(x) < num_cls)
    present_pr = set(int(x) for x in np.unique(prediction[valid]) if 0 <= int(x) < num_cls)
    active = present_gt | present_pr

    for cid in active:
        gt_bin = (target == cid) & valid
        pr_bin = (prediction == cid) & valid
        gt_b = extract_class_boundary(gt_bin) & valid
        pr_b = extract_class_boundary(pr_bin) & valid

        gt_cnt = int(gt_b.sum())
        pr_cnt = int(pr_b.sum())
        gt_total[cid] = gt_cnt
        pr_total[cid] = pr_cnt

        if gt_cnt > 0 and pr_cnt > 0:
            pr_dil = _dilate_binary(pr_b, tolerance_px)
            gt_dil = _dilate_binary(gt_b, tolerance_px)
            gt_match[cid] = int((gt_b & pr_dil).sum())
            pr_match[cid] = int((pr_b & gt_dil).sum())

    return gt_match, gt_total, pr_match, pr_total


class BoundaryF1Metrics:
    """Accumulates Boundary Precision, Recall, and F1 (BF1 @ tolerance_px) across an evaluation split."""

    def __init__(self, tolerance_px=4):
        self.tolerance_px = int(tolerance_px)
        self.num_classes = len(CLASSES)
        self.gt_match = np.zeros(self.num_classes, dtype=np.int64)
        self.gt_total = np.zeros(self.num_classes, dtype=np.int64)
        self.pr_match = np.zeros(self.num_classes, dtype=np.int64)
        self.pr_total = np.zeros(self.num_classes, dtype=np.int64)
        self.image_count = 0

    def update(self, target, prediction, valid_mask=None):
        gm, gt, pm, pt = compute_boundary_f1_pair(
            target, prediction, tolerance_px=self.tolerance_px, valid_mask=valid_mask
        )
        self.gt_match += gm
        self.gt_total += gt
        self.pr_match += pm
        self.pr_total += pt
        self.image_count += 1

    def summarize(self):
        per_class = {}
        f1_vals = []
        for idx, name in enumerate(CLASSES):
            gt = int(self.gt_total[idx])
            pt = int(self.pr_total[idx])
            gm = int(self.gt_match[idx])
            pm = int(self.pr_match[idx])
            rec = float(gm / gt) if gt > 0 else None
            prec = float(pm / pt) if pt > 0 else None
            if gt > 0 and pt > 0 and (prec + rec) > 0:
                bf1 = float(2.0 * prec * rec / (prec + rec))
            elif gt > 0:
                bf1 = 0.0
            else:
                bf1 = None
            if gt > 0 and bf1 is not None:
                f1_vals.append(bf1)
            per_class[name] = {
                "bf1": bf1,
                "precision": prec,
                "recall": rec,
                "gt_boundary_pixels": gt,
                "pred_boundary_pixels": pt,
            }

        tot_gt = int(self.gt_total.sum())
        tot_pt = int(self.pr_total.sum())
        micro_rec = float(self.gt_match.sum() / tot_gt) if tot_gt > 0 else None
        micro_prec = float(self.pr_match.sum() / tot_pt) if tot_pt > 0 else None
        micro_bf1 = (
            float(2.0 * micro_prec * micro_rec / (micro_prec + micro_rec))
            if (micro_prec is not None and micro_rec is not None and (micro_prec + micro_rec) > 0)
            else None
        )
        return {
            "tolerance_px": self.tolerance_px,
            "image_count": self.image_count,
            "mean_bf1": float(np.mean(f1_vals)) if f1_vals else None,
            "micro_bf1": micro_bf1,
            "micro_precision": micro_prec,
            "micro_recall": micro_rec,
            "classes_in_mean": len(f1_vals),
            "classes": per_class,
        }


class SegmentationMetrics:
    """Accumulates a 19x19 pixel confusion matrix with per-class IoU/Acc/F1 and Head/Medium/Tail mIoU."""

    def __init__(self):
        self.num_classes = len(CLASSES)
        self.confusion = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        self.image_count = 0

    def update(self, target, prediction):
        if target.shape != prediction.shape:
            raise ValueError(f"Target shape {target.shape} != prediction shape {prediction.shape}.")
        valid = target != IGNORE
        if not valid.any():
            self.image_count += 1
            return
        truth = target[valid].astype(np.int64)
        guess = prediction[valid].astype(np.int64)
        if np.any((truth < 0) | (truth >= self.num_classes) | (guess < 0) | (guess >= self.num_classes)):
            raise ValueError("Invalid class ID encountered on an evaluated pixel.")
        counts = np.bincount(self.num_classes * truth + guess, minlength=self.num_classes * self.num_classes)
        self.confusion += counts.reshape(self.num_classes, self.num_classes)
        self.image_count += 1

    def summarize(self):
        tp = np.diag(self.confusion)
        gt = self.confusion.sum(axis=1)
        pred = self.confusion.sum(axis=0)
        union = gt + pred - tp
        valid = union > 0
        supported = gt > 0

        iou = np.divide(tp, union, out=np.zeros(self.num_classes, dtype=np.float64), where=valid)
        recall = np.divide(tp, gt, out=np.zeros(self.num_classes, dtype=np.float64), where=supported)
        precision = np.divide(tp, pred, out=np.zeros(self.num_classes, dtype=np.float64), where=(pred > 0))
        f1 = np.divide(2.0 * tp, gt + pred, out=np.zeros(self.num_classes, dtype=np.float64), where=((gt + pred) > 0))

        total_valid = int(gt.sum())
        classes = {
            name: {
                "iou": float(iou[i]) if valid[i] else None,
                "precision": float(precision[i]) if pred[i] > 0 else None,
                "recall": float(recall[i]) if supported[i] else None,
                "f1": float(f1[i]) if (gt[i] + pred[i]) > 0 else None,
                "gt_pixels": int(gt[i]),
                "pred_pixels": int(pred[i]),
            }
            for i, name in enumerate(CLASSES)
        }

        group_miou = {}
        for grp_name, grp_classes in CLASS_GROUPS.items():
            ids = [CLASS_TO_ID[c] for c in grp_classes if supported[CLASS_TO_ID[c]]]
            group_miou[grp_name] = float(iou[ids].mean()) if ids else None

        fw_iou = float((gt[supported] * iou[supported]).sum() / total_valid) if (total_valid > 0 and supported.any()) else None
        no_train_mask = supported.copy()
        no_train_mask[CLASS_TO_ID["train"]] = False
        miou_18 = float(iou[no_train_mask].mean()) if no_train_mask.any() else None

        return {
            "miou": float(iou[supported].mean()) if supported.any() else None,
            "miou_18_no_train": miou_18,
            "fw_iou": fw_iou,
            "macc": float(recall[supported].mean()) if supported.any() else None,
            "mf1": float(f1[supported].mean()) if supported.any() else None,
            "pixel_accuracy": float(tp.sum() / total_valid) if total_valid > 0 else None,
            "group_miou": group_miou,
            "image_count": self.image_count,
            "valid_pixels": total_valid,
            "classes_in_mean": int(supported.sum()),
            "classes": classes,
        }
