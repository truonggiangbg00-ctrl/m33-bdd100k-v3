"""Training Dataset with multi-scale crop, connected-component feathered Copy-Paste, RFS, and domain-gap aug."""

import math
import random

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset

from m33.core.config import resolve_path
from m33.core.labels import CLASSES, IGNORE
from m33.data.dataset import open_image, read_mask
from m33.models.loader import image_to_tensor

try:
    import cv2
except ImportError:
    cv2 = None

COPY_PASTE_POOLS = (
    ("rider+bicycle", (12, 18), 40),
    ("rider+motorcycle", (12, 17), 40),
    ("person", (11,), 80),
    ("bus", (15,), 250),
    ("truck", (14,), 250),
    ("train", (16,), 500),
    ("traffic_light", (6,), 45),
    ("traffic_sign", (7,), 60),
    ("fence", (4,), 250),
    ("wall", (3,), 250),
)


def build_train_class_index(train_rows):
    """Scan training masks ONLY (zero leakage) to index per-class pixels & rare-class donors."""
    num_cls = len(CLASSES)
    total_px = np.zeros(num_cls, dtype=np.int64)
    per_image_px = []
    for row in train_rows:
        arr = read_mask(resolve_path(row["mask"]))
        cnt = np.bincount(arr.ravel(), minlength=256)[:num_cls]
        total_px += cnt
        per_image_px.append(cnt)
    return {"total_pixels": total_px, "per_image_pixels": per_image_px}


def compute_class_weights(class_index, power=0.0, bounds=(0.65, 2.20)):
    """Soft inverse-frequency class weights normalized around 1.0."""
    if power <= 0.0 or class_index is None:
        return None
    totals = class_index["total_pixels"].astype(np.float64)
    present = totals > 0
    if not present.any():
        return None
    freqs = totals / max(1.0, totals.sum())
    med = float(np.median(freqs[present]))
    weights = np.ones(len(CLASSES), dtype=np.float32)
    lo, hi = float(bounds[0]), float(bounds[1])
    for i in range(len(CLASSES)):
        if present[i]:
            w = (med / max(freqs[i], 1e-9)) ** float(power)
            weights[i] = float(np.clip(w, lo, hi))
    weights[present] /= float(weights[present].mean())
    return torch.from_numpy(weights)


def compute_rfs_weights(class_index, threshold=0.0, max_repeat=2.0):
    """Repeat-Factor Sampling weights over training images to boost rare classes safely."""
    if threshold <= 0.0 or class_index is None:
        return None, None
    per_img = class_index["per_image_pixels"]
    n_imgs = max(1, len(per_img))
    num_cls = len(CLASSES)
    img_presence = np.zeros(num_cls, dtype=np.int64)
    for cnt in per_img:
        img_presence += (cnt >= 40).astype(np.int64)

    cat_factor = np.ones(num_cls, dtype=np.float64)
    for i in range(num_cls):
        if img_presence[i] > 0:
            frac = img_presence[i] / n_imgs
            if frac < threshold:
                cat_factor[i] = min(float(max_repeat), math.sqrt(threshold / frac))

    sample_w = []
    for cnt in per_img:
        present = np.where(cnt >= 40)[0]
        r = float(cat_factor[present].max()) if present.size > 0 else 1.0
        sample_w.append(r)
    return torch.tensor(sample_w, dtype=torch.double), cat_factor


def _pick_connected_component(mask_bool, min_px=24):
    """Select one random connected instance from a binary mask instead of merging distant objects."""
    if cv2 is None or not mask_bool.any():
        return mask_bool
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_bool.astype(np.uint8), connectivity=8)
    valid = [lbl for lbl in range(1, num_labels) if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_px]
    if not valid:
        return mask_bool
    chosen = random.choice(valid)
    return labels == chosen


class SegmentationTrainDataset(Dataset):
    """BDD100K training dataset with multi-scale crop, optional feathered Copy-Paste, and weather/night jitter."""

    def __init__(self, rows, input_size, aug_cfg=None, class_index=None):
        self.rows = list(rows)
        self.size = (int(input_size[0]), int(input_size[1]))
        aug = aug_cfg or {}
        self.hflip = bool(aug.get("horizontal_flip", True))
        self.scale_range = tuple(aug.get("scale_range", (0.75, 1.30)))
        self.color_jitter = float(aug.get("color_jitter", 0.20))
        self.night_prob = float(aug.get("night_darken_prob", 0.14))
        self.rain_prob = float(aug.get("rain_glare_prob", 0.12))
        self.snow_prob = float(aug.get("snow_haze_prob", 0.08))
        self.iso_noise_prob = float(aug.get("iso_noise_prob", 0.08))
        self.copy_paste_prob = float(aug.get("copy_paste_prob", 0.0))
        self.copy_paste_blend = bool(aug.get("copy_paste_blend", True))

        self.cp_pools = []
        if self.copy_paste_prob > 0.0 and class_index is not None:
            per_img = class_index["per_image_pixels"]
            for name, cids, min_px in COPY_PASTE_POOLS:
                donors = [idx for idx, cnt in enumerate(per_img) if sum(int(cnt[c]) for c in cids) >= min_px]
                if len(donors) >= 3:
                    self.cp_pools.append((name, cids, donors))

    def __len__(self):
        return len(self.rows)

    def _apply_copy_paste(self, img, mask):
        if not self.cp_pools or random.random() >= self.copy_paste_prob:
            return img, mask
        _name, cids, donors = random.choice(self.cp_pools)
        donor_row = self.rows[random.choice(donors)]
        d_img = open_image(resolve_path(donor_row["image"]))
        d_msk = read_mask(resolve_path(donor_row["mask"]), d_img.size)
        if self.hflip and random.random() < 0.5:
            d_img = d_img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            d_msk = np.ascontiguousarray(np.fliplr(d_msk))

        th, tw = self.size
        scale = random.uniform(0.85, 1.15)
        sw = max(32, int(round(tw * scale)))
        sh = max(32, int(round(th * scale)))
        d_img_r = d_img.resize((sw, sh), Image.Resampling.BILINEAR)
        d_msk_r = np.asarray(Image.fromarray(d_msk).resize((sw, sh), Image.Resampling.NEAREST), dtype=np.uint8)

        sel_all = _pick_connected_component(np.isin(d_msk_r, cids), min_px=24)
        if int(sel_all.sum()) < 24:
            return img, mask
        ys, xs = np.nonzero(sel_all)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        oh, ow = y1 - y0, x1 - x0
        if oh > th or ow > tw:
            return img, mask

        rel_y = y0 / max(1, d_msk_r.shape[0] - oh) if d_msk_r.shape[0] > oh else 0.5
        rel_x = x0 / max(1, d_msk_r.shape[1] - ow) if d_msk_r.shape[1] > ow else 0.5
        dy = max(0, min(th - oh, int(round((rel_y + random.uniform(-0.06, 0.06)) * max(0, th - oh)))))
        dx = max(0, min(tw - ow, int(round((rel_x + random.uniform(-0.18, 0.18)) * max(0, tw - ow)))))

        src_rgb = np.asarray(d_img_r, dtype=np.float32)[y0:y1, x0:x1]
        src_msk = d_msk_r[y0:y1, x0:x1]
        sel = sel_all[y0:y1, x0:x1]

        out_rgb = np.asarray(img, dtype=np.float32).copy()
        out_msk = mask.copy()
        dst_patch = out_rgb[dy : dy + oh, dx : dx + ow]
        if self.copy_paste_blend:
            src_l = float(src_rgb[sel].mean()) + 1e-3
            dst_l = float(dst_patch.mean()) + 1e-3
            gain = 0.4 + 0.6 * max(0.5, min(1.5, dst_l / src_l))
            src_rgb = np.clip(src_rgb * gain, 0.0, 255.0)
            if cv2 is not None:
                alpha = cv2.GaussianBlur(sel.astype(np.float32), (5, 5), 1.0)[:, :, None]
                dst_patch[:] = alpha * src_rgb + (1.0 - alpha) * dst_patch
            else:
                dst_patch[sel] = src_rgb[sel]
        else:
            dst_patch[sel] = src_rgb[sel]
        out_msk[dy : dy + oh, dx : dx + ow][sel] = src_msk[sel]
        return Image.fromarray(np.clip(out_rgb, 0.0, 255.0).astype(np.uint8)), out_msk

    def _random_scale_crop(self, img, mask):
        th, tw = self.size
        s0, s1 = self.scale_range
        if s0 >= 0.999 and s1 <= 1.001:
            img_r = img.resize((tw, th), Image.Resampling.BILINEAR)
            msk_r = np.asarray(Image.fromarray(mask).resize((tw, th), Image.Resampling.NEAREST), dtype=np.uint8)
            return img_r, msk_r

        scale = random.uniform(s0, s1)
        sw = max(32, int(round(tw * scale)))
        sh = max(32, int(round(th * scale)))
        img_r = img.resize((sw, sh), Image.Resampling.BILINEAR)
        msk_r = np.asarray(Image.fromarray(mask).resize((sw, sh), Image.Resampling.NEAREST), dtype=np.uint8)

        if sh < th or sw < tw:
            pad_h, pad_w = max(sh, th), max(sw, tw)
            py = random.randint(0, pad_h - sh)
            px = random.randint(0, pad_w - sw)
            img_pad = Image.new("RGB", (pad_w, pad_h), (0, 0, 0))
            img_pad.paste(img_r, (px, py))
            msk_pad = np.full((pad_h, pad_w), IGNORE, dtype=np.uint8)
            msk_pad[py : py + sh, px : px + sw] = msk_r
            img_r, msk_r, sh, sw = img_pad, msk_pad, pad_h, pad_w

        cy = random.randint(0, sh - th)
        cx = random.randint(0, sw - tw)
        img_c = img_r.crop((cx, cy, cx + tw, cy + th))
        msk_c = msk_r[cy : cy + th, cx : cx + tw].copy()
        return img_c, msk_c

    def _photometric(self, img):
        if self.color_jitter > 0:
            cj = self.color_jitter
            img = ImageEnhance.Brightness(img).enhance(random.uniform(1.0 - cj, 1.0 + cj))
            img = ImageEnhance.Contrast(img).enhance(random.uniform(1.0 - cj, 1.0 + cj))
            img = ImageEnhance.Color(img).enhance(random.uniform(1.0 - cj, 1.0 + cj))

        roll = random.random()
        if roll < self.night_prob:
            arr = np.asarray(img, dtype=np.float32) / 255.0
            arr = (arr ** random.uniform(1.45, 2.25)) * random.uniform(0.42, 0.72)
            tint = np.array([1.07, 0.98, 0.87], dtype=np.float32) if random.random() < 0.5 else np.array([0.89, 0.96, 1.11], dtype=np.float32)
            img = Image.fromarray((np.clip(arr * tint, 0.0, 1.0) * 255.0).astype(np.uint8))
        elif roll < self.night_prob + self.rain_prob:
            arr = np.asarray(img, dtype=np.float32)
            alpha = random.uniform(0.08, 0.22)
            arr = (1.0 - alpha) * arr + alpha * np.array([175.0, 185.0, 200.0], dtype=np.float32)
            h2 = arr.shape[0] // 2
            arr[h2:] = (arr[h2:] - 115.0) * random.uniform(1.06, 1.18) + 108.0
            img = Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8))
        elif roll < self.night_prob + self.rain_prob + self.snow_prob:
            img = ImageEnhance.Color(img).enhance(random.uniform(0.40, 0.70))
            arr = np.asarray(img, dtype=np.float32)
            alpha = random.uniform(0.10, 0.22)
            arr = np.clip((1.0 - alpha) * arr + alpha * np.array([220.0, 228.0, 238.0], dtype=np.float32), 0.0, 255.0)
            img = Image.fromarray(arr.astype(np.uint8))

        if self.iso_noise_prob > 0 and random.random() < self.iso_noise_prob:
            arr = np.asarray(img, dtype=np.float32)
            noise = np.random.normal(0.0, random.uniform(3.0, 9.0), size=arr.shape).astype(np.float32)
            img = Image.fromarray(np.clip(arr + noise, 0.0, 255.0).astype(np.uint8))
        return img

    def __getitem__(self, idx):
        row = self.rows[idx]
        img = open_image(resolve_path(row["image"]))
        msk = read_mask(resolve_path(row["mask"]), img.size)

        if self.hflip and random.random() < 0.5:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            msk = np.ascontiguousarray(np.fliplr(msk))

        img, msk = self._random_scale_crop(img, msk)
        img, msk = self._apply_copy_paste(img, msk)
        img = self._photometric(img)
        return image_to_tensor(img, self.size), torch.from_numpy(msk.astype(np.int64))
