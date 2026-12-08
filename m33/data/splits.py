"""Locked Val split management (canonical + clip-safe) and 3-layer zero-leakage verification."""

import random
from PIL import Image

from m33.core.config import read_json, resolve_path, write_json
from m33.data.dataset import (
    IMAGE_EXTENSIONS,
    extract_clip_id,
    file_hash,
    normalize_image_id,
    read_mask,
    rel_posix,
    split_fingerprint,
)

# Canonical benchmark SHA-256 fingerprint from M33 v1/v2 (798 locked 10K Val images, seed=33)
CANONICAL_EVAL_FINGERPRINT = "b6715d8f11b9a1d80ca70a18b4f535ae9c49ef91979eebca30c30d22872ecb3a"


def _scan_valid_val_rows(cfg, tags_map=None):
    bdd_root = resolve_path(cfg["data"]["bdd10k_root"])
    excluded = {x.lower() for x in cfg["data"].get("excluded_val_ids", [])}

    img_dir = bdd_root / "images" / "10k" / "val"
    msk_dir = bdd_root / "labels" / "sem_seg" / "masks" / "val"
    if not img_dir.is_dir() or not msk_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy bộ BDD100K 10K Val tại {img_dir} và {msk_dir}.")

    imgs = {
        p.stem.lower(): p
        for p in sorted(img_dir.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    }
    msks = {normalize_image_id(p.name): p for p in sorted(msk_dir.glob("*.png"))}
    common = sorted((set(imgs) & set(msks)) - excluded)

    all_rows = []
    skipped_size = []
    for img_id in common:
        ip, mp = imgs[img_id], msks[img_id]
        with Image.open(ip) as im, Image.open(mp) as mk:
            if im.size != mk.size:
                skipped_size.append(img_id)
                continue
        tag = (tags_map or {}).get(img_id, {})
        all_rows.append({
            "id": img_id,
            "clip_id": extract_clip_id(img_id),
            "image": rel_posix(ip),
            "mask": rel_posix(mp),
            "image_sha256": file_hash(ip),
            "mask_sha256": file_hash(mp),
            "timeofday": tag.get("timeofday", "unknown"),
            "weather": tag.get("weather", "unknown"),
            "surface": tag.get("surface", "unknown"),
        })
    return all_rows, sorted(excluded), skipped_size


def _attach_latest_tags(payload, tags_map):
    if not tags_map:
        return payload
    for bucket in ("all_rows", "dev_rows", "eval_rows"):
        for row in payload.get(bucket, []):
            row.setdefault("clip_id", extract_clip_id(row["id"]))
            t = tags_map.get(row["id"], {})
            row["timeofday"] = t.get("timeofday", row.get("timeofday", "unknown"))
            row["weather"] = t.get("weather", row.get("weather", "unknown"))
            row["surface"] = t.get("surface", row.get("surface", "unknown"))
    return payload


def _clip_overlap_stats(dev_rows, eval_rows):
    dev_clips = {extract_clip_id(r["id"]) for r in dev_rows}
    eval_clips = {extract_clip_id(r["id"]) for r in eval_rows}
    shared = sorted(dev_clips & eval_clips)
    return {
        "dev_unique_clips": len(dev_clips),
        "eval_unique_clips": len(eval_clips),
        "shared_clips_dev_eval": len(shared),
        "shared_clip_samples": shared[:10],
    }


def build_or_load_locked_val_split(cfg, tags_map=None, force_rebuild=False):
    """Build or load the canonical locked BDD100K 10K Val split (998 valid -> 200 dev + 798 eval, seed=33)."""
    split_path = resolve_path(cfg["data"]["locked_val_split"])
    excluded = {x.lower() for x in cfg["data"].get("excluded_val_ids", [])}
    dev_fraction = float(cfg["data"].get("dev_fraction", 0.2))
    seed = int(cfg["data"].get("seed", 33))

    if split_path.is_file() and not force_rebuild:
        cached = read_json(split_path)
        if (
            cached.get("seed") == seed
            and abs(float(cached.get("dev_fraction", -1)) - dev_fraction) < 1e-9
            and set(cached.get("excluded_val_ids", [])) == excluded
            and cached.get("all_rows")
        ):
            return _attach_latest_tags(cached, tags_map)

    all_rows, excluded_sorted, skipped_size = _scan_valid_val_rows(cfg, tags_map=tags_map)

    # Canonical stratified split by timeofday (exact match with M33 v1/v2 benchmark)
    by_group = {}
    for row in all_rows:
        by_group.setdefault(row["timeofday"], []).append(row)
    rng = random.Random(seed)
    dev_rows, eval_rows = [], []
    for grp in sorted(by_group):
        bucket = list(by_group[grp])
        rng.shuffle(bucket)
        n_dev = max(1, round(len(bucket) * dev_fraction)) if len(bucket) > 1 else 0
        dev_rows.extend(bucket[:n_dev])
        eval_rows.extend(bucket[n_dev:])

    dev_rows.sort(key=lambda r: r["id"])
    eval_rows.sort(key=lambda r: r["id"])

    eval_fp = split_fingerprint(eval_rows)
    payload = {
        "dataset": "BDD100K 10K Val (sem_seg)",
        "split_mode": "canonical_timeofday_stratified",
        "seed": seed,
        "dev_fraction": dev_fraction,
        "excluded_val_ids": excluded_sorted,
        "skipped_size_mismatch_ids": skipped_size,
        "total_valid": len(all_rows),
        "dev_count": len(dev_rows),
        "eval_count": len(eval_rows),
        "all_fingerprint": split_fingerprint(all_rows),
        "dev_fingerprint": split_fingerprint(dev_rows),
        "eval_fingerprint": eval_fp,
        "matches_canonical_v1_v2_eval": eval_fp == CANONICAL_EVAL_FINGERPRINT,
        "clip_stats": _clip_overlap_stats(dev_rows, eval_rows),
        "all_rows": all_rows,
        "dev_rows": dev_rows,
        "eval_rows": eval_rows,
    }
    write_json(split_path, payload)
    return payload


def build_or_load_clip_safe_val_split(cfg, tags_map=None, force_rebuild=False):
    """Build a clip-grouped stratified dev/eval split guaranteeing 0 shared video clips between dev and eval."""
    split_path = resolve_path(cfg["data"].get("clip_safe_val_split", "data/splits/bdd10k_val_clip_safe.json"))
    excluded = {x.lower() for x in cfg["data"].get("excluded_val_ids", [])}
    dev_fraction = float(cfg["data"].get("dev_fraction", 0.2))
    seed = int(cfg["data"].get("seed", 33))

    if split_path.is_file() and not force_rebuild:
        cached = read_json(split_path)
        if (
            cached.get("seed") == seed
            and abs(float(cached.get("dev_fraction", -1)) - dev_fraction) < 1e-9
            and set(cached.get("excluded_val_ids", [])) == excluded
            and cached.get("all_rows")
        ):
            return _attach_latest_tags(cached, tags_map)

    all_rows, excluded_sorted, skipped_size = _scan_valid_val_rows(cfg, tags_map=tags_map)

    # Group frames by clip_id; assign each clip to its primary (rarest) timeofday for balanced stratification
    clip_to_rows = {}
    for row in all_rows:
        clip_to_rows.setdefault(row["clip_id"], []).append(row)

    priority = {"night": 0, "other": 1, "day": 2, "unknown": 3}
    by_group = {}
    for cid in sorted(clip_to_rows):
        rows = sorted(clip_to_rows[cid], key=lambda r: r["id"])
        grp = min((r["timeofday"] for r in rows), key=lambda g: priority.get(g, 9))
        by_group.setdefault(grp, []).append((cid, rows))

    rng = random.Random(seed)
    dev_rows, eval_rows = [], []
    for grp in sorted(by_group):
        clips = list(by_group[grp])
        rng.shuffle(clips)
        target_dev_imgs = round(sum(len(r) for _, r in clips) * dev_fraction)
        cur_dev = 0
        for _cid, rows in clips:
            if cur_dev < target_dev_imgs and (cur_dev + len(rows) <= target_dev_imgs + 2 or cur_dev == 0):
                dev_rows.extend(rows)
                cur_dev += len(rows)
            else:
                eval_rows.extend(rows)

    dev_rows.sort(key=lambda r: r["id"])
    eval_rows.sort(key=lambda r: r["id"])
    verify_zero_leakage([], dev_rows, eval_rows, check_clips=True)

    payload = {
        "dataset": "BDD100K 10K Val (sem_seg)",
        "split_mode": "clip_grouped_zero_clip_overlap",
        "seed": seed,
        "dev_fraction": dev_fraction,
        "excluded_val_ids": excluded_sorted,
        "skipped_size_mismatch_ids": skipped_size,
        "total_valid": len(all_rows),
        "dev_count": len(dev_rows),
        "eval_count": len(eval_rows),
        "all_fingerprint": split_fingerprint(all_rows),
        "dev_fingerprint": split_fingerprint(dev_rows),
        "eval_fingerprint": split_fingerprint(eval_rows),
        "clip_stats": _clip_overlap_stats(dev_rows, eval_rows),
        "all_rows": all_rows,
        "dev_rows": dev_rows,
        "eval_rows": eval_rows,
    }
    write_json(split_path, payload)
    return payload


def verify_zero_leakage(train_rows, dev_rows, eval_rows, *, check_clips=True, check_dev_eval_clips=False):
    """Enforce strict 3-layer disjointness across train/dev/eval:
    1. Image ID uniqueness & disjointness across all splits.
    2. Image SHA-256 content hash disjointness across all splits.
    3. Video Clip ID (id.split('-')[0]) disjointness between train and (dev/eval)
       (and optionally between dev and eval when check_dev_eval_clips=True).
    """
    named = [("train", list(train_rows)), ("dev", list(dev_rows)), ("eval", list(eval_rows))]
    for i in range(len(named)):
        n1, r1 = named[i]
        ids1 = {r["id"] for r in r1}
        sha1 = {r["image_sha256"] for r in r1}
        clips1 = {extract_clip_id(r["id"]) for r in r1}
        if len(ids1) != len(r1):
            raise ValueError(f"Phát hiện ảnh trùng lặp ngay trong tập '{n1}'.")
        for j in range(i + 1, len(named)):
            n2, r2 = named[j]
            dup_ids = ids1 & {r["id"] for r in r2}
            dup_sha = sha1 & {r["image_sha256"] for r in r2}
            if dup_ids or dup_sha:
                raise ValueError(
                    f"Phát hiện rò rỉ dữ liệu giữa '{n1}' và '{n2}': "
                    f"{len(dup_ids)} trùng ID ({sorted(dup_ids)[:3]}), {len(dup_sha)} trùng SHA-256."
                )
            should_check_clip = check_clips and (n1 == "train" or check_dev_eval_clips)
            if should_check_clip:
                dup_clips = clips1 & {extract_clip_id(r["id"]) for r in r2}
                if dup_clips:
                    raise ValueError(
                        f"Phát hiện rò rỉ theo chuỗi video (clip_id) giữa '{n1}' và '{n2}': "
                        f"{len(dup_clips)} clip trùng ({sorted(dup_clips)[:5]})."
                    )


def stratified_student_dev_split(student_rows, dev_fraction=0.10, seed=33):
    """Stratify internal dev split by rarest present class on REAL images ONLY; aug_cp_* stay strictly in train."""
    import numpy as np

    real_rows = [r for r in student_rows if not r["id"].lower().startswith("aug_")]
    aug_rows = [r for r in student_rows if r["id"].lower().startswith("aug_")]

    n_total = len(real_rows)
    target_dev = max(1, round(n_total * float(dev_fraction))) if n_total >= 5 else 1
    per_row_classes = []
    class_freq = np.zeros(19, dtype=np.int64)
    for row in real_rows:
        arr = read_mask(resolve_path(row["mask"]))
        cnt = np.bincount(arr.ravel(), minlength=256)[:19]
        present = [i for i in range(19) if cnt[i] >= 40]
        per_row_classes.append(present)
        for c in present:
            class_freq[c] += 1

    buckets = {}
    for row, present in zip(real_rows, per_row_classes):
        rarest = min(present, key=lambda c: (int(class_freq[c]), c)) if present else -1
        buckets.setdefault(rarest, []).append(row)

    rng = random.Random(int(seed))
    dev_rows, train_rows = [], []
    for key in sorted(buckets):
        grp = list(buckets[key])
        rng.shuffle(grp)
        n_d = int(round(len(grp) * float(dev_fraction)))
        if len(grp) >= 4 and n_d == 0:
            n_d = 1
        n_d = min(n_d, max(0, len(grp) - 1))
        dev_rows.extend(grp[:n_d])
        train_rows.extend(grp[n_d:])

    if len(dev_rows) > target_dev:
        rng.shuffle(dev_rows)
        train_rows.extend(dev_rows[target_dev:])
        dev_rows = dev_rows[:target_dev]
    elif len(dev_rows) < target_dev and len(train_rows) > 1:
        rng.shuffle(train_rows)
        need = min(target_dev - len(dev_rows), len(train_rows) - 1)
        dev_rows.extend(train_rows[:need])
        train_rows = train_rows[need:]

    train_rows.extend(aug_rows)
    return sorted(train_rows, key=lambda r: r["id"]), sorted(dev_rows, key=lambda r: r["id"])


def build_4branch_splits(cfg, locked, student_rows, official_masks_map, val_mode="full998"):
    """Build strictly leak-free splits for paired Control-869, Pilot-869, and Pilot-Full-1245 experiments."""
    seed = int(cfg["data"].get("seed", 33))
    dev_frac = float(cfg["data"].get("student_dev_fraction", 0.10))

    eval_rows = list(locked["all_rows"]) if val_mode == "full998" else list(locked["eval_rows"])
    canonical_eval_ids = {r["id"] for r in locked["eval_rows"]}

    # Full 1,245 student branch (donor-safe: aug_cp_* strictly inside train)
    if val_mode == "full998":
        p1245_train, p1245_dev = stratified_student_dev_split(student_rows, dev_fraction=dev_frac, seed=seed)
    else:
        p1245_train = sorted(student_rows, key=lambda r: r["id"])
        p1245_dev = list(locked["dev_rows"])
    verify_zero_leakage(p1245_train, p1245_dev, eval_rows, check_clips=True)

    # Paired 869 subset (exact same real 10k/train images for Pilot-869 and Control-869)
    matched_student = [r for r in student_rows if r["id"] in official_masks_map and not r["id"].startswith("aug_")]
    if val_mode == "full998":
        p869_train, p869_dev = stratified_student_dev_split(matched_student, dev_fraction=dev_frac, seed=seed)
    else:
        p869_train = sorted(matched_student, key=lambda r: r["id"])
        p869_dev = list(locked["dev_rows"])

    def _swap_to_official(rows):
        out = []
        for r in rows:
            entry = official_masks_map.get(r["id"])
            if entry is not None:
                out.append({**r, "mask": entry[0].as_posix(), "mask_sha256": file_hash(entry[0])})
            else:
                out.append(r)
        return out

    c869_train = _swap_to_official(p869_train)
    c869_dev = _swap_to_official(p869_dev) if val_mode == "full998" else list(p869_dev)

    verify_zero_leakage(p869_train, p869_dev, eval_rows, check_clips=True)
    verify_zero_leakage(c869_train, c869_dev, eval_rows, check_clips=True)

    return {
        "val_mode": val_mode,
        "eval_rows": eval_rows,
        "eval_fingerprint": split_fingerprint(eval_rows),
        "canonical_eval_ids": canonical_eval_ids,
        "control_869": {"train": c869_train, "dev": c869_dev},
        "pilot_869": {"train": p869_train, "dev": p869_dev},
        "pilot_1245": {"train": p1245_train, "dev": p1245_dev},
    }
