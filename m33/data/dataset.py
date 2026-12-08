"""BDD100K 10K dataset indexing, ID normalization, clip extraction, and validated image/mask readers."""

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from m33.core.config import PROJECT_ROOT, resolve_path
from m33.core.labels import CLASSES, IGNORE

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MASK_SUFFIXES = ("_train_id", "_labeltrainids", "_color", "_mask")


def normalize_image_id(name):
    """Strip common BDD100K / Cityscapes / CVAT mask suffixes to canonical lowercase image ID."""
    s = Path(name).stem.lower()
    for suffix in MASK_SUFFIXES:
        if s.endswith(suffix):
            s = s[: -len(suffix)]
            break
    return s


def extract_clip_id(image_id):
    """Extract BDD100K video clip prefix (part before '-') for clip-level leakage checking."""
    norm = normalize_image_id(image_id)
    return norm.split("-", 1)[0] if "-" in norm else norm


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_fingerprint(rows):
    digest = hashlib.sha256()
    for row in sorted(rows, key=lambda r: r["id"]):
        line = f"{row['id']}|{row['image_sha256']}|{row['mask_sha256']}\n"
        digest.update(line.encode("utf-8"))
    return digest.hexdigest()


def rel_posix(path):
    p = Path(path).resolve()
    try:
        return p.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def open_image(path):
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def read_mask(path, expected_size=None):
    with Image.open(path) as img:
        if img.mode not in ("L", "P"):
            raise ValueError(f"Mask {Path(path).name} phải ở chế độ 1 kênh (L/P), nhận được {img.mode}.")
        if expected_size is not None and img.size != expected_size:
            raise ValueError(f"Kích thước mask {Path(path).name} ({img.size}) khác ảnh gốc ({expected_size}).")
        arr = np.asarray(img, dtype=np.uint8)
    invalid = (arr >= len(CLASSES)) & (arr != IGNORE)
    if invalid.any():
        bad = sorted(int(x) for x in np.unique(arr[invalid])[:8])
        raise ValueError(f"Mask {Path(path).name} chứa ID lớp ngoài 0..18 và 255: {bad}")
    return arr


def index_10k_images(bdd_root="data/bdd100k", splits=("train", "val", "test"), extra_dirs=None):
    """Map lowercase image_id -> Path across requested 10k splits and any extra directories."""
    root = resolve_path(bdd_root)
    search_dirs = [root / "images" / "10k" / s for s in splits]
    if extra_dirs:
        for d in extra_dirs:
            if d is not None:
                search_dirs.append(resolve_path(d))
    lookup = {}
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for p in sorted(directory.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                lookup.setdefault(p.stem.lower(), p)
    return lookup


def index_10k_official_masks(bdd_root="data/bdd100k", splits=("train", "val")):
    """Map lowercase image_id -> (Path, split_name) across official BDD100K 10K sem_seg masks."""
    root = resolve_path(bdd_root)
    lookup = {}
    for split_name in splits:
        mdir = root / "labels" / "sem_seg" / "masks" / split_name
        if not mdir.is_dir():
            continue
        for p in sorted(mdir.glob("*.png")):
            lookup[normalize_image_id(p.name)] = (p, split_name)
    return lookup
