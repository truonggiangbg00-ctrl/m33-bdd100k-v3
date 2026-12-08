"""Project paths, JSON I/O, and configuration loading."""

import json
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "base.json"
CACHE_DIR = PROJECT_ROOT / "checkpoints" / ".cache"

_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def resolve_path(path, base_dir=None):
    p = Path(path)
    if p.is_absolute():
        return p
    root = PROJECT_ROOT if base_dir is None else Path(base_dir)
    return (root / p).resolve()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def load_config(path=DEFAULT_CONFIG_PATH):
    cfg = read_json(resolve_path(path))
    model_cfg = cfg.get("model")
    if isinstance(model_cfg, dict) and "input_size" in model_cfg:
        h, w = model_cfg["input_size"]
        src_low = str(model_cfg.get("source", "")).lower()
        div = int(model_cfg.get("stride_divisor", 14 if "dinov2" in src_low else 32))
        if int(h) < 56 or int(w) < 56 or int(h) % div != 0 or int(w) % div != 0:
            raise ValueError(f"model.input_size phải là bội số của {div} (>= 56), nhận được: {[h, w]}")
        model_cfg["input_size"] = [int(h), int(w)]
    return cfg


def safe_run_dir(root, name):
    if not name or not _SAFE_NAME.match(name):
        raise ValueError(
            f"Tên đợt thí nghiệm không hợp lệ: '{name}'. Chỉ dùng chữ cái, số, '.', '-', '_' (tối đa 64 ký tự)."
        )
    base = resolve_path(root)
    target = (base / name).resolve()
    if target.parent != base:
        raise ValueError(f"Đường dẫn không hợp lệ cho tên '{name}'.")
    return target
