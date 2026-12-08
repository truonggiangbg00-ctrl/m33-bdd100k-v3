"""Multi-architecture Semantic Segmentation loader (SegFormer, DINOv2-UPerNet, ConvNeXt-UPerNet, Ensemble).

Strictly safetensors-safe on PyTorch 2.5+ (CVE-2025-32434 compliant) with local offline bundle caching
and universal activation checkpointing across MiT, DINOv2, and ConvNeXt backbones.
"""

import json
import logging
from pathlib import Path
from types import SimpleNamespace

logging.getLogger("kernels").setLevel(logging.ERROR)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import (
    AutoConfig,
    AutoModelForSemanticSegmentation,
    Dinov2Backbone,
    Dinov2Config,
    UperNetConfig,
    UperNetForSemanticSegmentation,
)

from m33.core.config import CACHE_DIR, resolve_path
from m33.core.labels import CLASSES

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
ID2LABEL = {idx: name for idx, name in enumerate(CLASSES)}
LABEL2ID = {name: idx for idx, name in enumerate(CLASSES)}


def select_device(requested="auto"):
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Đã chọn CUDA nhưng không tìm thấy GPU khả dụng.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_amp_dtype(requested="bfloat16", device=None):
    """Select bfloat16 on Ampere+ GPUs (e.g. RTX 3060) when requested, otherwise float16."""
    if device is not None and device.type != "cuda":
        return None
    req = (requested or "bfloat16").lower()
    if req in ("bf16", "bfloat16"):
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    if req in ("fp16", "float16"):
        return torch.float16
    return None


def image_to_tensor(image, input_size):
    height, width = int(input_size[0]), int(input_size[1])
    resized = image.resize((width, height), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) * (1.0 / 255.0)
    arr = (arr - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


def _slug(source):
    return str(source).strip().replace("/", "__").replace("\\", "__")


def model_stride_divisor(model) -> int:
    """Return required spatial divisor (14 for DINOv2 ViT-14 backbones, 32 otherwise)."""
    cfg = getattr(model, "config", None)
    if cfg is None:
        return 32
    bb = getattr(cfg, "backbone_config", None)
    mtype = str(getattr(bb, "model_type", "") or getattr(cfg, "model_type", "")).lower()
    if "dinov2" in mtype:
        return int(getattr(bb, "patch_size", 14) or 14)
    return 32


def align_pixel_values(model, pixel_values: torch.Tensor) -> torch.Tensor:
    """Ensure spatial (H, W) match backbone patch/stage divisor (14 for DINOv2, 32 for SegFormer/ConvNeXt)."""
    if isinstance(model, EnsembleSegmenter):
        return pixel_values
    div = model_stride_divisor(model)
    h, w = pixel_values.shape[-2:]
    nh = max(div * 4, int(round(h / div)) * div)
    nw = max(div * 4, int(round(w / div)) * div)
    if nh == h and nw == w:
        return pixel_values
    return F.interpolate(pixel_values, size=(nh, nw), mode="bilinear", align_corners=False)


class EnsembleSegmenter(nn.Module):
    """Memory-efficient bfloat16/fp16 Multi-Architecture Probability Ensemble compatible with all M33 pipelines."""

    def __init__(self, members_spec: list[dict], device: torch.device, base_input_size=(704, 1280)):
        super().__init__()
        self.models = nn.ModuleList()
        self.weights: list[float] = []
        self.member_names: list[str] = []
        self.member_input_sizes: list[tuple[int, int] | None] = []
        self.base_input_size = (int(base_input_size[0]), int(base_input_size[1]))

        weight_dtype = None
        if device.type == "cuda":
            weight_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.weight_dtype = weight_dtype

        w_raw = [float(m.get("weight", 1.0)) for m in members_spec]
        w_sum = max(1e-8, sum(w_raw))
        for m, wr in zip(members_spec, w_raw):
            m_path = resolve_path(m["path"])
            sub = load_model(str(m_path), device).eval()
            for p in sub.parameters():
                p.requires_grad_(False)
            if weight_dtype is not None:
                sub = sub.to(dtype=weight_dtype)
            self.models.append(sub)
            self.weights.append(wr / w_sum)
            self.member_names.append(m.get("arch", m_path.parent.parent.name))
            msz = m.get("input_size")
            self.member_input_sizes.append((int(msz[0]), int(msz[1])) if msz else None)

        self.config = SimpleNamespace(
            model_type="ensemble_segmenter",
            id2label=dict(ID2LABEL),
            label2id=dict(LABEL2ID),
            num_labels=len(CLASSES),
            members=self.member_names,
        )

    def forward(self, pixel_values: torch.Tensor):
        h, w = pixel_values.shape[-2:]
        scale_h = float(h) / float(max(1, self.base_input_size[0]))
        scale_w = float(w) / float(max(1, self.base_input_size[1]))
        grid_hw = (max(32, h // 4), max(32, w // 4))
        prob_acc = None

        for sub, weight, msz in zip(self.models, self.weights, self.member_input_sizes):
            pv = pixel_values
            if msz is not None:
                div = model_stride_divisor(sub)
                th = max(div * 4, int(round((msz[0] * scale_h) / div)) * div)
                tw = max(div * 4, int(round((msz[1] * scale_w) / div)) * div)
                if pv.shape[-2:] != (th, tw):
                    pv = F.interpolate(pv, size=(th, tw), mode="bilinear", align_corners=False)
            else:
                pv = align_pixel_values(sub, pv)

            sub_dtype = next(sub.parameters()).dtype
            if pv.dtype != sub_dtype:
                pv = pv.to(dtype=sub_dtype)
            logits = sub(pixel_values=pv).logits.float()
            if logits.shape[-2:] != grid_hw:
                logits = F.interpolate(logits, size=grid_hw, mode="bilinear", align_corners=False)
            probs = F.softmax(logits, dim=1)
            prob_acc = (weight * probs) if prob_acc is None else (prob_acc + weight * probs)

        fused_logits = torch.log(prob_acc.clamp(min=1e-7))
        return SimpleNamespace(logits=fused_logits)


def _find_cached_hf_files(source, revision=None):
    """Locate cached config.json and model.safetensors (including refs/pr/*) inside CACHE_DIR."""
    repo_dir = CACHE_DIR / ("models--" + str(source).replace("/", "--"))
    snapshots_dir = repo_dir / "snapshots"
    if not snapshots_dir.is_dir():
        return None, None

    cfg_candidates = []
    if revision:
        cfg_candidates.append(snapshots_dir / revision / "config.json")
    cfg_candidates.extend(sorted(snapshots_dir.glob("*/config.json")))
    cfg_path = next((p for p in cfg_candidates if p.is_file()), None)

    st_candidates = []
    if revision:
        st_candidates.append(snapshots_dir / revision / "model.safetensors")
    pr_refs = repo_dir / "refs" / "refs" / "pr"
    if pr_refs.is_dir():
        for ref_file in sorted(pr_refs.iterdir()):
            if ref_file.is_file():
                sha = ref_file.read_text(encoding="utf-8").strip()
                if sha:
                    st_candidates.append(snapshots_dir / sha / "model.safetensors")
    st_candidates.extend(sorted(snapshots_dir.glob("*/model.safetensors")))
    st_path = next((p for p in st_candidates if p.is_file()), None)
    return cfg_path, st_path


def _download_safetensors_files(source, revision=None):
    """Download config.json and model.safetensors cleanly (falling back to open HF auto-conversion PRs)."""
    from huggingface_hub import HfApi, hf_hub_download

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cfg_file = Path(
        hf_hub_download(repo_id=source, filename="config.json", revision=revision, cache_dir=str(CACHE_DIR))
    )

    st_file = None
    try:
        st_file = Path(
            hf_hub_download(repo_id=source, filename="model.safetensors", revision=revision, cache_dir=str(CACHE_DIR))
        )
    except Exception:
        api = HfApi()
        for disc in api.get_repo_discussions(repo_id=source, discussion_type="pull_request"):
            pr_ref = f"refs/pr/{disc.num}"
            try:
                st_file = Path(
                    hf_hub_download(repo_id=source, filename="model.safetensors", revision=pr_ref, cache_dir=str(CACHE_DIR))
                )
                break
            except Exception:
                continue

    return cfg_file, st_file


def _load_state_dict_flexible(model, state_dict):
    """Load safetensors weights cleanly, skipping classifier heads whose num_labels differ (e.g., ADE20K 150 -> 19)."""
    cur = model.state_dict()
    filtered = {}
    for k, v in state_dict.items():
        if k in cur and cur[k].shape == v.shape:
            filtered[k] = v
    model.load_state_dict(filtered, strict=False)
    return model


def _load_auto_seg_safetensors(source, revision=None):
    """Load any HF semantic segmentation model strictly via safetensors with local bundle materialization."""
    from safetensors.torch import load_file

    local_bundle = CACHE_DIR / "pretrained" / _slug(source)
    if (local_bundle / "config.json").is_file() and (local_bundle / "model.safetensors").is_file():
        return AutoModelForSemanticSegmentation.from_pretrained(str(local_bundle), local_files_only=True)

    cfg_path, st_path = _find_cached_hf_files(source, revision=revision)
    if cfg_path is None or st_path is None:
        cfg_path, st_path = _download_safetensors_files(source, revision=revision)
    if cfg_path is None or st_path is None:
        return None

    hf_cfg = AutoConfig.from_pretrained(str(cfg_path.parent), local_files_only=True)
    num_lbl = getattr(hf_cfg, "num_labels", len(CLASSES))
    if num_lbl != len(CLASSES):
        hf_cfg.num_labels = len(CLASSES)
        hf_cfg.id2label = dict(ID2LABEL)
        hf_cfg.label2id = dict(LABEL2ID)
        model = AutoModelForSemanticSegmentation.from_config(hf_cfg)
        state = load_file(str(st_path), device="cpu")
        _load_state_dict_flexible(model, state)
    else:
        model = AutoModelForSemanticSegmentation.from_config(hf_cfg)
        state = load_file(str(st_path), device="cpu")
        model.load_state_dict(state, strict=True)

    # Materialize fast offline safetensors bundle for instant future reloads
    save_model(model, local_bundle)
    return model


def _build_dinov2_upernet(backbone_id: str = "facebook/dinov2-large"):
    """Construct UPerNet + pretrained Meta DINOv2-Large backbone (strictly safetensors-safe)."""
    from safetensors.torch import load_file

    local_bb = CACHE_DIR / "pretrained" / _slug(backbone_id)
    if (local_bb / "config.json").is_file() and (local_bb / "model.safetensors").is_file():
        bb_cfg = Dinov2Config.from_pretrained(
            str(local_bb), out_indices=[6, 12, 18, 24], reshape_hidden_states=True, local_files_only=True
        )
        pretrained_bb = Dinov2Backbone.from_pretrained(str(local_bb), config=bb_cfg, local_files_only=True)
    else:
        cfg_path, st_path = _find_cached_hf_files(backbone_id)
        if cfg_path is None or st_path is None:
            cfg_path, st_path = _download_safetensors_files(backbone_id)
        if cfg_path is None or st_path is None:
            raise RuntimeError(f"Không thể tải safetensors cho backbone '{backbone_id}'.")

        bb_cfg = Dinov2Config.from_pretrained(
            str(cfg_path.parent), out_indices=[6, 12, 18, 24], reshape_hidden_states=True, local_files_only=True
        )
        pretrained_bb = Dinov2Backbone(bb_cfg)
        state = load_file(str(st_path), device="cpu")
        # Map Dinov2Model keys (embeddings.*, encoder.*, layernorm.*) directly into Dinov2Backbone
        bb_keys = set(pretrained_bb.state_dict().keys())
        mapped = {k: v for k, v in state.items() if k in bb_keys and pretrained_bb.state_dict()[k].shape == v.shape}
        if len(mapped) < 100:
            raise RuntimeError(f"Nạp trọng số DINOv2 khớp quá ít tensor ({len(mapped)}).")
        pretrained_bb.load_state_dict(mapped, strict=False)
        local_bb.mkdir(parents=True, exist_ok=True)
        pretrained_bb.save_pretrained(str(local_bb), safe_serialization=True)

    up_cfg = UperNetConfig(
        backbone_config=bb_cfg,
        num_labels=len(CLASSES),
        hidden_size=512,
        use_auxiliary_head=False,
        id2label=dict(ID2LABEL),
        label2id=dict(LABEL2ID),
    )
    model = UperNetForSemanticSegmentation(up_cfg)
    model.backbone.load_state_dict(pretrained_bb.state_dict(), strict=True)
    return model


def load_model(source, device, revision=None):
    """Load SegFormer, UPerNet (DINOv2 / ConvNeXt), or Multi-Arch Ensemble (strictly safetensors-safe)."""
    src_str = str(source)
    src_path = Path(src_str)
    if not src_path.is_dir():
        alt = resolve_path(src_str)
        if alt.is_dir():
            src_path = alt

    if src_path.is_dir():
        ens_file = src_path / "ensemble.json"
        if ens_file.is_file():
            spec = json.loads(ens_file.read_text(encoding="utf-8"))
            base_sz = tuple(spec.get("base_input_size", (704, 1280)))
            return EnsembleSegmenter(spec["members"], device, base_input_size=base_sz).eval()
        model = AutoModelForSemanticSegmentation.from_pretrained(str(src_path), local_files_only=True)
        model.config.id2label = dict(ID2LABEL)
        model.config.label2id = dict(LABEL2ID)
        return model.to(device)

    if src_str in ("dinov2-upernet-large", "facebook/dinov2-large"):
        model = _build_dinov2_upernet("facebook/dinov2-large")
        return model.to(device)

    model = _load_auto_seg_safetensors(src_str, revision=revision)
    if model is None:
        raise RuntimeError(
            f"Không thể nạp trọng số safetensors cho '{src_str}'. Kiểm tra kết nối mạng hoặc cache tại {CACHE_DIR}."
        )

    model.config.id2label = dict(ID2LABEL)
    model.config.label2id = dict(LABEL2ID)
    return model.to(device)


def set_model_grad_checkpointing(model, enabled=True):
    """Universal PyTorch activation checkpointing across SegFormer, DINOv2-UPerNet, and ConvNeXt-UPerNet."""
    from torch.utils.checkpoint import checkpoint

    # 1. SegFormer MiT encoder blocks
    sf_enc = getattr(getattr(model, "segformer", None), "encoder", None)
    if sf_enc is not None and hasattr(sf_enc, "block"):
        for stage in sf_enc.block:
            for blk in stage:
                if enabled:
                    if not hasattr(blk, "_orig_forward_no_ckpt"):
                        orig_fwd = blk.forward
                        blk._orig_forward_no_ckpt = orig_fwd

                        def _make_sf_ckpt(module, fn):
                            def _ckpt_fwd(hidden_states, height, width, output_attentions=False):
                                if module.training and torch.is_grad_enabled() and hidden_states.requires_grad:
                                    return checkpoint(
                                        fn, hidden_states, height, width, output_attentions, use_reentrant=False
                                    )
                                return fn(hidden_states, height, width, output_attentions)
                            return _ckpt_fwd

                        blk.forward = _make_sf_ckpt(blk, orig_fwd)
                elif hasattr(blk, "_orig_forward_no_ckpt"):
                    blk.forward = blk._orig_forward_no_ckpt
                    delattr(blk, "_orig_forward_no_ckpt")
        return

    # 2. UPerNet backbones: DINOv2 (encoder.layer) or ConvNeXt (encoder.stages[*].layers)
    bb_enc = getattr(getattr(model, "backbone", None), "encoder", None)
    if bb_enc is not None and hasattr(bb_enc, "layer"):
        # DINOv2 layers
        for layer in bb_enc.layer:
            if enabled:
                if not hasattr(layer, "_orig_forward_no_ckpt"):
                    orig_fwd = layer.forward
                    layer._orig_forward_no_ckpt = orig_fwd

                    def _make_dino_ckpt(module, fn):
                        def _ckpt_fwd(hidden_states, head_mask=None):
                            if module.training and torch.is_grad_enabled() and hidden_states.requires_grad:
                                return checkpoint(fn, hidden_states, head_mask, use_reentrant=False)
                            return fn(hidden_states, head_mask)
                        return _ckpt_fwd

                    layer.forward = _make_dino_ckpt(layer, orig_fwd)
            elif hasattr(layer, "_orig_forward_no_ckpt"):
                layer.forward = layer._orig_forward_no_ckpt
                delattr(layer, "_orig_forward_no_ckpt")
        return

    if bb_enc is not None and hasattr(bb_enc, "stages"):
        # ConvNeXt stages -> layers
        for stage in bb_enc.stages:
            layers_seq = getattr(stage, "layers", None)
            if layers_seq is None:
                continue
            for layer in layers_seq:
                if enabled:
                    if not hasattr(layer, "_orig_forward_no_ckpt"):
                        orig_fwd = layer.forward
                        layer._orig_forward_no_ckpt = orig_fwd

                        def _make_cn_ckpt(module, fn):
                            def _ckpt_fwd(hidden_states):
                                if module.training and torch.is_grad_enabled() and hidden_states.requires_grad:
                                    return checkpoint(fn, hidden_states, use_reentrant=False)
                                return fn(hidden_states)
                            return _ckpt_fwd

                        layer.forward = _make_cn_ckpt(layer, orig_fwd)
                elif hasattr(layer, "_orig_forward_no_ckpt"):
                    layer.forward = layer._orig_forward_no_ckpt
                    delattr(layer, "_orig_forward_no_ckpt")
        return

    # 3. Generic fallback
    if enabled and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except Exception:
            pass
    elif not enabled and hasattr(model, "gradient_checkpointing_disable"):
        try:
            model.gradient_checkpointing_disable()
        except Exception:
            pass


# Backward-compatible alias
set_segformer_grad_checkpointing = set_model_grad_checkpointing


def save_model(model, directory):
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out), safe_serialization=True)
    return out
