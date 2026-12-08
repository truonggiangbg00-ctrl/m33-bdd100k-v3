"""Build Script for M33 v3 SegVision Studio Portable Windows .exe + Ready-to-Send ZIP."""

import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from m33.core.config import read_json, resolve_path
from m33.data.tags import load_condition_tags
from m33.ui.video_page import build_bdd100k_sample_video

STAGING_DIR = PROJECT / "build_staging" / "bundle_data"
DIST_ROOT = PROJECT / "dist"
BUILD_WORK = PROJECT / "build_pyinstaller"
RELEASE_DIR = PROJECT / "release"
APP_NAME = "M33_SegVision_v3"
ZIP_NAME = "M33_SegVision_v3_Demo_Portable.zip"


def stage_bundle_data() -> Path:
    """Collect ONNX models, 20 diverse Val samples (+GT), sample video, and Round 1/2/EDA reports."""
    if STAGING_DIR.exists():
        shutil.rmtree(STAGING_DIR)
    (STAGING_DIR / "models").mkdir(parents=True, exist_ok=True)
    (STAGING_DIR / "val_samples").mkdir(parents=True, exist_ok=True)
    (STAGING_DIR / "reports" / "round1").mkdir(parents=True, exist_ok=True)
    (STAGING_DIR / "reports" / "round2").mkdir(parents=True, exist_ok=True)
    (STAGING_DIR / "reports" / "eda").mkdir(parents=True, exist_ok=True)

    # 1. Copy verified ONNX models
    for fn in ("segformer_b5_pilot1245_512x896.onnx", "baseline_segformer_b5_512x896.onnx"):
        src = PROJECT / "exports" / fn
        if not src.is_file():
            raise FileNotFoundError(f"Thiếu mô hình ONNX: {src}. Hãy chạy scripts/export_onnx.py trước.")
        shutil.copy2(src, STAGING_DIR / "models" / fn)

    # 2. Pick 20 diverse BDD100K Val images + GT masks across Night / Rain / Snow / Twilight / Day
    locked = read_json(PROJECT / "data/splits/bdd10k_val_locked.json")
    tags = load_condition_tags(PROJECT / "data/metadata/val10k_tags.csv")
    all_val = list(locked.get("eval_rows", [])) + list(locked.get("dev_rows", []))

    quotas = [
        ("night", lambda t: t.get("timeofday") == "night", 4),
        ("rainy", lambda t: t.get("weather") == "rainy" and t.get("timeofday") != "night", 4),
        ("snowy", lambda t: t.get("weather") == "snowy", 4),
        ("other", lambda t: t.get("timeofday") == "other", 3),
        ("day", lambda t: t.get("timeofday") == "day" and t.get("weather") in ("clear", "overcast"), 5),
    ]
    picked, seen = [], set()
    for _bucket, pred, k in quotas:
        got = 0
        for r in all_val:
            if r["id"] in seen:
                continue
            t = tags.get(r["id"], {})
            if pred(t):
                picked.append((r, t))
                seen.add(r["id"])
                got += 1
                if got >= k:
                    break

    manifest = []
    for r, t in picked:
        src_img = resolve_path(r["image"])
        src_msk = resolve_path(r["mask"])
        shutil.copy2(src_img, STAGING_DIR / "val_samples" / src_img.name)
        shutil.copy2(src_msk, STAGING_DIR / "val_samples" / src_msk.name)
        manifest.append({
            "id": r["id"],
            "image": src_img.name,
            "mask": src_msk.name,
            "timeofday": t.get("timeofday", "unknown"),
            "weather": t.get("weather", "unknown"),
            "surface": t.get("surface", "unknown"),
        })
    (STAGING_DIR / "val_samples" / "demo_val_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # 3. Sample driving MP4 clip for instant Video Temporal EMA testing
    sample_vid = PROJECT / "outputs" / "sample_bdd100k_drive.mp4"
    if not sample_vid.is_file() or sample_vid.stat().st_size < 1024:
        build_bdd100k_sample_video(sample_vid, n_scenes=4, frames_per_scene=12)
    shutil.copy2(sample_vid, STAGING_DIR / "sample_bdd100k_drive.mp4")

    # 4. Copy Round 1, Round 2, and EDA report charts + summary JSONs
    r1_src = PROJECT / "reports/studies/segformer-b5-v3"
    for fn in ("summary.json", "per_class_comparison.png", "training_curves.png"):
        if (r1_src / fn).is_file():
            shutil.copy2(r1_src / fn, STAGING_DIR / "reports" / "round1" / fn)

    r2_src = PROJECT / "reports/studies/round2-tri-arch-658m"
    for fn in ("summary.json", "per_class_comparison.png", "training_curves.png", "confusion_matrix_best.png"):
        if (r2_src / fn).is_file():
            shutil.copy2(r2_src / fn, STAGING_DIR / "reports" / "round2" / fn)

    eda_src = PROJECT / "reports/eda"
    for rel in (
        "class_distribution.png",
        "val_conditions.png",
        "student_vs_bdd100k/student_source_composition.png",
        "student_vs_bdd100k/student_quality_per_class.png",
    ):
        p = eda_src / rel
        if p.is_file():
            shutil.copy2(p, STAGING_DIR / "reports" / "eda" / p.name)

    print(f"[STAGE] Đã gom {len(manifest)} ảnh mẫu Val + 2 mô hình ONNX + video mẫu + báo cáo tại: {STAGING_DIR}", flush=True)
    return STAGING_DIR


def write_user_guide(app_dir: Path):
    guide = """========================================================================
  M33 v3 · SegVision Studio — BẢN PORTABLE DEMO (KHÔNG CẦN CÀI PYTHON)
  Đề tài: Semantic Segmentation 19 lớp giao thông (BDD100K 10K)
  Thành tích chốt cuối Vòng 2 (Tri-Arch 658M): 67,79% mIoU · 94,46% PixAcc
========================================================================

1. CÁCH CHẠY NHANH (WINDOWS 10 / 11):
   - Giải nén toàn bộ tệp ZIP sang một thư mục trên ổ đĩa (VD: D:\\M33_Demo\\).
   - Nhấp đúp vào tệp:  M33_SegVision_v3.exe
   - KHÔNG cần cài Python, KHÔNG cần GPU rời (chạy được trên mọi máy CPU;
     nếu máy có GPU tương thích ONNXRuntime sẽ tự tăng tốc).

2. HƯỚNG DẪN TEST NHANH 4 CHỨC NĂNG TRONG APP:
   [Tab 1 · Soi ảnh & Đối chiếu]
   - Đã đính kèm sẵn 20 ảnh thực tế BDD100K Val (Ngày / Đêm / Mưa / Tuyết /
     Hoàng hôn) kèm nhãn thật GT để chấm mIoU, Pixel Accuracy & Boundary F1.
   - Bấm nút xanh "▶ Chạy suy luận" ở góc trên phải để xem đối chiếu trực tiếp:
     SegFormer-B5 HD (Pilot-1245 · Mask HV v6) vs Baseline 0-shot.
   - Chuyển chế độ xem: Overlay | Mask màu | Lỗi GT | Khác biệt A→B.
   - Bộ lọc "Ẩn mũi xe" (Tắt | Tự động | Cắt đáy %): tự nhận diện & ẩn vùng
     mũi xe/táp-lô camera hành trình mà không làm thay đổi chỉ số mIoU GT.
   - Có thể bấm "Mở ảnh…" để thử phân vùng trên bất kỳ ảnh đường phố nào của bạn!

   [Tab 2 · Video & Webcam EMA]
   - Bấm "🎞 Video mẫu Val" (hoặc "Chọn MP4…" -> "▶ Phát Live") để xem phân
     vùng video thực tế với bộ lọc chống nhấp nháy Temporal EMA Smoothing và
     lọc ẩn mũi xe (Auto Ego-Hood) ổn định theo thời gian.
   - Kéo thanh trượt α (0.00 -> 0.65) và đổi bố cục "Overlay / Song song / Mask màu"
     trực tiếp ngay trong lúc đang phát, hoặc bấm "💾 Xuất MP4" để lưu video.
   - Nếu máy có cắm Webcam, bấm "📷 Webcam" để thử thời gian thực.

   [Tab 3 · Báo cáo Vòng 1–2 & EDA]
   - Xem trọn bộ bảng xếp hạng, biểu đồ 19 lớp, ma trận nhầm lẫn 19×19 và
     kết quả chốt cuối Vòng 2 (Tri-Arch 658M Ensemble: 67,79% mIoU / 71,15%
     18 lớp / 89,96% FW-IoU / 94,46% PixAcc / 64,43% Boundary F1).

   [Tab 4 · Thông tin & Mô hình]
   - Xem thông tin môi trường ONNXRuntime & giải phóng RAM phiên chạy.
"""
    (app_dir / "HUONG_DAN_TEST_DEMO.txt").write_text(guide, encoding="utf-8")


def build_exe():
    stage_bundle_data()

    app_dist = DIST_ROOT / APP_NAME
    if app_dist.exists():
        shutil.rmtree(app_dist)
    if BUILD_WORK.exists():
        shutil.rmtree(BUILD_WORK)

    excludes = [
        "torch", "torchvision", "torchaudio", "transformers", "safetensors",
        "huggingface_hub", "tokenizers", "matplotlib", "scipy", "pandas",
        "sympy", "triton", "tensorboard", "pytest", "IPython", "jupyter",
        "notebook", "onnx", "sklearn", "lxml", "PyQt5", "PyQt6", "PySide6",
        "crewai", "chromadb", "langchain", "openai", "anthropic", "grpc",
    ]
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--windowed",
        "--name", APP_NAME,
        "--distpath", str(DIST_ROOT),
        "--workpath", str(BUILD_WORK),
        "--specpath", str(BUILD_WORK),
        "--paths", str(PROJECT),
        "--collect-data", "customtkinter",
        "--hidden-import", "PIL._tkinter_finder",
    ]
    for ex in excludes:
        cmd += ["--exclude-module", ex]
    cmd.append(str(PROJECT / "portable_app" / "demo_lite_main.py"))

    print("[PYINSTALLER] Đang đóng gói M33_SegVision_v3.exe (Zero-PyTorch ONNX)...", flush=True)
    subprocess.run(cmd, cwd=str(PROJECT), check=True)

    # Copy bundle_data right beside M33_SegVision_v3.exe + User Guide
    shutil.copytree(STAGING_DIR, app_dist / "bundle_data")
    write_user_guide(app_dist)

    dir_mb = sum(f.stat().st_size for f in app_dist.rglob("*") if f.is_file()) / (1024**2)
    print(f"[BUILD OK] Thư mục ứng dụng portable: {app_dist} ({dir_mb:.1f} MB)", flush=True)
    return app_dist


def package_zip(app_dist: Path) -> Path:
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = RELEASE_DIR / ZIP_NAME
    if zip_path.exists():
        zip_path.unlink()

    print(f"[ZIP] Đang nén gói bàn giao: {zip_path}...", flush=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_p in sorted(app_dist.rglob("*")):
            if file_p.is_file():
                rel = file_p.relative_to(app_dist.parent)
                zf.write(file_p, arcname=rel.as_posix())
    zip_mb = zip_path.stat().st_size / (1024**2)
    print(f"[ZIP OK] Đã tạo gói gửi test: {zip_path} ({zip_mb:.1f} MB)", flush=True)
    return zip_path


def main():
    app_dist = build_exe()
    exe_p = app_dist / f"{APP_NAME}.exe"
    smoke_json = BUILD_WORK / "exe_smoke_result.json"
    print(f"[VERIFY] Đang chạy smoke test trực tiếp trên {exe_p.name}...", flush=True)
    subprocess.run([str(exe_p), "--smoke-test", "--smoke-out", str(smoke_json)], check=True, timeout=120)
    if not smoke_json.is_file():
        raise RuntimeError(f"Smoke test .exe không ghi được tệp xác nhận: {smoke_json}")
    print(f"[VERIFY OK] Kết quả chạy thật từ {exe_p.name}:\n{smoke_json.read_text(encoding='utf-8')}", flush=True)
    package_zip(app_dist)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
