#!/usr/bin/env python3
"""Prepare dual-view (full-letterbox + center-50% high-detail) images and native-resolution optical quality features for QC v4.

Zero-leakage: extracts unsupervised image quality statistics only (no labels used).
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage


def letterbox_320(im: Image.Image) -> Image.Image:
    im_copy = im.copy()
    im_copy.thumbnail((320, 320), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (320, 320), (0, 0, 0))
    canvas.paste(im_copy, ((320 - im_copy.width) // 2, (320 - im_copy.height) // 2))
    return canvas


def center50_320(im: Image.Image) -> Image.Image:
    w, h = im.size
    side = max(16, round(min(w, h) * 0.55))
    left = (w - side) // 2
    top = (h - side) // 2
    return im.crop((left, top, left + side, top + side)).resize((320, 320), Image.Resampling.LANCZOS)


def optical_features_from_pil(im: Image.Image) -> list[float]:
    """Compute 28 device-invariant native/high-resolution optical quality features."""
    orig_w, orig_h = im.size
    aspect = float(orig_w) / max(float(orig_h), 1.0)

    # Work at standardized high-res (long edge = 1024) for consistent spatial frequency across cameras
    im_hr = im.copy()
    im_hr.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    arr = np.asarray(im_hr, dtype=np.float32) / 255.0  # H, W, 3
    h, w, _ = arr.shape
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    # Define center 50% box and outer ring
    ch0, ch1 = h // 4, (3 * h) // 4
    cw0, cw1 = w // 4, (3 * w) // 4
    c_gray = gray[ch0:ch1, cw0:cw1]
    c_arr = arr[ch0:ch1, cw0:cw1]

    # 1. Laplacian sharpness (full & center)
    lap = ndimage.laplace(gray)
    lap_c = lap[ch0:ch1, cw0:cw1]
    lap_var_full = float(np.var(lap))
    lap_var_center = float(np.var(lap_c))
    lap_p95_center = float(np.percentile(np.abs(lap_c), 95))

    # 2. Tenengrad (Sobel gradient magnitude energy)
    gx = ndimage.sobel(gray, axis=1)
    gy = ndimage.sobel(gray, axis=0)
    grad = np.hypot(gx, gy)
    grad_c = grad[ch0:ch1, cw0:cw1]
    ten_full = float(np.mean(grad ** 2))
    ten_center = float(np.mean(grad_c ** 2))
    ten_p90_center = float(np.percentile(grad_c, 90))
    sharp_ratio = float((ten_center + 1e-6) / (ten_full + 1e-6))

    # 3. Native 1:1 center patch sharpness (512x512 native pixels without downsampling!)
    nw, nh = orig_w, orig_h
    ps = min(512, nw, nh)
    nl, nt = (nw - ps) // 2, (nh - ps) // 2
    native_patch = np.asarray(im.crop((nl, nt, nl + ps, nt + ps)).convert("L"), dtype=np.float32) / 255.0
    native_lap = ndimage.laplace(native_patch)
    native_lap_var = float(np.var(native_lap))
    native_gx = ndimage.sobel(native_patch, axis=1)
    native_gy = ndimage.sobel(native_patch, axis=0)
    native_ten = float(np.mean(native_gx ** 2 + native_gy ** 2))

    # 4. FFT high-frequency energy ratio on center patch (256x256)
    fft_patch = c_gray
    f = np.fft.fftshift(np.fft.fft2(fft_patch - fft_patch.mean()))
    mag = np.abs(f) ** 2
    fh, fw = mag.shape
    yy, xx = np.ogrid[:fh, :fw]
    rr = np.sqrt(((yy - fh / 2.0) / (fh / 2.0)) ** 2 + ((xx - fw / 2.0) / (fw / 2.0)) ** 2)
    tot_e = float(mag.sum()) + 1e-8
    fft_mid = float(mag[(rr >= 0.15) & (rr < 0.45)].sum() / tot_e)
    fft_high = float(mag[rr >= 0.45].sum() / tot_e)

    # 5. Exposure, glare, darkness, dynamic range
    bright_full = float(np.mean(gray > 0.95))
    dark_full = float(np.mean(gray < 0.05))
    bright_center = float(np.mean(c_gray > 0.95))
    dark_center = float(np.mean(c_gray < 0.05))
    p5, p50, p95 = np.percentile(c_gray, [5, 50, 95])
    dyn_range = float(p95 - p5)
    center_mean = float(c_gray.mean())
    center_std = float(c_gray.std())
    full_mean = float(gray.mean())
    full_std = float(gray.std())
    center_to_full_luma = float((center_mean + 1e-4) / (full_mean + 1e-4))

    # 6. Color & saturation stats in center
    c_max = np.max(c_arr, axis=2)
    c_min = np.min(c_arr, axis=2)
    sat = (c_max - c_min) / (c_max + 1e-5)
    sat_mean = float(sat.mean())
    sat_std = float(sat.std())
    r_mean, g_mean, b_mean = [float(c_arr[:, :, i].mean()) for i in range(3)]
    rg_ratio = float((r_mean + 1e-4) / (g_mean + 1e-4))
    bg_ratio = float((b_mean + 1e-4) / (g_mean + 1e-4))

    # 7. Center-vs-quadrant symmetry (detects off-center eye / eyelid occlusion)
    qh, qw = c_gray.shape[0] // 2, c_gray.shape[1] // 2
    q_means = [
        float(c_gray[:qh, :qw].mean()),
        float(c_gray[:qh, qw:].mean()),
        float(c_gray[qh:, :qw].mean()),
        float(c_gray[qh:, qw:].mean()),
    ]
    quad_std = float(np.std(q_means))

    return [
        aspect,
        np.log1p(lap_var_full * 1e4),
        np.log1p(lap_var_center * 1e4),
        lap_p95_center,
        np.log1p(ten_full * 1e3),
        np.log1p(ten_center * 1e3),
        ten_p90_center,
        sharp_ratio,
        np.log1p(native_lap_var * 1e4),
        np.log1p(native_ten * 1e3),
        fft_mid,
        fft_high,
        bright_full,
        dark_full,
        bright_center,
        dark_center,
        float(p5),
        float(p50),
        float(p95),
        dyn_range,
        center_mean,
        center_std,
        full_mean,
        full_std,
        center_to_full_luma,
        sat_mean,
        sat_std,
        rg_ratio,
        bg_ratio,
        quad_std,
    ]


def process_one(args):
    idx, src_path, out_full, out_center = args
    with Image.open(src_path) as raw:
        im = ImageOps.exif_transpose(raw).convert("RGB")
        feats = optical_features_from_pil(im)
        if out_full is not None:
            letterbox_320(im).save(out_full, quality=95)
        if out_center is not None:
            center50_320(im).save(out_center, quality=95)
    return idx, feats


def main():
    dev_base = Path("working_files/ccs_qc_external")
    dev_rows = [json.loads(l) for l in (dev_base / "development_manifest.jsonl").open()]

    out_dir = Path("working_files/ccs_qc_v4")
    full_dir = out_dir / "dev_full_320"
    center_dir = out_dir / "dev_center_320"
    full_dir.mkdir(parents=True, exist_ok=True)
    center_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for i, r in enumerate(dev_rows):
        sid = r["sample_id"]
        tasks.append((
            i,
            str(dev_base / r["local_image_path"]),
            str(full_dir / f"{sid}.jpg"),
            str(center_dir / f"{sid}.jpg"),
        ))

    print(f"Processing {len(tasks)} dev QC images (dual-view 320px + 30 native optical features)...")
    dev_feats = np.zeros((len(tasks), 30), dtype=np.float32)
    with ProcessPoolExecutor(max_workers=8) as ex:
        for idx, feats in ex.map(process_one, tasks, chunksize=16):
            dev_feats[idx] = feats
    np.save(out_dir / "dev_optical_features.npy", dev_feats)
    print("Saved dev_optical_features.npy:", dev_feats.shape)

    # Also precompute unsupervised optical features for external 591 (no labels touched!)
    ext_dir = Path("tmp/external_val_20261130/外部验证汇总")
    ext_files = sorted([p for p in ext_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    ext_tasks = [(i, str(p), None, None) for i, p in enumerate(ext_files)]
    print(f"Extracting unsupervised optical features for {len(ext_tasks)} external images...")
    ext_feats = np.zeros((len(ext_tasks), 30), dtype=np.float32)
    with ProcessPoolExecutor(max_workers=8) as ex:
        for idx, feats in ex.map(process_one, ext_tasks, chunksize=16):
            ext_feats[idx] = feats
    np.save(out_dir / "ext_optical_features.npy", ext_feats)
    (out_dir / "ext_optical_filenames.json").write_text(json.dumps([p.name for p in ext_files], ensure_ascii=False))
    print("Saved ext_optical_features.npy:", ext_feats.shape)


if __name__ == "__main__":
    main()
