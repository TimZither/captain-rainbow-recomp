"""Zero-dependency P6 PPM reader/writer and visual diff metrics (PSNR/MAE/RMSE)."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple


@dataclass
class PpmImage:
    width: int
    height: int
    rgb: bytes  # length == width * height * 3

    def sha256(self) -> str:
        return hashlib.sha256(self.rgb).hexdigest()

    def stats(self) -> dict:
        n_px = self.width * self.height
        if n_px == 0:
            return {"mean_rgb": [0.0, 0.0, 0.0], "std_rgb": [0.0, 0.0, 0.0], "non_black_pct": 0.0}
        data = self.rgb
        sums = [0, 0, 0]
        non_black = 0
        for i in range(0, len(data), 3):
            r, g, b = data[i], data[i + 1], data[i + 2]
            sums[0] += r
            sums[1] += g
            sums[2] += b
            if r > 2 or g > 2 or b > 2:
                non_black += 1
        means = [s / n_px for s in sums]
        var = [0.0, 0.0, 0.0]
        for i in range(0, len(data), 3):
            var[0] += (data[i] - means[0]) ** 2
            var[1] += (data[i + 1] - means[1]) ** 2
            var[2] += (data[i + 2] - means[2]) ** 2
        stds = [math.sqrt(v / n_px) for v in var]
        return {
            "mean_rgb": [round(x, 3) for x in means],
            "std_rgb": [round(x, 3) for x in stds],
            "non_black_pct": round(100.0 * non_black / n_px, 3),
        }


@dataclass
class DiffMetrics:
    width: int
    height: int
    mae: float
    rmse: float
    psnr_db: float
    max_diff: int
    mismatch_pixels: int
    total_pixels: int
    mismatch_pct: float

    def to_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "mae": round(self.mae, 4),
            "rmse": round(self.rmse, 4),
            "psnr_db": round(self.psnr_db, 4),
            "max_diff": self.max_diff,
            "mismatch_pixels": self.mismatch_pixels,
            "total_pixels": self.total_pixels,
            "mismatch_pct": round(self.mismatch_pct, 4),
        }


def read_ppm(path: Path) -> PpmImage:
    raw = path.read_bytes()
    pos = 0
    n = len(raw)

    def next_token() -> bytes:
        nonlocal pos
        while pos < n:
            c = raw[pos]
            if c in (9, 10, 13, 32):
                pos += 1
            elif c == 35:  # '#' comment
                while pos < n and raw[pos] != 10:
                    pos += 1
            else:
                break
        start = pos
        while pos < n and raw[pos] not in (9, 10, 13, 32, 35):
            pos += 1
        return raw[start:pos]

    magic = next_token()
    if magic != b"P6":
        raise ValueError(f"{path}: expected P6 PPM magic, got {magic!r}")
    width = int(next_token())
    height = int(next_token())
    maxval = int(next_token())
    if maxval != 255:
        raise ValueError(f"{path}: unsupported PPM maxval {maxval}")
    if pos < n and raw[pos] in (9, 10, 13, 32):
        pos += 1
    expected = width * height * 3
    rgb = raw[pos : pos + expected]
    if len(rgb) != expected:
        raise ValueError(f"{path}: truncated PPM data ({len(rgb)} < {expected} bytes)")
    return PpmImage(width=width, height=height, rgb=rgb)


def write_ppm(path: Path, img: PpmImage) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = f"P6\n{img.width} {img.height}\n255\n".encode("ascii")
    path.write_bytes(header + img.rgb)


def compare_ppm(
    img_a: PpmImage,
    img_b: PpmImage,
    pixel_tol: int = 4,
    diff_out: Path | None = None,
    amplify: int = 10,
) -> DiffMetrics:
    if (img_a.width, img_a.height) != (img_b.width, img_b.height):
        raise ValueError(
            f"Image dimension mismatch: {img_a.width}x{img_a.height} vs {img_b.width}x{img_b.height}"
        )

    w, h = img_a.width, img_a.height
    total_px = w * h
    if total_px == 0:
        return DiffMetrics(w, h, 0.0, 0.0, 99.99, 0, 0, 0, 0.0)

    a = img_a.rgb
    b = img_b.rgb
    sum_abs = 0
    sum_sq = 0
    max_diff = 0
    bad_px = 0
    diff_buf = bytearray(len(a)) if diff_out is not None else None

    for i in range(0, len(a), 3):
        dr = abs(a[i] - b[i])
        dg = abs(a[i + 1] - b[i + 1])
        db = abs(a[i + 2] - b[i + 2])
        sum_abs += dr + dg + db
        sum_sq += dr * dr + dg * dg + db * db
        px_max = dr if dr >= dg and dr >= db else (dg if dg >= db else db)
        if px_max > max_diff:
            max_diff = px_max
        if px_max > pixel_tol:
            bad_px += 1
        if diff_buf is not None:
            diff_buf[i] = min(255, dr * amplify)
            diff_buf[i + 1] = min(255, dg * amplify)
            diff_buf[i + 2] = min(255, db * amplify)

    if diff_out is not None and diff_buf is not None:
        write_ppm(diff_out, PpmImage(w, h, bytes(diff_buf)))

    channels = total_px * 3.0
    mae = sum_abs / channels
    mse = sum_sq / channels
    rmse = math.sqrt(mse)
    psnr_db = 99.99 if mse <= 1e-12 else 10.0 * math.log10((255.0 * 255.0) / mse)
    mismatch_pct = (100.0 * bad_px) / total_px
    return DiffMetrics(
        width=w,
        height=h,
        mae=mae,
        rmse=rmse,
        psnr_db=psnr_db,
        max_diff=max_diff,
        mismatch_pixels=bad_px,
        total_pixels=total_px,
        mismatch_pct=mismatch_pct,
    )
