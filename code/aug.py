# aug.py
"""
Comprehensive image augmentation library for VLM robustness testing.
Implements augmentations from ImageNet-C benchmark and VLM-specific perturbations.
"""
from __future__ import annotations
from typing import Tuple, Optional, List, Union
import math
import random
import io

import numpy as np
from PIL import Image, ImageOps, ImageEnhance, ImageFilter, ImageDraw, ImageFont


# ---------------------------
# Severity Level Mappings (ImageNet-C style, 1-5)
# ---------------------------

SEVERITY_PARAMS = {
    # Blur
    'gaussian_blur': [0.5, 1.0, 1.5, 2.0, 2.5],
    'motion_blur': [5, 7, 9, 11, 15],
    'defocus_blur': [1.0, 2.0, 3.0, 4.0, 5.0],
    'zoom_blur': [0.02, 0.04, 0.06, 0.08, 0.10],
    'glass_blur': [0.5, 0.7, 0.9, 1.1, 1.3],

    # Noise
    'gaussian_noise': [0.02, 0.04, 0.06, 0.08, 0.10],
    'shot_noise': [25, 15, 10, 7, 5],  # Lower = more noise
    'speckle_noise': [0.05, 0.10, 0.15, 0.20, 0.25],
    'salt_pepper': [0.01, 0.02, 0.04, 0.06, 0.08],

    # Weather
    'fog': [0.2, 0.4, 0.6, 0.8, 1.0],
    'frost': [0.2, 0.4, 0.6, 0.8, 1.0],
    'snow': [0.1, 0.2, 0.3, 0.4, 0.5],
    'rain': [0.1, 0.2, 0.3, 0.4, 0.5],
    'spatter': [0.1, 0.2, 0.3, 0.4, 0.5],

    # Digital
    'jpeg_compression': [80, 65, 50, 35, 20],  # Quality (lower = more compression)
    'pixelate': [0.9, 0.7, 0.5, 0.3, 0.2],  # Scale factor (lower = more pixelated)
    'elastic_transform': [10, 30, 50, 100, 120],  # Alpha (higher = more deformation)

    # Geometric
    'rotate': [5, 10, 15, 20, 30],  # Degrees
    'shear': [5, 10, 15, 20, 25],  # Degrees
    'perspective_transform': [0.05, 0.10, 0.15, 0.20, 0.25],  # Magnitude

    # Color
    'brightness': [0.7, 0.5, 0.3, 0.2, 0.1],  # Factor (lower = darker)
    'brightness_up': [1.3, 1.5, 1.7, 2.0, 2.5],  # Factor (higher = brighter)
    'contrast': [0.7, 0.5, 0.3, 0.2, 0.1],  # Factor (lower = less contrast)
    'contrast_up': [1.3, 1.5, 1.8, 2.2, 3.0],  # Factor (higher = more contrast)
    'saturation': [0.5, 0.3, 0.1, 0.0, 0.0],  # Factor (lower = less saturated)
    'saturation_up': [1.5, 2.0, 2.5, 3.0, 4.0],  # Factor (higher = more saturated)
    'hue_shift': [10, 20, 40, 60, 90],  # Degrees
    'gamma': [0.7, 0.5, 0.4, 0.3, 0.2],  # Gamma (lower = brighter midtones)
    'gamma_up': [1.3, 1.6, 2.0, 2.5, 3.0],  # Gamma (higher = darker midtones)

    # Occlusion
    'random_occlusion': [0.05, 0.10, 0.15, 0.20, 0.25],
    'grid_mask': [0.1, 0.15, 0.2, 0.25, 0.3],
    'center_occlusion': [0.1, 0.2, 0.3, 0.4, 0.5],

    # Quality / Resolution
    'downsample': [0.75, 0.5, 0.35, 0.25, 0.15],
    'upsample': [1.5, 2.0, 3.0, 4.0, 5.0],  # Scale factor
    'posterize': [6, 5, 4, 3, 2],  # Bits per channel
    'solarize': [200, 160, 128, 96, 64],  # Threshold
    'sharpen': [1.5, 2.0, 3.0, 4.0, 6.0],  # Factor

    # VLM-specific
    'text_overlay': [24, 36, 48, 60, 72],  # Font size
    'watermark': [24, 36, 48, 60, 72],  # Font size
    'add_border': [10, 20, 30, 45, 60],  # Border size in pixels

    # Compound transforms
    'affine': [5, 10, 15, 20, 30],  # Rotation degrees (same as rotate)
    'color_jitter': [0.1, 0.2, 0.3, 0.4, 0.5],  # Brightness/contrast/saturation jitter range
}

# Hue jitter range (degrees) for color_jitter at severity 1-5; it scales with severity like the
# brightness/contrast/saturation range above
COLOR_JITTER_HUE = [3.0, 6.0, 9.0, 12.0, 15.0]

# Mapping of augmentation name to parameter name
PARAM_NAMES = {
    # Blur
    'gaussian_blur': 'radius',
    'motion_blur': 'ksize',
    'defocus_blur': 'radius',
    'zoom_blur': 'factor',
    'glass_blur': 'sigma',
    # Noise
    'gaussian_noise': 'std',
    'shot_noise': 'scale',
    'speckle_noise': 'std',
    'salt_pepper': 'amount',
    # Weather
    'fog': 'intensity',
    'frost': 'intensity',
    'snow': 'intensity',
    'rain': 'intensity',
    'spatter': 'intensity',
    # Digital
    'jpeg_compression': 'quality',
    'pixelate': 'scale',
    'elastic_transform': 'alpha',
    # Geometric
    'rotate': 'degrees',
    'shear': 'shear_x_deg',
    'perspective_transform': 'magnitude',
    'affine': 'rotate_deg',
    # Color - decrease
    'brightness': 'factor',
    'contrast': 'factor',
    'saturation': 'factor',
    'gamma': 'gamma',
    # Color - increase
    'brightness_up': 'factor',
    'contrast_up': 'factor',
    'saturation_up': 'factor',
    'gamma_up': 'gamma',
    # Other color
    'hue_shift': 'degrees',
    'posterize': 'bits',
    'solarize': 'threshold',
    'sharpen': 'factor',
    'color_jitter': 'brightness',
    # Occlusion
    'random_occlusion': 'area_ratio',
    'grid_mask': 'ratio',
    'center_occlusion': 'ratio',
    # Resolution
    'downsample': 'scale',
    'upsample': 'scale',
    # VLM-specific
    'text_overlay': 'font_size',
    'watermark': 'font_size',
    'add_border': 'border_size',
}

# Binary augmentations (no severity variation)
BINARY_AUGMENTATIONS = {
    'flip_h', 'flip_v', 'grayscale', 'invert',
    'channel_swap', 'equalize', 'autocontrast'
}


def get_severity_param(aug_name: str, severity: int) -> float:
    """Get parameter value for a given severity level (1-5)."""
    if severity < 1 or severity > 5:
        raise ValueError("Severity must be between 1 and 5")
    if aug_name not in SEVERITY_PARAMS:
        raise ValueError(f"No severity mapping for augmentation: {aug_name}")
    return SEVERITY_PARAMS[aug_name][severity - 1]


def get_param_name(aug_name: str) -> str:
    """Get the parameter name for an augmentation."""
    if aug_name not in PARAM_NAMES:
        raise ValueError(f"No parameter name mapping for augmentation: {aug_name}")
    return PARAM_NAMES[aug_name]


def get_aug_params(aug_name: str, severity: int) -> dict:
    """Get full parameter dict for an augmentation at given severity."""
    if aug_name in BINARY_AUGMENTATIONS:
        return {}
    if aug_name == 'color_jitter':
        # One range for brightness, contrast and saturation, plus a hue range, all set by severity
        jitter = get_severity_param(aug_name, severity)
        return {'brightness': jitter, 'contrast': jitter, 'saturation': jitter,
                'hue': COLOR_JITTER_HUE[severity - 1], 'severity': severity}
    param_name = get_param_name(aug_name)
    param_value = get_severity_param(aug_name, severity)
    return {param_name: param_value, 'severity': severity}


# ---------------------------
# Helpers
# ---------------------------

def _to_uint8(img_f32: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(img_f32 * 255.0), 0, 255).astype(np.uint8)

def _to_float(img_u8: np.ndarray) -> np.ndarray:
    # Supports grayscale (H,W) or color (H,W,3/4)
    if img_u8.dtype == np.float32 or img_u8.dtype == np.float64:
        return np.clip(img_u8, 0.0, 1.0).astype(np.float32)
    return (img_u8.astype(np.float32) / 255.0)

def _check_rgb(img: Image.Image) -> Image.Image:
    # Many ops assume RGB; always convert to RGB for consistency
    if img.mode != "RGB":
        return img.convert("RGB")
    return img

def _compose_affine_matrix(
    img_size: Tuple[int, int],
    rotate_deg: float = 0.0,
    shear_deg: Tuple[float, float] = (0.0, 0.0),
    scale: Tuple[float, float] = (1.0, 1.0),
    translate: Tuple[float, float] = (0.0, 0.0),
    center: Optional[Tuple[float, float]] = None,
):
    """
    Build a 3x3 matrix that maps input->output coordinates (homogeneous).
    Pillow requires the inverse of this (output->input) flattened to 6 coeffs.
    """
    w, h = img_size
    if center is None:
        cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    else:
        cx, cy = center

    th = math.radians(rotate_deg)
    shx = math.tan(math.radians(shear_deg[0]))
    shy = math.tan(math.radians(shear_deg[1]))
    sx, sy = scale
    tx, ty = translate

    # 3x3 helpers
    def T(dx, dy):
        return np.array([[1, 0, dx],
                         [0, 1, dy],
                         [0, 0, 1]], dtype=np.float64)

    def R(theta):
        c, s = math.cos(theta), math.sin(theta)
        return np.array([[c, -s, 0],
                         [s,  c, 0],
                         [0,  0, 1]], dtype=np.float64)

    def S(sx_, sy_):
        return np.array([[sx_, 0,   0],
                         [0,   sy_, 0],
                         [0,   0,   1]], dtype=np.float64)

    def Sh(shx_, shy_):
        return np.array([[1, shx_, 0],
                         [shy_, 1, 0],
                         [0, 0, 1]], dtype=np.float64)

    # Input -> Output: translate * center * rotate * shear * scale * decenter
    M = T(tx, ty) @ T(cx, cy) @ R(th) @ Sh(shx, shy) @ S(sx, sy) @ T(-cx, -cy)
    return M

def _pil_coeffs_from_matrix(M_io: np.ndarray):
    """
    Convert input->output matrix to the 6 Pillow affine coeffs of the inverse mapping.
    Pillow wants: x_in = a*x_out + b*y_out + c; y_in = d*x_out + e*y_out + f
    """
    M_oi = np.linalg.inv(M_io)  # output -> input
    a, b, c = M_oi[0, 0], M_oi[0, 1], M_oi[0, 2]
    d, e, f = M_oi[1, 0], M_oi[1, 1], M_oi[1, 2]
    return (a, b, c, d, e, f)


# ---------------------------
# Geometry
# ---------------------------

def flip_horizontal(img: Image.Image) -> Image.Image:
    """Mirror left-right."""
    return ImageOps.mirror(img)

def flip_vertical(img: Image.Image) -> Image.Image:
    """Flip top-bottom."""
    return ImageOps.flip(img)

def rotate(img: Image.Image, degrees: float, fillcolor: Optional[Tuple[int,int,int]] = None, resample=Image.BICUBIC, expand: bool = True) -> Image.Image:
    """Rotate by degrees (positive = CCW)."""
    return img.rotate(degrees, resample=resample, expand=expand, fillcolor=fillcolor)

def shear(img: Image.Image, shear_x_deg: float = 0.0, shear_y_deg: float = 0.0, fillcolor: Optional[Tuple[int,int,int]] = None, resample=Image.BICUBIC) -> Image.Image:
    """Shear around image center. Positive shear_x slants x with y; shear_y slants y with x."""
    img = _check_rgb(img)
    M = _compose_affine_matrix(img.size, rotate_deg=0.0, shear_deg=(shear_x_deg, shear_y_deg))
    coeffs = _pil_coeffs_from_matrix(M)
    return img.transform(img.size, Image.AFFINE, coeffs, resample=resample, fillcolor=fillcolor)

def affine(
    img: Image.Image,
    rotate_deg: float = 0.0,
    shear_deg: Tuple[float, float] = (0.0, 0.0),
    scale: Tuple[float, float] = (1.0, 1.0),
    translate: Tuple[float, float] = (0.0, 0.0),
    center: Optional[Tuple[float, float]] = None,
    fillcolor: Optional[Tuple[int,int,int]] = None,
    resample=Image.BICUBIC,
) -> Image.Image:
    """General affine transform about a center. Does not change canvas size."""
    img = _check_rgb(img)
    M = _compose_affine_matrix(img.size, rotate_deg, shear_deg, scale, translate, center)
    coeffs = _pil_coeffs_from_matrix(M)
    return img.transform(img.size, Image.AFFINE, coeffs, resample=resample, fillcolor=fillcolor)


# ---------------------------
# Color & intensity
# ---------------------------

def adjust_brightness(img: Image.Image, factor: float) -> Image.Image:
    """
    factor=1 leaves unchanged; <1 darker; >1 brighter.
    """
    img = _check_rgb(img)
    return ImageEnhance.Brightness(img).enhance(factor)

def adjust_contrast(img: Image.Image, factor: float) -> Image.Image:
    """
    factor=1 no change; <1 lower contrast; >1 higher contrast.
    """
    img = _check_rgb(img)
    return ImageEnhance.Contrast(img).enhance(factor)

def adjust_saturation(img: Image.Image, factor: float) -> Image.Image:
    """
    factor=1 no change; 0 -> grayscale; >1 increases saturation.
    """
    img = _check_rgb(img)
    return ImageEnhance.Color(img).enhance(factor)

def hue_shift(img: Image.Image, degrees: float) -> Image.Image:
    """
    Shift hue by given degrees (0-360). RGB-only; converts through HSV.
    """
    img = _check_rgb(img).convert("RGB")
    hsv = img.convert("HSV")
    h, s, v = hsv.split()
    # PIL's H is 0..255 representing 0..360 degrees
    offset = int(round((degrees % 360) * 255.0 / 360.0))
    np_h = (np.array(h, dtype=np.uint16) + offset) % 256
    h2 = Image.fromarray(np_h.astype(np.uint8), mode="L")
    return Image.merge("HSV", (h2, s, v)).convert("RGB")

def adjust_gamma(img: Image.Image, gamma: float, gain: float = 1.0) -> Image.Image:
    """
    Gamma correction: out = gain * in**gamma (in and out in [0,1]).
    """
    if gamma <= 0:
        raise ValueError("gamma must be > 0")
    # Build LUT for 8-bit channels
    inv = 1.0 / 255.0
    lut = [int(np.clip(gain * ((i * inv) ** gamma) * 255.0, 0, 255)) for i in range(256)]
    if img.mode in ("L", "P"):
        return img.point(lut * 1)
    elif img.mode == "RGB":
        return img.point(lut * 3)
    elif img.mode == "RGBA":
        # keep alpha as-is
        r, g, b, a = img.split()
        rgb = Image.merge("RGB", (r, g, b)).point(lut * 3)
        r2, g2, b2 = rgb.split()
        return Image.merge("RGBA", (r2, g2, b2, a))
    else:
        # fallback through RGB conversion
        rgb = img.convert("RGB").point(lut * 3)
        return rgb.convert(img.mode)

def color_jitter(
    img: Image.Image,
    brightness: float = 0.0,
    contrast: float = 0.0,
    saturation: float = 0.0,
    hue: float = 0.0,
    seed: Optional[int] = None,
) -> Image.Image:
    """
    Randomly jitter brightness/contrast/saturation/hue.
    Args are max deltas: e.g., brightness=0.4 -> factor in [0.6, 1.4].
    hue is in degrees; hue=10 -> shift in [-10, +10].
    """
    rng = random.Random(seed)
    ops = []

    # lo/hi are bound as default arguments: a plain closure would read them when the op runs,
    # after the last branch has overwritten them, so all three ops would use the same range
    if brightness > 0:
        lo, hi = max(0.0, 1.0 - brightness), 1.0 + brightness
        ops.append(lambda im, lo=lo, hi=hi: adjust_brightness(im, rng.uniform(lo, hi)))
    if contrast > 0:
        lo, hi = max(0.0, 1.0 - contrast), 1.0 + contrast
        ops.append(lambda im, lo=lo, hi=hi: adjust_contrast(im, rng.uniform(lo, hi)))
    if saturation > 0:
        lo, hi = max(0.0, 1.0 - saturation), 1.0 + saturation
        ops.append(lambda im, lo=lo, hi=hi: adjust_saturation(im, rng.uniform(lo, hi)))
    if hue > 0:
        ops.append(lambda im: hue_shift(im, rng.uniform(-hue, hue)))

    rng.shuffle(ops)
    out = img
    for op in ops:
        out = op(out)
    return out


# ---------------------------
# Noise
# ---------------------------

def add_gaussian_noise(
    img: Image.Image,
    mean: float = 0.0,
    std: float = 0.05,
    per_channel: bool = True,
    seed: Optional[int] = None,
) -> Image.Image:
    """
    Additive Gaussian noise on [0,1] scale, then clip to 8-bit.
    std ~ 0.01..0.15 is typical.
    """
    rng = np.random.default_rng(seed)
    img_rgb = _check_rgb(img).convert("RGB")
    arr = np.array(img_rgb, dtype=np.uint8)
    arrf = _to_float(arr)

    if per_channel:
        noise = rng.normal(mean, std, size=arrf.shape).astype(np.float32)
    else:
        noise = rng.normal(mean, std, size=arrf.shape[:2] + (1,)).astype(np.float32)
    out = _to_uint8(np.clip(arrf + noise, 0.0, 1.0))
    return Image.fromarray(out, mode="RGB")

def add_salt_pepper_noise(
    img: Image.Image,
    amount: float = 0.02,
    s_vs_p: float = 0.5,
    seed: Optional[int] = None,
) -> Image.Image:
    """
    amount: fraction of pixels to corrupt (0..1).
    s_vs_p: proportion of salt vs pepper (salt=white, pepper=black).
    """
    rng = np.random.default_rng(seed)
    img_rgb = _check_rgb(img).convert("RGB")
    arr = np.array(img_rgb, dtype=np.uint8).copy()
    h, w, c = arr.shape
    num = int(amount * h * w)

    # salt (white)
    num_salt = int(num * s_vs_p)
    coords = (rng.integers(0, h, num_salt), rng.integers(0, w, num_salt))
    arr[coords] = 255

    # pepper (black)
    num_pepper = num - num_salt
    coords = (rng.integers(0, h, num_pepper), rng.integers(0, w, num_pepper))
    arr[coords] = 0

    return Image.fromarray(arr, mode="RGB")


# ---------------------------
# Blur
# ---------------------------

def gaussian_blur(img: Image.Image, radius: float = 1.5) -> Image.Image:
    """
    PIL radius ~ sigma. For a classic Gaussian with sigma, radius ~ sigma.
    """
    img = _check_rgb(img)
    return img.filter(ImageFilter.GaussianBlur(radius=radius))

def motion_blur(
    img: Image.Image,
    ksize: int = 9,
    angle_deg: float = 0.0,
    normalize: bool = True,
    resample=Image.BICUBIC,
) -> Image.Image:
    """
    Line-kernel convolution producing motion blur at a given angle.
    ksize must be odd.
    """
    img = _check_rgb(img)
    if ksize % 2 == 0 or ksize < 3:
        raise ValueError("ksize must be an odd integer >= 3")

    # Start with a horizontal 1D kernel at the center row
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    kernel[ksize // 2, :] = 1.0

    # Rotate the kernel by angle to get an oriented line (use PIL on an image of the kernel)
    kimg = Image.fromarray((kernel / kernel.max() * 255.0).astype(np.uint8), mode="L")
    # expand to keep center, then center-crop back to ksize x ksize
    kimg_rot = kimg.rotate(angle_deg, resample=resample, expand=True)
    # center-crop
    kw, kh = kimg_rot.size
    left = (kw - ksize) // 2
    top = (kh - ksize) // 2
    kimg_rot = kimg_rot.crop((left, top, left + ksize, top + ksize))
    k = np.array(kimg_rot, dtype=np.float32)
    k[k < 1] = 0.0  # suppress interpolation fuzz
    if k.sum() == 0:
        k[ksize // 2, :] = 1.0
    if normalize:
        k = k / (k.sum() + 1e-12)

    # Apply kernel using scipy convolution (supports any kernel size)
    from scipy.ndimage import convolve
    img_np = np.array(img, dtype=np.float32)
    out_np = np.zeros_like(img_np)
    for c in range(3):
        out_np[:, :, c] = convolve(img_np[:, :, c], k, mode='reflect')

    return Image.fromarray(np.clip(out_np, 0, 255).astype(np.uint8))


def defocus_blur(
    img: Image.Image,
    radius: float = 3.0,
    alias_blur: float = 0.5,
) -> Image.Image:
    """
    Simulates camera out-of-focus blur using a disk kernel.
    radius: size of the defocus disk.
    alias_blur: additional Gaussian blur to reduce aliasing.
    """
    img = _check_rgb(img)
    img_np = np.array(img, dtype=np.float32)

    # Create disk kernel
    ksize = int(2 * radius + 1)
    if ksize % 2 == 0:
        ksize += 1

    center = ksize // 2
    y, x = np.ogrid[:ksize, :ksize]
    mask = ((x - center) ** 2 + (y - center) ** 2) <= radius ** 2
    kernel = mask.astype(np.float32)
    kernel = kernel / kernel.sum()

    # Apply kernel using scipy convolution (supports any kernel size)
    from scipy.ndimage import convolve
    out_np = np.zeros_like(img_np)
    for c in range(3):
        out_np[:, :, c] = convolve(img_np[:, :, c], kernel, mode='reflect')

    out = Image.fromarray(np.clip(out_np, 0, 255).astype(np.uint8))

    # Apply slight Gaussian blur for anti-aliasing
    if alias_blur > 0:
        out = out.filter(ImageFilter.GaussianBlur(radius=alias_blur))

    return out


def zoom_blur(
    img: Image.Image,
    factor: float = 0.05,
    seed: Optional[int] = None,
) -> Image.Image:
    """
    Radial zoom blur simulating camera zoom during exposure.
    factor: strength of the zoom effect (0.0-0.2 typical).
    """
    img = _check_rgb(img).convert("RGB")
    arr = np.array(img, dtype=np.float32) / 255.0
    h, w = arr.shape[:2]

    # Create multiple scaled versions and blend
    out = np.zeros_like(arr)
    n_samples = 10

    for i in range(n_samples):
        scale = 1.0 + factor * (i / n_samples - 0.5) * 2
        new_w, new_h = int(w * scale), int(h * scale)

        if new_w < 1 or new_h < 1:
            continue

        # Resize and center crop/pad
        scaled = img.resize((new_w, new_h), Image.BILINEAR)

        # Center crop or pad to original size
        if scale > 1:
            left = (new_w - w) // 2
            top = (new_h - h) // 2
            scaled = scaled.crop((left, top, left + w, top + h))
        else:
            # Pad
            padded = Image.new("RGB", (w, h), (128, 128, 128))
            left = (w - new_w) // 2
            top = (h - new_h) // 2
            padded.paste(scaled, (left, top))
            scaled = padded

        out += np.array(scaled, dtype=np.float32) / 255.0

    out = out / n_samples
    return Image.fromarray(_to_uint8(out), mode="RGB")


def glass_blur(
    img: Image.Image,
    sigma: float = 0.7,
    max_delta: int = 2,
    iterations: int = 2,
    seed: Optional[int] = None,
) -> Image.Image:
    """
    Simulates looking through frosted glass by locally shuffling pixels.
    sigma: Gaussian blur sigma.
    max_delta: max pixel displacement.
    iterations: number of shuffle iterations.
    """
    rng = np.random.default_rng(seed)
    img = _check_rgb(img).convert("RGB")

    # First apply Gaussian blur
    img = img.filter(ImageFilter.GaussianBlur(radius=sigma))

    arr = np.array(img, dtype=np.uint8)
    h, w = arr.shape[:2]

    for _ in range(iterations):
        # Generate random displacement field
        dx = rng.integers(-max_delta, max_delta + 1, size=(h, w))
        dy = rng.integers(-max_delta, max_delta + 1, size=(h, w))

        # Create coordinate grids
        yy, xx = np.mgrid[:h, :w]

        # Apply displacement with boundary clamping
        new_x = np.clip(xx + dx, 0, w - 1)
        new_y = np.clip(yy + dy, 0, h - 1)

        # Shuffle pixels
        arr = arr[new_y, new_x]

    # Final blur
    out = Image.fromarray(arr, mode="RGB")
    out = out.filter(ImageFilter.GaussianBlur(radius=sigma))

    return out


# ---------------------------
# Weather & Environmental
# ---------------------------

def fog(
    img: Image.Image,
    intensity: float = 0.5,
    seed: Optional[int] = None,
) -> Image.Image:
    """
    Simulates fog/haze by blending with white and reducing contrast.
    intensity: fog density (0.0-1.0).
    """
    rng = np.random.default_rng(seed)
    img = _check_rgb(img).convert("RGB")
    w, h = img.size

    # Create fog layer with Perlin-like noise pattern
    # Using multiple octaves of noise for more realistic fog
    fog_layer = np.ones((h, w), dtype=np.float32)

    for scale in [1, 2, 4]:
        noise = rng.random((h // (8 * scale) + 1, w // (8 * scale) + 1)).astype(np.float32)
        noise_img = Image.fromarray((noise * 255).astype(np.uint8), mode="L")
        noise_img = noise_img.resize((w, h), Image.BILINEAR)
        fog_layer *= (np.array(noise_img, dtype=np.float32) / 255.0 * 0.3 + 0.7)

    fog_layer = fog_layer * intensity

    # Blend original with white fog
    arr = np.array(img, dtype=np.float32) / 255.0
    fog_color = np.ones_like(arr) * 0.9  # Slightly off-white

    out = arr * (1 - fog_layer[:, :, np.newaxis]) + fog_color * fog_layer[:, :, np.newaxis]

    return Image.fromarray(_to_uint8(out), mode="RGB")


def frost(
    img: Image.Image,
    intensity: float = 0.5,
    seed: Optional[int] = None,
) -> Image.Image:
    """
    Simulates frost/ice crystals on the image.
    intensity: frost coverage (0.0-1.0).
    """
    rng = np.random.default_rng(seed)
    img = _check_rgb(img).convert("RGB")
    w, h = img.size
    arr = np.array(img, dtype=np.float32) / 255.0

    # Create crystalline frost pattern
    frost_pattern = np.zeros((h, w), dtype=np.float32)

    # Add multiple noise layers for crystal-like texture
    for scale in [4, 8, 16]:
        noise = rng.random((h // scale + 1, w // scale + 1)).astype(np.float32)
        noise_img = Image.fromarray((noise * 255).astype(np.uint8), mode="L")
        noise_img = noise_img.resize((w, h), Image.BILINEAR)
        frost_pattern += np.array(noise_img, dtype=np.float32) / 255.0

    frost_pattern = frost_pattern / 3.0
    frost_pattern = np.clip(frost_pattern * 1.5 - 0.25, 0, 1)  # Increase contrast

    # Create frost color (white-blue tint)
    frost_color = np.stack([
        np.ones((h, w)) * 0.85,  # R
        np.ones((h, w)) * 0.9,   # G
        np.ones((h, w)) * 1.0,   # B
    ], axis=-1)

    # Apply frost with intensity
    mask = frost_pattern[:, :, np.newaxis] * intensity
    out = arr * (1 - mask) + frost_color * mask

    # Reduce saturation in frosted areas
    out = np.clip(out, 0, 1)

    return Image.fromarray(_to_uint8(out), mode="RGB")


def snow(
    img: Image.Image,
    intensity: float = 0.3,
    seed: Optional[int] = None,
) -> Image.Image:
    """
    Simulates snow falling and accumulation.
    intensity: snow density (0.0-1.0).
    """
    rng = np.random.default_rng(seed)
    img = _check_rgb(img).convert("RGB")
    w, h = img.size
    arr = np.array(img, dtype=np.float32) / 255.0

    # Create snow particles
    snow_layer = np.zeros((h, w), dtype=np.float32)
    n_flakes = int(intensity * w * h * 0.01)

    # Random snowflake positions
    flake_y = rng.integers(0, h, n_flakes)
    flake_x = rng.integers(0, w, n_flakes)
    flake_size = rng.integers(1, 4, n_flakes)

    for y, x, s in zip(flake_y, flake_x, flake_size):
        y1, y2 = max(0, y - s), min(h, y + s + 1)
        x1, x2 = max(0, x - s), min(w, x + s + 1)
        snow_layer[y1:y2, x1:x2] = 1.0

    # Blur snow for soft effect
    snow_img = Image.fromarray((snow_layer * 255).astype(np.uint8), mode="L")
    snow_img = snow_img.filter(ImageFilter.GaussianBlur(radius=1))
    snow_layer = np.array(snow_img, dtype=np.float32) / 255.0

    # Add snow accumulation (brighten lower portions slightly)
    accumulation = np.linspace(0, intensity * 0.3, h)[:, np.newaxis]
    accumulation = np.broadcast_to(accumulation, (h, w))

    # Combine snow effects
    out = arr + snow_layer[:, :, np.newaxis] * 0.8 + accumulation[:, :, np.newaxis] * 0.2
    out = np.clip(out, 0, 1)

    # Slight brightness reduction (overcast)
    out = out * (1 - intensity * 0.1)

    return Image.fromarray(_to_uint8(out), mode="RGB")


def rain(
    img: Image.Image,
    intensity: float = 0.3,
    angle: float = 10.0,
    seed: Optional[int] = None,
) -> Image.Image:
    """
    Simulates rain streaks on the image.
    intensity: rain density (0.0-1.0).
    angle: slant angle of rain in degrees.
    """
    rng = np.random.default_rng(seed)
    img = _check_rgb(img).convert("RGB")
    w, h = img.size
    arr = np.array(img, dtype=np.float32) / 255.0

    # Create rain streaks
    rain_layer = np.zeros((h, w), dtype=np.float32)
    n_drops = int(intensity * w * 0.5)

    drop_x = rng.integers(0, w, n_drops)
    drop_y = rng.integers(0, h, n_drops)
    drop_length = rng.integers(10, 30, n_drops)

    # Draw rain streaks
    rain_img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(rain_img)

    angle_rad = math.radians(angle)
    for x, y, length in zip(drop_x, drop_y, drop_length):
        dx = int(length * math.sin(angle_rad))
        dy = int(length * math.cos(angle_rad))
        draw.line([(x, y), (x + dx, y + dy)], fill=200, width=1)

    # Blur rain slightly
    rain_img = rain_img.filter(ImageFilter.GaussianBlur(radius=0.5))
    rain_layer = np.array(rain_img, dtype=np.float32) / 255.0

    # Add rain to image
    out = arr + rain_layer[:, :, np.newaxis] * 0.6

    # Darken image slightly (overcast)
    out = out * (1 - intensity * 0.15)
    out = np.clip(out, 0, 1)

    return Image.fromarray(_to_uint8(out), mode="RGB")


def spatter(
    img: Image.Image,
    intensity: float = 0.3,
    seed: Optional[int] = None,
) -> Image.Image:
    """
    Simulates water droplets/mud spatter on camera lens.
    intensity: spatter density (0.0-1.0).
    """
    rng = np.random.default_rng(seed)
    img = _check_rgb(img).convert("RGB")
    w, h = img.size
    arr = np.array(img, dtype=np.float32) / 255.0

    # Create spatter droplets
    spatter_img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(spatter_img)

    n_drops = int(intensity * 100)
    for _ in range(n_drops):
        x = int(rng.integers(0, w))
        y = int(rng.integers(0, h))
        r = int(rng.integers(5, 30))
        opacity = int(rng.integers(100, 200))
        draw.ellipse([(x - r, y - r), (x + r, y + r)], fill=opacity)

    # Blur for soft edges
    spatter_img = spatter_img.filter(ImageFilter.GaussianBlur(radius=3))
    spatter_layer = np.array(spatter_img, dtype=np.float32) / 255.0

    # Apply lens distortion effect in spatter areas
    # Blur the underlying image where spatters are
    blurred = img.filter(ImageFilter.GaussianBlur(radius=5))
    blurred_arr = np.array(blurred, dtype=np.float32) / 255.0

    # Blend original with blurred based on spatter mask
    mask = spatter_layer[:, :, np.newaxis]
    out = arr * (1 - mask) + blurred_arr * mask * 0.7 + mask * 0.3  # Add some white
    out = np.clip(out, 0, 1)

    return Image.fromarray(_to_uint8(out), mode="RGB")


# ---------------------------
# Digital / Compression
# ---------------------------

def jpeg_compression(
    img: Image.Image,
    quality: int = 50,
) -> Image.Image:
    """
    Apply JPEG compression artifacts.
    quality: JPEG quality (1-100, lower = more artifacts).
    """
    img = _check_rgb(img).convert("RGB")

    # Compress and decompress via in-memory buffer
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)

    return Image.open(buffer).convert("RGB")


def pixelate(
    img: Image.Image,
    scale: float = 0.5,
) -> Image.Image:
    """
    Pixelate image by downsampling and upsampling.
    scale: downscale factor (0.1-1.0, lower = more pixelated).
    """
    img = _check_rgb(img)
    w, h = img.size

    # Downscale with nearest neighbor
    small_w = max(1, int(w * scale))
    small_h = max(1, int(h * scale))

    small = img.resize((small_w, small_h), Image.NEAREST)
    # Upscale back with nearest neighbor for blocky effect
    return small.resize((w, h), Image.NEAREST)


def elastic_transform(
    img: Image.Image,
    alpha: float = 50.0,
    sigma: float = 5.0,
    seed: Optional[int] = None,
) -> Image.Image:
    """
    Apply elastic deformation.
    alpha: intensity of deformation.
    sigma: smoothness of deformation field.
    """
    rng = np.random.default_rng(seed)
    img = _check_rgb(img).convert("RGB")
    arr = np.array(img, dtype=np.uint8)
    h, w = arr.shape[:2]

    # Generate random displacement fields
    dx = rng.random((h, w)).astype(np.float32) * 2 - 1
    dy = rng.random((h, w)).astype(np.float32) * 2 - 1

    # Smooth the displacement fields
    dx_img = Image.fromarray(((dx + 1) * 127.5).astype(np.uint8), mode="L")
    dy_img = Image.fromarray(((dy + 1) * 127.5).astype(np.uint8), mode="L")

    dx_img = dx_img.filter(ImageFilter.GaussianBlur(radius=sigma))
    dy_img = dy_img.filter(ImageFilter.GaussianBlur(radius=sigma))

    dx = (np.array(dx_img, dtype=np.float32) / 127.5 - 1) * alpha
    dy = (np.array(dy_img, dtype=np.float32) / 127.5 - 1) * alpha

    # Create coordinate grids
    yy, xx = np.mgrid[:h, :w]

    # Apply displacement
    new_x = np.clip(xx + dx, 0, w - 1).astype(np.int32)
    new_y = np.clip(yy + dy, 0, h - 1).astype(np.int32)

    # Remap pixels
    out = arr[new_y, new_x]

    return Image.fromarray(out, mode="RGB")


# ---------------------------
# Additional Noise Types
# ---------------------------

def shot_noise(
    img: Image.Image,
    scale: float = 10.0,
    seed: Optional[int] = None,
) -> Image.Image:
    """
    Poisson/shot noise simulating low-light sensor noise.
    scale: controls noise level (lower = more noise).
    """
    rng = np.random.default_rng(seed)
    img = _check_rgb(img).convert("RGB")
    arr = np.array(img, dtype=np.float32) / 255.0

    # Apply Poisson noise
    noisy = rng.poisson(arr * scale) / scale
    noisy = np.clip(noisy, 0, 1)

    return Image.fromarray(_to_uint8(noisy), mode="RGB")


def speckle_noise(
    img: Image.Image,
    std: float = 0.15,
    seed: Optional[int] = None,
) -> Image.Image:
    """
    Multiplicative speckle noise (common in radar/medical imaging).
    std: standard deviation of multiplicative noise.
    """
    rng = np.random.default_rng(seed)
    img = _check_rgb(img).convert("RGB")
    arr = np.array(img, dtype=np.float32) / 255.0

    # Multiplicative noise: out = in * (1 + noise)
    noise = rng.normal(0, std, size=arr.shape).astype(np.float32)
    noisy = arr * (1 + noise)
    noisy = np.clip(noisy, 0, 1)

    return Image.fromarray(_to_uint8(noisy), mode="RGB")


# ---------------------------
# Occlusion
# ---------------------------

def random_occlusion(
    img: Image.Image,
    area_ratio: float = 0.1,
    aspect_ratio_range: Tuple[float, float] = (0.3, 3.3),
    fill_color: Union[Tuple[int, int, int], str] = (128, 128, 128),
    seed: Optional[int] = None,
) -> Image.Image:
    """
    Random rectangular occlusion (random erasing).
    area_ratio: fraction of image area to occlude.
    aspect_ratio_range: range of aspect ratios for the rectangle.
    fill_color: color to fill occluded region, or 'noise' for random noise.
    """
    rng = np.random.default_rng(seed)
    img = _check_rgb(img).convert("RGB")
    w, h = img.size

    # Calculate rectangle dimensions
    area = w * h * area_ratio
    aspect_ratio = rng.uniform(*aspect_ratio_range)

    rect_w = int(math.sqrt(area * aspect_ratio))
    rect_h = int(math.sqrt(area / aspect_ratio))

    rect_w = min(rect_w, w)
    rect_h = min(rect_h, h)

    # Random position
    x = rng.integers(0, w - rect_w + 1)
    y = rng.integers(0, h - rect_h + 1)

    # Create occluded image
    arr = np.array(img, dtype=np.uint8)

    if fill_color == 'noise':
        arr[y:y+rect_h, x:x+rect_w] = rng.integers(0, 256, (rect_h, rect_w, 3), dtype=np.uint8)
    else:
        arr[y:y+rect_h, x:x+rect_w] = fill_color

    return Image.fromarray(arr, mode="RGB")


def grid_mask(
    img: Image.Image,
    ratio: float = 0.2,
    grid_size: int = 32,
    fill_color: Tuple[int, int, int] = (128, 128, 128),
    seed: Optional[int] = None,
) -> Image.Image:
    """
    Grid-based masking (systematic occlusion pattern).
    ratio: fraction of grid cells to mask.
    grid_size: size of each grid cell.
    fill_color: color to fill masked cells.
    """
    rng = np.random.default_rng(seed)
    img = _check_rgb(img).convert("RGB")
    w, h = img.size
    arr = np.array(img, dtype=np.uint8)

    # Calculate number of grid cells
    n_cols = (w + grid_size - 1) // grid_size
    n_rows = (h + grid_size - 1) // grid_size

    # Randomly select cells to mask
    n_cells = n_cols * n_rows
    n_mask = int(n_cells * ratio)
    mask_indices = rng.choice(n_cells, n_mask, replace=False)

    for idx in mask_indices:
        row = idx // n_cols
        col = idx % n_cols

        y1 = row * grid_size
        y2 = min(y1 + grid_size, h)
        x1 = col * grid_size
        x2 = min(x1 + grid_size, w)

        arr[y1:y2, x1:x2] = fill_color

    return Image.fromarray(arr, mode="RGB")


def center_occlusion(
    img: Image.Image,
    ratio: float = 0.3,
    fill_color: Tuple[int, int, int] = (128, 128, 128),
) -> Image.Image:
    """
    Occlude the center of the image.
    ratio: fraction of image dimensions to occlude.
    fill_color: color to fill occluded region.
    """
    img = _check_rgb(img).convert("RGB")
    w, h = img.size
    arr = np.array(img, dtype=np.uint8)

    # Calculate center rectangle
    rect_w = int(w * ratio)
    rect_h = int(h * ratio)

    x = (w - rect_w) // 2
    y = (h - rect_h) // 2

    arr[y:y+rect_h, x:x+rect_w] = fill_color

    return Image.fromarray(arr, mode="RGB")


# ---------------------------
# VLM-Specific Perturbations
# ---------------------------

def text_overlay(
    img: Image.Image,
    text: str = "SAMPLE TEXT",
    position: str = "random",
    font_size: int = 24,
    color: Tuple[int, int, int] = (255, 0, 0),
    opacity: float = 0.7,
    seed: Optional[int] = None,
) -> Image.Image:
    """
    Add text overlay to test if VLMs confuse overlaid text with image content.
    text: text to overlay.
    position: 'random', 'center', 'top', 'bottom'.
    font_size: size of the text.
    color: text color.
    opacity: text opacity (0.0-1.0).
    """
    rng = random.Random(seed)
    img = _check_rgb(img).convert("RGBA")
    w, h = img.size

    # Create text layer
    txt_layer = Image.new("RGBA", (w, h), (255, 255, 255, 0))
    draw = ImageDraw.Draw(txt_layer)

    # Try to use a default font, fallback to default
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", font_size)
    except (OSError, IOError):
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", font_size)
        except (OSError, IOError):
            font = ImageFont.load_default()

    # Get text bounding box
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    # Calculate position
    if position == "center":
        x, y = (w - text_w) // 2, (h - text_h) // 2
    elif position == "top":
        x, y = (w - text_w) // 2, 10
    elif position == "bottom":
        x, y = (w - text_w) // 2, h - text_h - 10
    else:  # random
        x = rng.randint(0, max(0, w - text_w))
        y = rng.randint(0, max(0, h - text_h))

    # Draw text with opacity
    rgba_color = color + (int(255 * opacity),)
    draw.text((x, y), text, font=font, fill=rgba_color)

    # Composite
    out = Image.alpha_composite(img, txt_layer)
    return out.convert("RGB")


def watermark(
    img: Image.Image,
    text: str = "WATERMARK",
    opacity: float = 0.3,
    angle: float = -45,
    font_size: int = 36,
    spacing: int = 50,
    seed: Optional[int] = None,
) -> Image.Image:
    """
    Add diagonal watermark pattern (common in stock photos).
    text: watermark text.
    opacity: watermark opacity (0.0-1.0).
    angle: rotation angle of watermark.
    font_size: size of watermark text (larger = more prominent).
    spacing: gap between watermark tiles (smaller = denser).
    """
    img = _check_rgb(img).convert("RGBA")
    w, h = img.size

    # Create watermark layer
    txt_layer = Image.new("RGBA", (w * 2, h * 2), (255, 255, 255, 0))
    draw = ImageDraw.Draw(txt_layer)

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", font_size)
    except (OSError, IOError):
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", font_size)
        except (OSError, IOError):
            font = ImageFont.load_default()

    # Tile watermark text
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0] + spacing
    text_h = bbox[3] - bbox[1] + spacing

    color = (128, 128, 128, int(255 * opacity))

    for y in range(0, h * 2, text_h):
        for x in range(0, w * 2, text_w):
            draw.text((x, y), text, font=font, fill=color)

    # Rotate watermark layer
    txt_layer = txt_layer.rotate(angle, expand=False, center=(w, h))

    # Crop to original size
    txt_layer = txt_layer.crop((w // 2, h // 2, w // 2 + w, h // 2 + h))

    # Composite
    out = Image.alpha_composite(img, txt_layer)
    return out.convert("RGB")


def add_border(
    img: Image.Image,
    border_size: int = 20,
    color: Tuple[int, int, int] = (0, 0, 0),
) -> Image.Image:
    """
    Add a border/frame around the image.
    border_size: width of border in pixels.
    color: border color.
    """
    img = _check_rgb(img).convert("RGB")
    return ImageOps.expand(img, border=border_size, fill=color)


def invert(img: Image.Image) -> Image.Image:
    """
    Invert image colors (negative).
    """
    img = _check_rgb(img).convert("RGB")
    return ImageOps.invert(img)


def channel_swap(
    img: Image.Image,
    order: Tuple[int, int, int] = (2, 1, 0),
) -> Image.Image:
    """
    Swap color channels (e.g., RGB to BGR).
    order: new channel order as indices (0=R, 1=G, 2=B).
    """
    img = _check_rgb(img).convert("RGB")
    arr = np.array(img)
    arr = arr[:, :, list(order)]
    return Image.fromarray(arr, mode="RGB")


def grayscale_with_color_hint(
    img: Image.Image,
    color_ratio: float = 0.1,
    seed: Optional[int] = None,
) -> Image.Image:
    """
    Convert mostly to grayscale but keep some color information.
    Tests if VLM relies heavily on color cues.
    color_ratio: how much original color to preserve (0.0-1.0).
    """
    img = _check_rgb(img).convert("RGB")
    gray = ImageOps.grayscale(img).convert("RGB")

    arr_color = np.array(img, dtype=np.float32)
    arr_gray = np.array(gray, dtype=np.float32)

    out = arr_gray * (1 - color_ratio) + arr_color * color_ratio
    return Image.fromarray(out.astype(np.uint8), mode="RGB")


# ---------------------------
# Image Quality Transforms
# ---------------------------

def downsample(
    img: Image.Image,
    scale: float = 0.5,
) -> Image.Image:
    """
    Downsample and upsample back to original size (tests resolution sensitivity).
    scale: downscale factor (0.1-1.0, lower = more quality loss).
    """
    img = _check_rgb(img)
    w, h = img.size

    # Downsample
    small_w = max(1, int(w * scale))
    small_h = max(1, int(h * scale))
    small = img.resize((small_w, small_h), Image.BILINEAR)

    # Upsample back
    return small.resize((w, h), Image.BILINEAR)


def upsample(
    img: Image.Image,
    scale: float = 2.0,
) -> Image.Image:
    """
    Upsample image then center crop back to original size.
    Tests if model is sensitive to interpolation artifacts from upscaling.
    scale: upscale factor (>1.0, higher = more interpolation artifacts).
    """
    img = _check_rgb(img)
    w, h = img.size

    # Upsample
    large_w = int(w * scale)
    large_h = int(h * scale)
    large = img.resize((large_w, large_h), Image.BILINEAR)

    # Center crop back to original size
    left = (large_w - w) // 2
    top = (large_h - h) // 2
    return large.crop((left, top, left + w, top + h))


def sharpen(
    img: Image.Image,
    factor: float = 2.0,
) -> Image.Image:
    """
    Sharpen image.
    factor: sharpening strength (1.0 = original, >1 = sharper).
    """
    img = _check_rgb(img)
    return ImageEnhance.Sharpness(img).enhance(factor)


def posterize(
    img: Image.Image,
    bits: int = 4,
) -> Image.Image:
    """
    Reduce color depth (posterization).
    bits: number of bits per channel (1-8).
    """
    img = _check_rgb(img).convert("RGB")
    return ImageOps.posterize(img, bits)


def solarize(
    img: Image.Image,
    threshold: int = 128,
) -> Image.Image:
    """
    Solarize image (invert pixels above threshold).
    threshold: pixel value threshold for inversion (0-255).
    """
    img = _check_rgb(img).convert("RGB")
    return ImageOps.solarize(img, threshold)


def equalize(img: Image.Image) -> Image.Image:
    """
    Histogram equalization for contrast normalization.
    """
    img = _check_rgb(img).convert("RGB")
    return ImageOps.equalize(img)


def autocontrast(
    img: Image.Image,
    cutoff: float = 0,
) -> Image.Image:
    """
    Maximize contrast by stretching histogram.
    cutoff: percentage to cut off from histogram ends.
    """
    img = _check_rgb(img).convert("RGB")
    return ImageOps.autocontrast(img, cutoff=cutoff)


# ---------------------------
# Perspective Transform
# ---------------------------

def perspective_transform(
    img: Image.Image,
    magnitude: float = 0.1,
    direction: str = "random",
    seed: Optional[int] = None,
) -> Image.Image:
    """
    Apply perspective transformation.
    magnitude: strength of perspective effect (0.0-0.3).
    direction: 'left', 'right', 'top', 'bottom', or 'random'.
    """
    rng = random.Random(seed)
    img = _check_rgb(img).convert("RGB")
    w, h = img.size

    if direction == "random":
        direction = rng.choice(["left", "right", "top", "bottom"])

    # Define corner offsets based on direction
    m = magnitude
    if direction == "left":
        # Tilt left side inward
        coeffs = _find_perspective_coeffs(
            [(0, 0), (w, 0), (w, h), (0, h)],
            [(int(w * m), int(h * m)), (w, 0), (w, h), (int(w * m), int(h * (1 - m)))]
        )
    elif direction == "right":
        # Tilt right side inward
        coeffs = _find_perspective_coeffs(
            [(0, 0), (w, 0), (w, h), (0, h)],
            [(0, 0), (int(w * (1 - m)), int(h * m)), (int(w * (1 - m)), int(h * (1 - m))), (0, h)]
        )
    elif direction == "top":
        # Tilt top inward
        coeffs = _find_perspective_coeffs(
            [(0, 0), (w, 0), (w, h), (0, h)],
            [(int(w * m), int(h * m)), (int(w * (1 - m)), int(h * m)), (w, h), (0, h)]
        )
    else:  # bottom
        # Tilt bottom inward
        coeffs = _find_perspective_coeffs(
            [(0, 0), (w, 0), (w, h), (0, h)],
            [(0, 0), (w, 0), (int(w * (1 - m)), int(h * (1 - m))), (int(w * m), int(h * (1 - m)))]
        )

    return img.transform((w, h), Image.PERSPECTIVE, coeffs, Image.BICUBIC)


def _find_perspective_coeffs(source_coords, target_coords):
    """
    Find perspective transform coefficients.
    Maps source quadrilateral to target quadrilateral.
    """
    matrix = []
    for s, t in zip(source_coords, target_coords):
        matrix.append([t[0], t[1], 1, 0, 0, 0, -s[0]*t[0], -s[0]*t[1]])
        matrix.append([0, 0, 0, t[0], t[1], 1, -s[1]*t[0], -s[1]*t[1]])

    A = np.array(matrix, dtype=np.float64)
    B = np.array([p for s in source_coords for p in s], dtype=np.float64)

    coeffs = np.linalg.lstsq(A, B, rcond=None)[0]
    return tuple(coeffs)


# ---------------------------
# Convenience: one-liner pipelines
# ---------------------------

def standard_classification_augs(
    img: Image.Image,
    do_hflip: bool = True,
    max_rotate: float = 10.0,
    jitter: Tuple[float, float, float, float] = (0.2, 0.2, 0.2, 5.0),  # (B,C,S,H[deg])
    seed: Optional[int] = None,
) -> Image.Image:
    """
    A simple-but-strong pipeline for natural images (classification).
    """
    rng = random.Random(seed)
    out = img
    if do_hflip and rng.random() < 0.5:
        out = flip_horizontal(out)
    if max_rotate > 0:
        out = rotate(out, rng.uniform(-max_rotate, max_rotate), expand=True, fillcolor=(0, 0, 0))
    b, c, s, h = jitter
    out = color_jitter(out, b, c, s, h, seed=rng.randrange(10_000_000))
    return out
