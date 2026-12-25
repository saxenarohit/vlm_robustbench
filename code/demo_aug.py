"""
Demo script for aug.py - Image augmentation library for VLM robustness testing.

Usage:
    # Apply a single augmentation at severity 3
    python demo_aug.py --image example.jpg --aug gaussian_blur --severity 3

    # Apply a binary augmentation (no severity)
    python demo_aug.py --image example.jpg --aug flip_h

    # Apply all augmentations at severity 3 and save to output folder
    python demo_aug.py --image example.jpg --all --severity 3 --output_dir augmented_samples/

    # List all available augmentations
    python demo_aug.py --list
"""
import argparse
from pathlib import Path
from PIL import Image

from aug import (
    SEVERITY_PARAMS, PARAM_NAMES, BINARY_AUGMENTATIONS,
    get_aug_params, get_severity_param,
    # Blur
    gaussian_blur, motion_blur, defocus_blur, zoom_blur, glass_blur,
    # Noise
    add_gaussian_noise as gaussian_noise, shot_noise, speckle_noise, add_salt_pepper_noise as salt_pepper,
    # Weather
    fog, frost, snow, rain, spatter,
    # Digital
    jpeg_compression, pixelate, elastic_transform,
    # Geometric
    rotate, shear, perspective_transform, affine,
    # Color
    adjust_brightness, adjust_contrast, adjust_saturation, hue_shift, adjust_gamma, color_jitter,
    # Occlusion
    random_occlusion, grid_mask, center_occlusion,
    # Quality
    downsample, upsample, posterize, solarize, sharpen,
    # VLM-specific
    text_overlay, watermark, add_border,
    # Binary
    flip_horizontal, flip_vertical, grayscale_with_color_hint, invert,
    channel_swap, equalize, autocontrast,
)

# Map augmentation names to functions
AUG_FUNCTIONS = {
    'gaussian_blur': lambda img, **p: gaussian_blur(img, radius=p['radius']),
    'motion_blur': lambda img, **p: motion_blur(img, ksize=p['ksize']),
    'defocus_blur': lambda img, **p: defocus_blur(img, radius=p['radius']),
    'zoom_blur': lambda img, **p: zoom_blur(img, factor=p['factor']),
    'glass_blur': lambda img, **p: glass_blur(img, sigma=p['sigma']),
    'gaussian_noise': lambda img, **p: gaussian_noise(img, std=p['std']),
    'shot_noise': lambda img, **p: shot_noise(img, scale=p['scale']),
    'speckle_noise': lambda img, **p: speckle_noise(img, std=p['std']),
    'salt_pepper': lambda img, **p: salt_pepper(img, amount=p['amount']),
    'fog': lambda img, **p: fog(img, intensity=p['intensity']),
    'frost': lambda img, **p: frost(img, intensity=p['intensity']),
    'snow': lambda img, **p: snow(img, intensity=p['intensity']),
    'rain': lambda img, **p: rain(img, intensity=p['intensity']),
    'spatter': lambda img, **p: spatter(img, intensity=p['intensity']),
    'jpeg_compression': lambda img, **p: jpeg_compression(img, quality=int(p['quality'])),
    'pixelate': lambda img, **p: pixelate(img, scale=p['scale']),
    'elastic_transform': lambda img, **p: elastic_transform(img, alpha=p['alpha']),
    'rotate': lambda img, **p: rotate(img, degrees=p['degrees']),
    'shear': lambda img, **p: shear(img, shear_x_deg=p['degrees']),
    'perspective_transform': lambda img, **p: perspective_transform(img, magnitude=p['magnitude']),
    'affine': lambda img, **p: affine(img, rotate_deg=p['degrees']),
    'brightness': lambda img, **p: adjust_brightness(img, factor=p['factor']),
    'brightness_up': lambda img, **p: adjust_brightness(img, factor=p['factor']),
    'contrast': lambda img, **p: adjust_contrast(img, factor=p['factor']),
    'contrast_up': lambda img, **p: adjust_contrast(img, factor=p['factor']),
    'saturation': lambda img, **p: adjust_saturation(img, factor=p['factor']),
    'saturation_up': lambda img, **p: adjust_saturation(img, factor=p['factor']),
    'hue_shift': lambda img, **p: hue_shift(img, degrees=p['degrees']),
    'gamma': lambda img, **p: adjust_gamma(img, gamma=p['gamma']),
    'gamma_up': lambda img, **p: adjust_gamma(img, gamma=p['gamma']),
    'color_jitter': lambda img, **p: color_jitter(img, brightness=p['brightness'], contrast=p['contrast'],
                                                  saturation=p['saturation'], hue=p['hue']),
    'random_occlusion': lambda img, **p: random_occlusion(img, ratio=p['ratio']),
    'grid_mask': lambda img, **p: grid_mask(img, ratio=p['ratio']),
    'center_occlusion': lambda img, **p: center_occlusion(img, ratio=p['ratio']),
    'downsample': lambda img, **p: downsample(img, scale=p['scale']),
    'upsample': lambda img, **p: upsample(img, scale=p['scale']),
    'posterize': lambda img, **p: posterize(img, bits=int(p['bits'])),
    'solarize': lambda img, **p: solarize(img, threshold=int(p['threshold'])),
    'sharpen': lambda img, **p: sharpen(img, factor=p['factor']),
    'text_overlay': lambda img, **p: text_overlay(img, font_size=int(p['font_size'])),
    'watermark': lambda img, **p: watermark(img, font_size=int(p['font_size'])),
    'add_border': lambda img, **p: add_border(img, border_size=int(p['border_size'])),
    # Binary augmentations
    'flip_h': lambda img, **p: flip_horizontal(img),
    'flip_v': lambda img, **p: flip_vertical(img),
    'grayscale': lambda img, **p: grayscale_with_color_hint(img),
    'invert': lambda img, **p: invert(img),
    'channel_swap': lambda img, **p: channel_swap(img),
    'equalize': lambda img, **p: equalize(img),
    'autocontrast': lambda img, **p: autocontrast(img),
}


def apply_augmentation(img, aug_name, severity=3):
    """Apply a named augmentation at a given severity level."""
    if aug_name in BINARY_AUGMENTATIONS or aug_name in ('flip_h', 'flip_v', 'grayscale'):
        return AUG_FUNCTIONS[aug_name](img)

    params = get_aug_params(aug_name, severity)
    params.pop('severity', None)
    return AUG_FUNCTIONS[aug_name](img, **params)


def list_augmentations():
    """Print all available augmentations."""
    print("=" * 60)
    print("Severity-based augmentations (use --severity 1-5):")
    print("=" * 60)
    severity_augs = [a for a in PARAM_NAMES if a not in BINARY_AUGMENTATIONS]
    for aug in severity_augs:
        param = PARAM_NAMES[aug]
        values = SEVERITY_PARAMS[aug]
        print(f"  {aug:<25} param={param:<12} sev1-5={values}")

    print()
    print("=" * 60)
    print("Binary augmentations (no severity):")
    print("=" * 60)
    for aug in sorted(BINARY_AUGMENTATIONS):
        print(f"  {aug}")


def main():
    parser = argparse.ArgumentParser(description="Demo for aug.py augmentation library")
    parser.add_argument("--image", type=str, help="Path to input image")
    parser.add_argument("--aug", type=str, default="gaussian_blur",
                        help="Augmentation name (e.g., gaussian_blur, fog, flip_h)")
    parser.add_argument("--severity", type=int, default=3, choices=[1, 2, 3, 4, 5],
                        help="Severity level 1-5 (ignored for binary augmentations)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output image path (default: <input>_<aug>_sev<severity>.png)")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory (used with --all)")
    parser.add_argument("--all", action="store_true",
                        help="Apply all augmentations and save to --output_dir")
    parser.add_argument("--list", action="store_true", help="List all available augmentations")
    args = parser.parse_args()

    if args.list:
        list_augmentations()
        return

    if not args.image:
        parser.error("--image is required (unless using --list)")

    img = Image.open(args.image).convert("RGB")
    print(f"Loaded image: {args.image} ({img.size[0]}x{img.size[1]})")

    if args.all:
        output_dir = Path(args.output_dir or "augmented_samples")
        output_dir.mkdir(parents=True, exist_ok=True)

        # Severity-based
        severity_augs = [a for a in PARAM_NAMES if a not in BINARY_AUGMENTATIONS]
        for aug_name in severity_augs:
            result = apply_augmentation(img, aug_name, args.severity)
            out_path = output_dir / f"{aug_name}_sev{args.severity}.png"
            result.save(out_path)
            print(f"  Saved: {out_path}")

        # Binary
        for aug_name in sorted(BINARY_AUGMENTATIONS):
            fn_name = aug_name  # flip_h, flip_v, etc.
            result = AUG_FUNCTIONS[fn_name](img)
            out_path = output_dir / f"{fn_name}.png"
            result.save(out_path)
            print(f"  Saved: {out_path}")

        print(f"\nAll augmentations saved to {output_dir}/")
    else:
        result = apply_augmentation(img, args.aug, args.severity)
        if args.output:
            out_path = args.output
        else:
            stem = Path(args.image).stem
            if args.aug in BINARY_AUGMENTATIONS or args.aug in ('flip_h', 'flip_v', 'grayscale'):
                out_path = f"{stem}_{args.aug}.png"
            else:
                out_path = f"{stem}_{args.aug}_sev{args.severity}.png"

        result.save(out_path)
        print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
