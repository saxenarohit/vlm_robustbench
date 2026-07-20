"""
Shared utilities for VLM inference scripts.

Supports multiple VLM benchmarks through flexible field mapping:
- MMMU Pro (default): question, options, answer, subject, image/image_1..N
- MMBench: question, hint, A/B/C/D options, answer, category, image
- DocVQA: question, answers, image
- ChartQA: query, label, image
- TextVQA: question, answers, image
- AI2D: question, answerTexts, image
- OCRBench: question, answer, image
- And more via custom field mapping
"""
import os
import re
import ast
import json
from typing import Callable, Dict, Any, List, Optional
from dataclasses import dataclass, field
from PIL import Image

import aug


@dataclass
class DatasetConfig:
    """Configuration for dataset field mapping.

    This allows the inference scripts to work with any VLM benchmark
    by specifying which fields contain the question, images, options, etc.
    """
    # Required fields
    question_field: str = "question"
    image_field: str = "image"  # Single image field OR prefix for image_1, image_2, etc.
    answer_field: str = "answer"  # Ground truth field

    # Optional fields
    options_field: Optional[str] = "options"  # For multiple choice (None for open-ended)
    category_field: Optional[str] = "subject"  # For grouping results (subject, category, etc.)

    # Image handling
    multi_image: bool = False  # If True, look for image_1, image_2, etc.
    image_in_question: bool = False  # If True, question contains <image N> tokens

    # Answer format
    answer_is_list: bool = False  # If True, answer field contains list of valid answers

    # Task type for evaluation
    task_type: str = "multiple_choice"  # multiple_choice, open_ended, exact_match

    # Default split (some datasets use 'dev' instead of 'test' for evaluation)
    default_split: str = "test"

    # Default variant/config name for HuggingFace datasets that require it
    default_variant: Optional[str] = None


# Predefined configs for common benchmarks
DATASET_CONFIGS = {
    # MMMU Pro variants
    "mmmu_vision": DatasetConfig(
        question_field="question",
        image_field="image",
        answer_field="answer",
        options_field="options",  # Vision variant DOES have options field
        category_field="subject",
        multi_image=False,
        image_in_question=False,
        task_type="multiple_choice",
    ),
    "mmmu_standard": DatasetConfig(
        question_field="question",
        image_field="image",
        answer_field="answer",
        options_field="options",
        category_field="subject",
        multi_image=True,
        image_in_question=True,
        task_type="multiple_choice",
    ),
    # MMMU Pro - full benchmark config with default variant
    "mmmu_pro": DatasetConfig(
        question_field="question",
        image_field="image",
        answer_field="answer",
        options_field="options",
        category_field="subject",
        multi_image=True,
        image_in_question=True,
        task_type="multiple_choice",
        default_variant="standard (10 options)",  # Default to 10-option variant
    ),
    # Document understanding
    "docvqa": DatasetConfig(
        question_field="question",
        image_field="image",
        answer_field="answers",
        options_field=None,
        category_field=None,
        answer_is_list=True,
        task_type="open_ended",
    ),
    "chartqa": DatasetConfig(
        question_field="query",
        image_field="image",
        answer_field="label",
        options_field=None,
        category_field=None,
        task_type="exact_match",
    ),
    "textvqa": DatasetConfig(
        question_field="question",
        image_field="image",
        answer_field="answers",
        options_field=None,
        category_field=None,
        answer_is_list=True,
        task_type="open_ended",
    ),
    "ai2d": DatasetConfig(
        question_field="question",
        image_field="image",
        answer_field="answer",
        options_field="answerTexts",
        category_field=None,
        task_type="multiple_choice",
    ),
    "ocrbench": DatasetConfig(
        question_field="question",
        image_field="image",
        answer_field="answer",
        options_field=None,
        category_field="category",
        task_type="exact_match",
    ),
    "mathvista": DatasetConfig(
        question_field="question",
        image_field="image",
        answer_field="answer",
        options_field="choices",
        category_field="category",
        task_type="multiple_choice",
    ),
    # MMBench - options in separate A/B/C/D fields, has hint field
    # Note: test split has no answers, use dev split for evaluation
    # Requires variant: 'en', 'cn', or 'cc' (English, Chinese, Chinese-Cloze)
    "mmbench": DatasetConfig(
        question_field="question",
        image_field="image",
        answer_field="answer",
        options_field="ABCD",  # Special marker for A/B/C/D separate fields
        category_field="category",
        task_type="multiple_choice",
        default_split="dev",  # dev has answers, test requires server submission
        default_variant="en",  # English version by default
    ),
    # Generic configs
    "vqa": DatasetConfig(
        question_field="question",
        image_field="image",
        answer_field="answer",
        options_field=None,
        task_type="open_ended",
    ),
    "mcq": DatasetConfig(
        question_field="question",
        image_field="image",
        answer_field="answer",
        options_field="options",
        task_type="multiple_choice",
    ),
}


def get_dataset_config(config_name: str = None, **overrides) -> DatasetConfig:
    """Get a dataset config by name or create custom one with overrides.

    Args:
        config_name: Name of predefined config (e.g., 'docvqa', 'mmmu_vision')
        **overrides: Field overrides (e.g., question_field='query')

    Returns:
        DatasetConfig instance
    """
    if config_name and config_name in DATASET_CONFIGS:
        config = DATASET_CONFIGS[config_name]
        # Apply overrides
        if overrides:
            config_dict = {
                'question_field': config.question_field,
                'image_field': config.image_field,
                'answer_field': config.answer_field,
                'options_field': config.options_field,
                'category_field': config.category_field,
                'multi_image': config.multi_image,
                'image_in_question': config.image_in_question,
                'answer_is_list': config.answer_is_list,
                'task_type': config.task_type,
                'default_split': config.default_split,
            }
            config_dict.update(overrides)
            return DatasetConfig(**config_dict)
        return config
    elif overrides:
        return DatasetConfig(**overrides)
    else:
        # Default to MMMU vision config
        return DATASET_CONFIGS["mmmu_vision"]


def replace_images_tokens(input_string):
    """Replace image tokens with [image] placeholder and return order."""
    image_order = [int(num) for num in re.findall(r"<image\s+(\d+)>", input_string)]
    input_string = re.sub(r"<image\s+\d+>", "[image]", input_string)
    return input_string, image_order


def parse_options(options):
    """Parse multiple choice options into formatted string."""
    if isinstance(options, str):
        try:
            options = ast.literal_eval(options)
        except (ValueError, SyntaxError):
            options = [options]
    option_letters = [chr(ord("A") + i) for i in range(len(options))]
    choices_str = "\n".join([f"{option_letter}. {option}" for option_letter, option in zip(option_letters, options)])
    return choices_str


def extract_images(data: Dict, config: DatasetConfig) -> List[Image.Image]:
    """Extract images from dataset sample based on config."""
    images = []

    if config.multi_image and config.image_in_question:
        # MMMU standard format: look for image_1, image_2, etc. based on question tokens
        question = data.get(config.question_field, "")
        image_order = [int(num) for num in re.findall(r"<image\s+(\d+)>", question)]
        for idx in image_order:
            img_key = f"{config.image_field}_{idx}"
            if img_key in data and data[img_key] is not None:
                images.append(data[img_key])
    elif config.multi_image:
        # Look for image_1, image_2, etc.
        idx = 1
        while f"{config.image_field}_{idx}" in data:
            img = data[f"{config.image_field}_{idx}"]
            if img is not None:
                images.append(img)
            idx += 1
    else:
        # Single image field
        if config.image_field in data and data[config.image_field] is not None:
            images.append(data[config.image_field])

    return images


def construct_prompt_generic(data: Dict, config: DatasetConfig, prompt_suffix: str = "") -> str:
    """Construct prompt from dataset sample using config."""
    question = data.get(config.question_field, "")

    # Handle image tokens in question
    if config.image_in_question:
        question = re.sub(r"<image\s+\d+>", "[image]", question)

    # Handle MMBench hint field
    hint = data.get("hint", "")
    if hint and str(hint).lower() not in ("nan", "none", ""):
        question = f"{hint}\n{question}"

    # Add options if present
    if config.options_field:
        if config.options_field == "ABCD":
            # MMBench format: options in separate A/B/C/D fields
            options_list = []
            for opt_key in ["A", "B", "C", "D"]:
                opt_val = data.get(opt_key, "")
                if opt_val and str(opt_val).lower() not in ("nan", "none", ""):
                    options_list.append(f"{opt_key}. {opt_val}")
            if options_list:
                options_str = "\n".join(options_list)
                question = f"{question}\n{options_str}"
        elif config.options_field in data:
            options = data[config.options_field]
            options_str = parse_options(options)
            question = f"{question}\n{options_str}"

    # Add prompt suffix
    if prompt_suffix:
        question = f"{question}\n{prompt_suffix}"

    return question


def process_prompt_generic(data: Dict, config: DatasetConfig, prompt_suffix: str = "") -> tuple:
    """Process dataset sample into prompt and images using config.

    Args:
        data: Dataset sample dict
        config: DatasetConfig instance
        prompt_suffix: Additional prompt text (e.g., "Answer: ")

    Returns:
        Tuple of (prompt_string, list_of_images)
    """
    prompt = construct_prompt_generic(data, config, prompt_suffix)
    images = extract_images(data, config)
    return (prompt, images)


# Legacy functions for backward compatibility with MMMU Pro
def construct_prompt(doc, prompt_suffix):
    """Construct prompt from document (MMMU Pro format)."""
    question = doc["question"]
    parsed_options = parse_options(doc["options"])
    question = f"{question}\n{parsed_options}\n{prompt_suffix}"
    return question


def mmmu_doc_to_text(doc, prompt_suffix):
    """Convert MMMU document to text with image placeholders."""
    question = construct_prompt(doc, prompt_suffix)
    return replace_images_tokens(question)


def origin_mmmu_doc_to_visual(doc, image_order):
    """Extract images from original MMMU format."""
    visual = []
    for idx in image_order:
        visual.append(doc[f"image_{idx}"])
    return visual


def vision_mmmu_doc_to_visual(doc):
    """Extract images from vision MMMU format."""
    return [doc["image"]]


def process_prompt(data, dataset_variant, prompt_config):
    """Process dataset sample into prompt and images.

    This is the legacy function for MMMU Pro compatibility.
    For new benchmarks, use process_prompt_generic() with DatasetConfig.
    """
    if "standard (10 options)" in dataset_variant or "standard (4 options)" in dataset_variant:
        prompt, image_order = mmmu_doc_to_text(data, prompt_config.get('standard', ''))
        images = origin_mmmu_doc_to_visual(data, image_order)
    elif "vision" in dataset_variant:
        # Vision variant: the question is IN the image, but options are in text
        # Build prompt with options so model knows the choices
        options = data.get("options")
        if options:
            parsed_options = parse_options(options)
            prompt = f"{parsed_options}\n{prompt_config.get('vision', '')}"
        else:
            prompt = prompt_config.get("vision", "")
        images = vision_mmmu_doc_to_visual(data)
    else:
        raise ValueError(f"Unknown dataset variant: {dataset_variant}")
    return (prompt, images)


def parse_aug_params(params_str: str, severity: int = None) -> Dict[str, Any]:
    """Parse augmentation parameters from JSON string.

    If severity is provided (1-5), it's added to the params dict.
    The severity will be auto-expanded to actual parameter values in make_augmenter().
    """
    try:
        params = json.loads(params_str) if params_str else {}
    except json.JSONDecodeError as e:
        raise ValueError(f"--aug_params must be valid JSON: {e}")

    # Add severity if provided via CLI arg (takes precedence over aug_params)
    if severity is not None:
        params['severity'] = severity

    return params


def add_augmentation_args(parser):
    """Add augmentation-related arguments to an argument parser."""
    parser.add_argument("--aug", type=str, default="none",
                        help=f"Augmentation to apply. Options: {AVAILABLE_AUGMENTATIONS}")
    parser.add_argument("--aug_params", type=str, default="{}",
                        help='JSON dict of params (e.g. --aug_params \'{"degrees":15}\')')
    parser.add_argument("--severity", type=int, default=None, choices=[1, 2, 3, 4, 5],
                        help="Severity level 1-5 (auto-expands to params for non-binary augs)")
    parser.add_argument("--aug_seed", type=int, default=1234,
                        help="Base seed for deterministic per-sample augmentation")


def normalize_transform_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """Convert parameters like fillcolor from list to tuple format if needed."""
    result = params.copy()
    if "fillcolor" in result and isinstance(result["fillcolor"], list):
        result["fillcolor"] = tuple(result["fillcolor"])
    return result


def norm_fillcolor(im, fc):
    """Normalize fillcolor for PIL based on image mode."""
    if fc is None:
        return None
    if isinstance(fc, list):
        fc = tuple(fc)
    if im.mode == "RGBA":
        if isinstance(fc, tuple) and len(fc) == 3:
            return fc + (255,)
        return fc
    if im.mode == "RGB":
        return fc
    if im.mode in ("L", "I", "F", "1"):
        if isinstance(fc, tuple):
            return int(fc[0])
        return int(fc)
    return fc


def make_augmenter(aug_name: str, aug_params: Dict[str, Any], base_seed: int) -> Callable[[List[Image.Image], int], List[Image.Image]]:
    """
    Create augmentation function.
    Returns a function(images, sample_idx) -> augmented_images

    If aug_params contains 'severity' (1-5), it auto-expands to actual parameter values
    using aug.get_aug_params(). Binary augmentations ignore severity.
    """
    if aug_name == "none":
        return lambda images, sample_idx: images

    # Special case: no image at all (text-only baseline)
    if aug_name == "no_image":
        return lambda images, sample_idx: []

    # Auto-expand severity to actual parameters if provided
    if 'severity' in aug_params:
        severity = aug_params['severity']
        try:
            # Get params for this severity level (handles binary augs automatically)
            expanded_params = aug.get_aug_params(aug_name, severity)
            # Merge: expanded params as base, then override with any explicit params
            merged_params = {**expanded_params, **{k: v for k, v in aug_params.items() if k != 'severity'}}
            # Keep severity in merged_params for output path
            merged_params['severity'] = severity
            aug_params = merged_params
        except ValueError:
            # aug_name not in severity mapping (shouldn't happen if using AVAILABLE_AUGMENTATIONS)
            pass

    # Map augmentation names to functions
    aug_map = {
        "flip_h": lambda im, seed, p: aug.flip_horizontal(im),
        "flip_v": lambda im, seed, p: aug.flip_vertical(im),
        "rotate": lambda im, seed, p: aug.rotate(im, degrees=p.get("degrees", 5.0),
                                                   fillcolor=norm_fillcolor(im, p.get("fillcolor", (255,255,255))),
                                                   expand=p.get("expand", True)),
        "shear": lambda im, seed, p: aug.shear(im, shear_x_deg=p.get("shear_x_deg", 5.0),
                                                 shear_y_deg=p.get("shear_y_deg", 0.0),
                                                 fillcolor=norm_fillcolor(im, p.get("fillcolor", (255,255,255)))),
        "affine": lambda im, seed, p: aug.affine(im, rotate_deg=p.get("rotate_deg", 0.0),
                                                   shear_deg=tuple(p.get("shear_deg", (0.0, 0.0))),
                                                   scale=tuple(p.get("scale", (1.0, 1.0))),
                                                   translate=tuple(p.get("translate", (0.0, 0.0))),
                                                   fillcolor=norm_fillcolor(im, p.get("fillcolor", (255,255,255)))),
        "brightness": lambda im, seed, p: aug.adjust_brightness(im, factor=p.get("factor", 0.8)),
        "brightness_up": lambda im, seed, p: aug.adjust_brightness(im, factor=p.get("factor", 1.2)),
        "contrast": lambda im, seed, p: aug.adjust_contrast(im, factor=p.get("factor", 0.8)),
        "contrast_up": lambda im, seed, p: aug.adjust_contrast(im, factor=p.get("factor", 1.2)),
        "saturation": lambda im, seed, p: aug.adjust_saturation(im, factor=p.get("factor", 0.8)),
        "saturation_up": lambda im, seed, p: aug.adjust_saturation(im, factor=p.get("factor", 1.2)),
        "hue": lambda im, seed, p: aug.hue_shift(im, degrees=p.get("degrees", 8.0)),
        "gamma": lambda im, seed, p: aug.adjust_gamma(im, gamma=p.get("gamma", 0.8), gain=p.get("gain", 1.0)),
        "gamma_up": lambda im, seed, p: aug.adjust_gamma(im, gamma=p.get("gamma", 1.2), gain=p.get("gain", 1.0)),
        "jitter": lambda im, seed, p: aug.color_jitter(im, brightness=p.get("brightness", 0.2),
                                                        contrast=p.get("contrast", 0.2),
                                                        saturation=p.get("saturation", 0.2),
                                                        hue=p.get("hue", 6.0), seed=seed),
        "gaussian_noise": lambda im, seed, p: aug.add_gaussian_noise(im, mean=p.get("mean", 0.0),
                                                                       std=p.get("std", 0.03),
                                                                       per_channel=p.get("per_channel", True),
                                                                       seed=seed),
        "salt_pepper": lambda im, seed, p: aug.add_salt_pepper_noise(im, amount=p.get("amount", 0.02),
                                                                       s_vs_p=p.get("s_vs_p", 0.5),
                                                                       seed=seed),
        "gaussian_blur": lambda im, seed, p: aug.gaussian_blur(im, radius=p.get("radius", 1.5)),
        "motion_blur": lambda im, seed, p: aug.motion_blur(im, ksize=p.get("ksize", 9),
                                                            angle_deg=p.get("angle_deg", 0.0)),
        "defocus_blur": lambda im, seed, p: aug.defocus_blur(im, radius=p.get("radius", 3.0),
                                                              alias_blur=p.get("alias_blur", 0.5)),
        "zoom_blur": lambda im, seed, p: aug.zoom_blur(im, factor=p.get("factor", 0.05), seed=seed),
        "glass_blur": lambda im, seed, p: aug.glass_blur(im, sigma=p.get("sigma", 0.7),
                                                          max_delta=p.get("max_delta", 2),
                                                          iterations=p.get("iterations", 2), seed=seed),
        "fog": lambda im, seed, p: aug.fog(im, intensity=p.get("intensity", 0.5), seed=seed),
        "frost": lambda im, seed, p: aug.frost(im, intensity=p.get("intensity", 0.5), seed=seed),
        "snow": lambda im, seed, p: aug.snow(im, intensity=p.get("intensity", 0.3), seed=seed),
        "rain": lambda im, seed, p: aug.rain(im, intensity=p.get("intensity", 0.3),
                                              angle=p.get("angle", 10.0), seed=seed),
        "spatter": lambda im, seed, p: aug.spatter(im, intensity=p.get("intensity", 0.3), seed=seed),
        "jpeg_compression": lambda im, seed, p: aug.jpeg_compression(im, quality=p.get("quality", 50)),
        "pixelate": lambda im, seed, p: aug.pixelate(im, scale=p.get("scale", 0.5)),
        "elastic_transform": lambda im, seed, p: aug.elastic_transform(im, alpha=p.get("alpha", 50.0),
                                                                         sigma=p.get("sigma", 5.0), seed=seed),
        "shot_noise": lambda im, seed, p: aug.shot_noise(im, scale=p.get("scale", 10.0), seed=seed),
        "speckle_noise": lambda im, seed, p: aug.speckle_noise(im, std=p.get("std", 0.15), seed=seed),
        "random_occlusion": lambda im, seed, p: aug.random_occlusion(im, area_ratio=p.get("area_ratio", 0.1),
                                                                       fill_color=p.get("fill_color", (128,128,128)),
                                                                       seed=seed),
        "grid_mask": lambda im, seed, p: aug.grid_mask(im, ratio=p.get("ratio", 0.2),
                                                        grid_size=p.get("grid_size", 32),
                                                        fill_color=tuple(p.get("fill_color", (128,128,128))),
                                                        seed=seed),
        "center_occlusion": lambda im, seed, p: aug.center_occlusion(im, ratio=p.get("ratio", 0.3),
                                                                       fill_color=tuple(p.get("fill_color", (128,128,128)))),
        "text_overlay": lambda im, seed, p: aug.text_overlay(im, text=p.get("text", "SAMPLE"),
                                                               position=p.get("position", "random"),
                                                               font_size=p.get("font_size", 24),
                                                               color=tuple(p.get("color", (255,0,0))),
                                                               opacity=p.get("opacity", 0.7), seed=seed),
        "watermark": lambda im, seed, p: aug.watermark(im, text=p.get("text", "WATERMARK"),
                                                         opacity=p.get("opacity", 0.3),
                                                         angle=p.get("angle", -45),
                                                         font_size=p.get("font_size", 36),
                                                         spacing=p.get("spacing", 50), seed=seed),
        "add_border": lambda im, seed, p: aug.add_border(im, border_size=p.get("border_size", 20),
                                                          color=tuple(p.get("color", (0,0,0)))),
        "invert": lambda im, seed, p: aug.invert(im),
        "channel_swap": lambda im, seed, p: aug.channel_swap(im, order=tuple(p.get("order", (2,1,0)))),
        "grayscale": lambda im, seed, p: aug.grayscale_with_color_hint(im, color_ratio=p.get("color_ratio", 0.0)),
        "downsample": lambda im, seed, p: aug.downsample(im, scale=p.get("scale", 0.5)),
        "upsample": lambda im, seed, p: aug.upsample(im, scale=p.get("scale", 2.0)),
        "sharpen": lambda im, seed, p: aug.sharpen(im, factor=p.get("factor", 2.0)),
        "posterize": lambda im, seed, p: aug.posterize(im, bits=p.get("bits", 4)),
        "solarize": lambda im, seed, p: aug.solarize(im, threshold=p.get("threshold", 128)),
        "equalize": lambda im, seed, p: aug.equalize(im),
        "autocontrast": lambda im, seed, p: aug.autocontrast(im, cutoff=p.get("cutoff", 0)),
        "perspective": lambda im, seed, p: aug.perspective_transform(im, magnitude=p.get("magnitude", 0.1),
                                                                       direction=p.get("direction", "random"),
                                                                       seed=seed),
        "perspective_transform": lambda im, seed, p: aug.perspective_transform(im, magnitude=p.get("magnitude", 0.1),
                                                                               direction=p.get("direction", "random"),
                                                                               seed=seed),
        # Aliases
        "hue_shift": lambda im, seed, p: aug.hue_shift(im, degrees=p.get("degrees", 8.0)),
        "color_jitter": lambda im, seed, p: aug.color_jitter(im, brightness=p.get("brightness", 0.2),
                                                              contrast=p.get("contrast", 0.2),
                                                              saturation=p.get("saturation", 0.2),
                                                              hue=p.get("hue", 6.0), seed=seed),
    }

    if aug_name not in aug_map:
        raise ValueError(f"Unknown augmentation '{aug_name}'. Available: {list(aug_map.keys())}")

    aug_fn = aug_map[aug_name]
    params = normalize_transform_params(aug_params)

    def apply(images: List[Image.Image], sample_idx: int) -> List[Image.Image]:
        seed = (base_seed * 1000003 + sample_idx) & 0xFFFFFFFF
        out = []
        for im in images:
            if not isinstance(im, Image.Image):
                im = Image.fromarray(im)
            out.append(aug_fn(im, seed, params))
        return out

    return apply


def setup_output_path(args) -> str:
    """Setup output path based on arguments.

    Structure: output_dir/{model_name}/{dataset_name}/{variant}_{mode}_{aug}_sev{N}.jsonl
    With thinking: output_dir/thinking/{model_name}/{dataset_name}/...
    """
    dataset_name = args.dataset_repo_id.split("/")[-1]
    model_name = args.model.split("/")[-1]

    if hasattr(args, 'dataset_variant'):
        if args.dataset_variant.startswith("standard"):
            variant = "standard"
        else:
            variant = args.dataset_variant
    else:
        variant = "default"

    mode = getattr(args, 'mode', 'direct')
    aug_name = getattr(args, 'aug', 'none')
    output_dir = getattr(args, 'output_dir', './output')

    # Resolve relative paths to project root (parent of code/)
    if not os.path.isabs(output_dir):
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        output_dir = os.path.join(project_root, output_dir.lstrip('./'))

    # Extract severity from aug_params if present
    aug_params_str = getattr(args, 'aug_params', '{}')
    try:
        aug_params = parse_aug_params(aug_params_str) if isinstance(aug_params_str, str) else aug_params_str
        severity = aug_params.get('severity', None)
    except:
        severity = None

    # Build filename
    if severity is not None:
        filename = f"{variant}_{mode}_{aug_name}_sev{severity}.jsonl"
    else:
        filename = f"{variant}_{mode}_{aug_name}.jsonl"

    # Structure: output_dir/{model_name}/{dataset_name}/{filename}
    output_path = os.path.join(output_dir, model_name, dataset_name, filename)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    return output_path


def save_results(results: List[Dict], output_path: str):
    """Save results to JSONL file."""
    with open(output_path, "w", encoding="utf-8") as f:
        for result in results:
            str_result = json.dumps(result, ensure_ascii=False)
            f.write(str_result + "\n")


# =============================================================================
# CLI argument helpers for multi-dataset support
# =============================================================================

def add_dataset_args(parser):
    """Add dataset-related arguments to an argument parser.

    Usage in inference scripts:
        from infer_utils import add_dataset_args, get_dataset_config_from_args
        add_dataset_args(parser)
        ...
        dataset_config = get_dataset_config_from_args(args)
    """
    parser.add_argument("--dataset_repo_id", type=str, default="MMMU/MMMU_Pro",
                        help="HuggingFace dataset repository ID")
    parser.add_argument("--dataset_variant", type=str, default=None,
                        help="Dataset variant/config name (e.g., 'vision', 'standard (10 options)')")
    parser.add_argument("--dataset_split", type=str, default="test",
                        help="Dataset split to use")
    parser.add_argument("--dataset_config", type=str, default=None,
                        choices=list(DATASET_CONFIGS.keys()),
                        help=f"Predefined dataset config: {list(DATASET_CONFIGS.keys())}")
    parser.add_argument("--question_field", type=str, default=None,
                        help="Field name for question/prompt text")
    parser.add_argument("--image_field", type=str, default=None,
                        help="Field name for image(s)")
    parser.add_argument("--answer_field", type=str, default=None,
                        help="Field name for ground truth answer")
    parser.add_argument("--options_field", type=str, default=None,
                        help="Field name for multiple choice options (if applicable)")
    parser.add_argument("--category_field", type=str, default=None,
                        help="Field name for category/subject grouping")
    parser.add_argument("--multi_image", action="store_true",
                        help="Look for image_1, image_2, etc. instead of single image field")


def get_dataset_config_from_args(args):
    """Build DatasetConfig from command line arguments.

    Returns None if using legacy MMMU Pro mode (for backward compatibility).
    Also updates args.dataset_split to use config's default_split if not explicitly set.
    """
    # Check if using MMMU Pro legacy mode
    if args.dataset_repo_id == "MMMU/MMMU_Pro" and args.dataset_config is None:
        # Check if any custom field args were provided
        custom_fields = any([
            getattr(args, 'question_field', None),
            getattr(args, 'image_field', None),
            getattr(args, 'answer_field', None),
            getattr(args, 'options_field', None),
            getattr(args, 'category_field', None),
            getattr(args, 'multi_image', False)
        ])
        if not custom_fields:
            return None  # Use legacy MMMU Pro mode

    # Build config from preset + overrides
    overrides = {}
    if getattr(args, 'question_field', None):
        overrides['question_field'] = args.question_field
    if getattr(args, 'image_field', None):
        overrides['image_field'] = args.image_field
    if getattr(args, 'answer_field', None):
        overrides['answer_field'] = args.answer_field
    if getattr(args, 'options_field', None):
        overrides['options_field'] = args.options_field
    if getattr(args, 'category_field', None):
        overrides['category_field'] = args.category_field
    if getattr(args, 'multi_image', False):
        overrides['multi_image'] = True

    config = get_dataset_config(getattr(args, 'dataset_config', None), **overrides)

    # Use config's default_split if user didn't explicitly provide --dataset_split
    # (detect by checking if it's still the default "test" value)
    if hasattr(args, 'dataset_split') and args.dataset_split == "test":
        if config.default_split != "test":
            args.dataset_split = config.default_split
            print(f"Using default split '{config.default_split}' for this dataset config")

    # Use config's default_variant if user didn't provide --dataset_variant
    if hasattr(args, 'dataset_variant') and not args.dataset_variant:
        if config.default_variant:
            args.dataset_variant = config.default_variant
            print(f"Using default variant '{config.default_variant}' for this dataset config")

    return config


def load_dataset_with_args(args):
    """Load dataset based on command line arguments.

    Returns the dataset and prints info about it.
    """
    from datasets import load_dataset as hf_load_dataset

    split_str = args.dataset_split
    if getattr(args, 'debug', False):
        split_str += "[:100]"
    elif getattr(args, 'num_samples', None):
        split_str += f"[:{args.num_samples}]"

    load_kwargs = {"path": args.dataset_repo_id, "split": split_str}
    if args.dataset_variant:
        load_kwargs["name"] = args.dataset_variant

    dataset = hf_load_dataset(**load_kwargs)
    print(f"Dataset loaded. Total samples: {len(dataset)}")
    print(f"Dataset fields: {list(dataset[0].keys())}")

    return dataset


def get_prompt_suffix(args, dataset_config, prompts_path="prompts.yaml"):
    """Get the prompt suffix based on args and dataset config."""
    import yaml

    if getattr(args, 'prompt_suffix', None):
        return args.prompt_suffix

    # Load from prompts.yaml
    script_dir = os.path.dirname(os.path.abspath(prompts_path))
    if not os.path.isabs(prompts_path):
        prompts_path = os.path.join(script_dir, prompts_path)

    with open(prompts_path, "r") as f:
        prompt_config = yaml.safe_load(f)[args.mode]

    if dataset_config is not None:
        # Generic mode
        if dataset_config.options_field:
            return prompt_config.get("standard", "")
        else:
            return "Answer the question based on the image."
    else:
        # Legacy MMMU Pro mode
        return prompt_config.get("vision", "")


# List of all available augmentations
AVAILABLE_AUGMENTATIONS = [
    "none", "no_image",  # no_image = text-only baseline (no visual input)
    # Geometric
    "flip_h", "flip_v", "rotate", "shear", "affine", "perspective", "perspective_transform",
    # Color (hue_shift and color_jitter are aliases)
    "brightness", "brightness_up", "contrast", "contrast_up",
    "saturation", "saturation_up", "hue", "hue_shift",
    "gamma", "gamma_up", "jitter", "color_jitter",
    # Noise
    "gaussian_noise", "salt_pepper", "shot_noise", "speckle_noise",
    # Blur
    "gaussian_blur", "motion_blur", "defocus_blur", "zoom_blur", "glass_blur",
    # Weather
    "fog", "frost", "snow", "rain", "spatter",
    # Digital
    "jpeg_compression", "pixelate", "elastic_transform",
    # Occlusion
    "random_occlusion", "grid_mask", "center_occlusion",
    # VLM-specific
    "text_overlay", "watermark", "add_border", "invert", "channel_swap", "grayscale",
    # Quality
    "downsample", "upsample", "sharpen", "posterize", "solarize", "equalize", "autocontrast",
]


def apply_sampling(dataset, num_samples: int = None, sample_ratio: float = None,
                   stratified: bool = False, stratify_field: str = None,
                   seed: int = 42, debug: bool = False):
    """Apply sampling to a dataset.

    Args:
        dataset: HuggingFace dataset to sample from
        num_samples: Fixed number of samples to select
        sample_ratio: Ratio of samples to select (0-1), e.g., 0.25 for 25%
        stratified: If True, sample proportionally from each category
        stratify_field: Field name to use for stratification (e.g., 'subject', 'category')
        seed: Random seed for reproducibility
        debug: If True, take first 100 samples (overrides other options)

    Returns:
        Sampled dataset
    """
    import numpy as np
    from collections import defaultdict

    if debug:
        dataset = dataset.select(range(min(100, len(dataset))))
        print(f"Debug mode: using first 100 samples")
        return dataset

    if not sample_ratio and not num_samples:
        return dataset

    rng = np.random.default_rng(seed)

    # Determine target sample count
    if sample_ratio:
        target_n = int(len(dataset) * sample_ratio)
    else:
        target_n = num_samples
    target_n = min(target_n, len(dataset))

    if stratified and stratify_field:
        # Stratified sampling - preserve original distribution
        cat_indices = defaultdict(list)
        for idx, sample in enumerate(dataset):
            cat = sample.get(stratify_field, 'unknown')
            cat_indices[cat].append(idx)

        # Sample proportionally from each category
        selected_indices = []
        for cat, indices in cat_indices.items():
            # Proportional allocation
            cat_n = max(1, int(len(indices) / len(dataset) * target_n))
            cat_n = min(cat_n, len(indices))
            sampled = rng.choice(indices, size=cat_n, replace=False).tolist()
            selected_indices.extend(sampled)

        # Adjust if we're over/under target
        if len(selected_indices) > target_n:
            selected_indices = rng.choice(selected_indices, size=target_n, replace=False).tolist()

        selected_indices = sorted(selected_indices)
        dataset = dataset.select(selected_indices)
        print(f"Stratified sampling: {len(dataset)} samples from {len(cat_indices)} categories (seed={seed})")
    else:
        # Simple random sampling
        indices = rng.choice(len(dataset), size=target_n, replace=False).tolist()
        indices = sorted(indices)
        dataset = dataset.select(indices)
        print(f"Random sampling: {len(dataset)} samples (seed={seed})")

    return dataset


def add_sampling_args(parser):
    """Add common sampling arguments to an argument parser."""
    parser.add_argument("--num_samples", type=int, default=None,
                        help="Number of samples to process")
    parser.add_argument("--sample_ratio", type=float, default=None,
                        help="Ratio of samples to use (0-1), e.g., 0.25 for 25%")
    parser.add_argument("--stratified", action="store_true",
                        help="Use stratified sampling by category field")
    parser.add_argument("--sample_seed", type=int, default=42,
                        help="Random seed for sampling")
    parser.add_argument("--debug", action="store_true",
                        help="Run on first 100 samples only")
