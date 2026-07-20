"""
Inference script for InternVL3 family models.
Supports: InternVL3-8B-Instruct, InternVL3-14B-Instruct, InternVL3-38B-Instruct
"""
import os

import json
import yaml
import argparse
import torch
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode
from typing import Callable, Dict, Any, List
from PIL import Image
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModel

import aug
from infer_utils import (
    process_prompt,
    process_prompt_generic,
    make_augmenter,
    parse_aug_params,
    save_results,
    setup_output_path,
    add_dataset_args,
    get_dataset_config_from_args,
    add_sampling_args,
    apply_sampling,
    add_augmentation_args,
    AVAILABLE_AUGMENTATIONS
)

MAX_RETRY = 5

# InternVL3 specific constants
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(input_size=448):
    """Build transform for InternVL3 models."""
    return T.Compose([
        T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    """Find closest aspect ratio for dynamic resolution."""
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
    """Dynamic preprocessing for variable resolution."""
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    # Generate possible aspect ratios
    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1)
        for i in range(1, n + 1) for j in range(1, n + 1)
        if i * j <= max_num and i * j >= min_num
    )
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    # Find closest ratio
    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size
    )

    # Calculate target dimensions
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    # Resize and split
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size
        )
        split_img = resized_img.crop(box)
        processed_images.append(split_img)

    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)

    return processed_images


def load_image(image, input_size=448, max_num=12):
    """Load and preprocess image for InternVL3."""
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)
    image = image.convert('RGB')

    transform = build_transform(input_size=input_size)
    images = dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num)
    pixel_values = [transform(img) for img in images]
    pixel_values = torch.stack(pixel_values)
    return pixel_values


def run_inference(dataset, model, tokenizer, augmenter, prompt_config, args, dataset_config=None):
    """Run inference on dataset using InternVL3 model."""
    results = []
    generation_config = dict(max_new_tokens=2048, do_sample=False)
    use_generic = dataset_config is not None

    for idx, data in enumerate(tqdm(dataset, desc="Processing")):
        # Get prompt and images
        if use_generic:
            # Generic mode: prompt_config is a string suffix
            prompt, images = process_prompt_generic(data, dataset_config, prompt_config)
        else:
            # Legacy MMMU Pro mode: prompt_config is a dict with vision/standard keys
            prompt, images = process_prompt(data, dataset.info.config_name, prompt_config)

        images = augmenter(images, idx)

        # Process images
        pixel_values_list = []
        for img in images:
            pv = load_image(img, max_num=12).to(torch.bfloat16).cuda()
            pixel_values_list.append(pv)

        # Concatenate pixel values if multiple images
        if len(pixel_values_list) > 0:
            pixel_values = torch.cat(pixel_values_list, dim=0)
        else:
            pixel_values = None

        # Construct question with image tokens
        num_patches = pixel_values.shape[0] if pixel_values is not None else 0
        image_tokens = '<image>\n' * len(images)
        question = f"{image_tokens}{prompt}"

        # Generate response
        retry_count = 0
        generated_text = ""

        while not generated_text and retry_count < MAX_RETRY:
            try:
                response = model.chat(
                    tokenizer,
                    pixel_values,
                    question,
                    generation_config
                )
                generated_text = response
                print(f"[{idx}] {generated_text[:100]}...")

                if not generated_text:
                    retry_count += 1
                    print(f"Retry {retry_count}/{MAX_RETRY} due to empty output.")

            except Exception as e:
                retry_count += 1
                print(f"Retry {retry_count}/{MAX_RETRY} due to error: {str(e)}")

        if not generated_text:
            print(f"Failed after {MAX_RETRY} retries.")

        # Build result
        result_sample = {"response": generated_text, **data}
        result_sample = {k: v for k, v in result_sample.items() if not k.startswith("image")}
        # Get param info from aug.py if available
        aug_params = parse_aug_params(args.aug_params)
        param_name = None
        if args.aug != "none":
            try:
                from aug import PARAM_NAMES, BINARY_AUGMENTATIONS
                if args.aug in PARAM_NAMES:
                    param_name = PARAM_NAMES[args.aug]
                elif args.aug in BINARY_AUGMENTATIONS:
                    param_name = "binary"
            except ImportError:
                pass

        result_sample["augmentation"] = {
            "name": args.aug,
            "param_name": param_name,
            "params": aug_params,
            "seed": args.aug_seed,
            "sample_idx": idx,
        }
        results.append(result_sample)

    return results


def main():
    parser = argparse.ArgumentParser(description="InternVL3 Inference")
    parser.add_argument("--model", type=str, default="OpenGVLab/InternVL3-8B-Instruct",
                        choices=[
                            # InternVL3
                            "OpenGVLab/InternVL3-8B-Instruct",
                            "OpenGVLab/InternVL3-14B-Instruct",
                            "OpenGVLab/InternVL3-38B-Instruct",
                            # InternVL3.5
                            "OpenGVLab/InternVL3_5-4B-Instruct",
                            "OpenGVLab/InternVL3_5-8B-Instruct",
                            "OpenGVLab/InternVL3_5-14B-Instruct",
                            "OpenGVLab/InternVL3_5-38B-Instruct",
                        ])
    parser.add_argument("--mode", type=str, default="cot", choices=["direct", "cot"])

    # Dataset arguments
    add_dataset_args(parser)

    # Sampling arguments
    add_sampling_args(parser)

    # Augmentation arguments
    add_augmentation_args(parser)

    parser.add_argument("--output_dir", type=str, default="./output")
    parser.add_argument("--use_flash_attn", action="store_true", default=True)
    parser.add_argument("--prompt_suffix", type=str, default=None,
                        help="Custom prompt suffix")

    args = parser.parse_args()

    # Validate augmentation
    if args.aug not in AVAILABLE_AUGMENTATIONS:
        parser.error(f"Unknown augmentation '{args.aug}'")

    # Get dataset config
    dataset_config = get_dataset_config_from_args(args)
    use_generic = dataset_config is not None

    if use_generic:
        print(f"Using generic dataset config: {dataset_config}")
    else:
        print("Using legacy MMMU Pro mode")

    # Setup augmenter
    aug_params = parse_aug_params(args.aug_params, getattr(args, 'severity', None))
    augmenter = make_augmenter(args.aug, aug_params, args.aug_seed)

    # Load dataset
    print(f"Loading dataset {args.dataset_repo_id}...")
    split_str = args.dataset_split

    load_kwargs = {"path": args.dataset_repo_id, "split": split_str}
    if args.dataset_variant:
        load_kwargs["name"] = args.dataset_variant

    dataset = load_dataset(**load_kwargs)
    print(f"Dataset loaded. Total samples: {len(dataset)}")

    # Apply sampling
    stratify_field = None
    if dataset_config and dataset_config.category_field:
        stratify_field = dataset_config.category_field
    else:
        stratify_field = 'subject'  # Default for MMMU Pro

    dataset = apply_sampling(
        dataset,
        num_samples=args.num_samples,
        sample_ratio=args.sample_ratio,
        stratified=args.stratified,
        stratify_field=stratify_field,
        seed=args.sample_seed,
        debug=args.debug
    )

    print(f"Final dataset size: {len(dataset)}")
    print(f"Dataset fields: {list(dataset[0].keys())}")

    # Load model
    print(f"Loading model {args.model}...")
    model = AutoModel.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        use_flash_attn=args.use_flash_attn,
        trust_remote_code=True
    ).eval().cuda()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=True,
        use_fast=False
    )
    print(f"Model loaded.")

    # Determine prompt config
    script_dir = os.path.dirname(os.path.abspath(__file__))
    prompts_path = os.path.join(script_dir, "prompts.yaml")
    with open(prompts_path, "r") as f:
        prompts_yaml = yaml.safe_load(f)[args.mode]

    if args.prompt_suffix:
        # Custom suffix provided
        prompt_config = args.prompt_suffix
    elif use_generic:
        # Generic mode: use a single prompt suffix string
        if dataset_config.options_field:
            prompt_config = prompts_yaml.get("standard", "")
        else:
            prompt_config = "Answer the question based on the image."
    else:
        # Legacy MMMU Pro mode: use full dict with vision/standard keys
        prompt_config = prompts_yaml

    # Run inference
    print("Running inference...")
    results = run_inference(dataset, model, tokenizer, augmenter, prompt_config, args, dataset_config)

    # Save results
    output_path = setup_output_path(args)
    save_results(results, output_path)
    print(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()
