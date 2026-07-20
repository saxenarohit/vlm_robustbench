"""
Inference script for Gemma 3 family models.
Supports: gemma-3-12b-it, gemma-3-27b-it
"""
import os

import json
import yaml
import argparse
import torch
from typing import Dict, Any, List
from PIL import Image
from tqdm import tqdm
from datasets import load_dataset
from transformers import Gemma3ForConditionalGeneration, AutoProcessor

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

# Gemma 3 supported models
GEMMA3_MODELS = [
    "google/gemma-3-12b-it",
    "google/gemma-3-27b-it",
]


def prepare_messages(prompt: str, images: List[Image.Image]) -> List[Dict]:
    """Prepare messages in Gemma 3 format."""
    content = []

    # Add images first
    for img in images:
        content.append({"type": "image", "image": img})

    # Add text prompt
    content.append({"type": "text", "text": prompt})

    messages = [{"role": "user", "content": content}]
    return messages


def run_inference(dataset, model, processor, augmenter, prompt_config, args, dataset_config=None):
    """Run inference on dataset using Gemma 3 model."""
    results = []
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

        # Ensure images are PIL Images in RGB
        pil_images = []
        for img in images:
            if not isinstance(img, Image.Image):
                img = Image.fromarray(img)
            img = img.convert('RGB')
            pil_images.append(img)

        # Prepare messages
        messages = prepare_messages(prompt, pil_images)

        # Generate response
        retry_count = 0
        generated_text = ""

        while not generated_text and retry_count < MAX_RETRY:
            try:
                # Process inputs using chat template
                inputs = processor.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt"
                )
                inputs = {k: v.to(model.device) for k, v in inputs.items()}

                # Generate
                with torch.inference_mode():
                    generated_ids = model.generate(
                        **inputs,
                        max_new_tokens=2048,
                        do_sample=False,
                    )

                # Decode - remove input tokens
                generated_ids_trimmed = [
                    out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
                ]
                generated_text = processor.batch_decode(
                    generated_ids_trimmed,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False
                )[0]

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
    parser = argparse.ArgumentParser(description="Gemma 3 Inference")
    parser.add_argument("--model", type=str, default="google/gemma-3-12b-it",
                        choices=GEMMA3_MODELS)
    parser.add_argument("--mode", type=str, default="cot", choices=["direct", "cot"])

    # Dataset arguments
    add_dataset_args(parser)

    # Sampling arguments
    add_sampling_args(parser)

    # Augmentation arguments
    add_augmentation_args(parser)

    parser.add_argument("--output_dir", type=str, default="./output")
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
    model = Gemma3ForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    ).eval()

    processor = AutoProcessor.from_pretrained(args.model)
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
    results = run_inference(dataset, model, processor, augmenter, prompt_config, args, dataset_config)

    # Save results
    output_path = setup_output_path(args)
    save_results(results, output_path)
    print(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()
