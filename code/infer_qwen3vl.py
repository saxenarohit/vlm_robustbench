"""
Inference script for Qwen3-VL family models.
Supports: Qwen3-VL-4B-Instruct, Qwen3-VL-8B-Instruct, Qwen3-VL-4B-Thinking, Qwen3-VL-8B-Thinking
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
from transformers import Qwen3VLForConditionalGeneration, AutoModelForImageTextToText, AutoProcessor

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

# Qwen3-VL supported models
QWEN3VL_MODELS = [
    "Qwen/Qwen3-VL-4B-Instruct",
    "Qwen/Qwen3-VL-8B-Instruct",
    "Qwen/Qwen3-VL-4B-Thinking",
    "Qwen/Qwen3-VL-8B-Thinking",
    "Qwen/Qwen3-VL-30B-A3B-Instruct",
    "Qwen/Qwen3-VL-32B-Instruct",
    "Qwen/Qwen3-VL-235B-A22B-Instruct",
]

# MoE models that need AutoModelForImageTextToText
MOE_MODELS = [
    "Qwen/Qwen3-VL-30B-A3B-Instruct",
    "Qwen/Qwen3-VL-235B-A22B-Instruct",
]


def prepare_messages(prompt: str, images: List[Image.Image]) -> List[Dict]:
    """Prepare messages in Qwen3-VL format."""
    content = []

    # Add images first
    for img in images:
        content.append({"type": "image", "image": img})

    # Add text prompt
    content.append({"type": "text", "text": prompt})

    messages = [{"role": "user", "content": content}]
    return messages


def run_inference(dataset, model, processor, augmenter, prompt_config, args, dataset_config=None):
    """Run inference on dataset using Qwen3-VL model."""
    results = []
    is_thinking_model = "Thinking" in args.model
    # Enable thinking if: 1) using Thinking model, or 2) --enable_thinking flag is set
    enable_thinking = is_thinking_model or args.enable_thinking
    use_generic = dataset_config is not None

    # Set seed once before loop for reproducible sampling (thinking mode)
    if enable_thinking:
        torch.manual_seed(args.gen_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.gen_seed)

    for idx, data in enumerate(tqdm(dataset, desc="Processing")):
        # Get prompt and images
        if use_generic:
            # Generic mode: prompt_config is a string suffix
            prompt, images = process_prompt_generic(data, dataset_config, prompt_config)
        else:
            # Legacy MMMU Pro mode: prompt_config is a dict with vision/standard keys
            prompt, images = process_prompt(data, dataset.info.config_name, prompt_config)

        images = augmenter(images, idx)

        # Ensure images are PIL Images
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
                # enable_thinking is set based on model type or --enable_thinking flag
                inputs = processor.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                    enable_thinking=enable_thinking
                )
                inputs = inputs.to(model.device)

                # Generate with appropriate params based on thinking mode
                if enable_thinking:
                    # Thinking mode: MUST use sampling (greedy causes repetition)
                    # Recommended: temp=0.6, top_p=0.95, top_k=20 for thinking
                    # Or: temp=1.0, top_p=0.95 for Qwen3-VL benchmark settings
                    generated_ids = model.generate(
                        **inputs,
                        max_new_tokens=8192,  # Thinking needs more tokens
                        do_sample=True,
                        temperature=0.6,
                        top_p=0.95,
                        top_k=20,
                    )
                else:
                    # Non-thinking mode: can use greedy or sampling
                    # Recommended: temp=0.7, top_p=0.8, top_k=20 for non-thinking
                    generated_ids = model.generate(
                        **inputs,
                        max_new_tokens=2048,
                        do_sample=False,
                    )

                # Decode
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
    parser = argparse.ArgumentParser(description="Qwen3-VL Inference")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-VL-8B-Instruct",
                        choices=QWEN3VL_MODELS)
    parser.add_argument("--mode", type=str, default="cot", choices=["direct", "cot"])

    # Dataset arguments
    add_dataset_args(parser)

    # Sampling arguments
    add_sampling_args(parser)

    # Augmentation arguments
    add_augmentation_args(parser)

    parser.add_argument("--output_dir", type=str, default="./output")
    parser.add_argument("--use_flash_attn", action="store_true", default=False,
                        help="Use flash attention 2")
    parser.add_argument("--enable_thinking", action="store_true", default=False,
                        help="Enable thinking mode (will save to output_dir/thinking/ subfolder)")
    parser.add_argument("--gen_seed", type=int, default=42,
                        help="Seed for generation RNG (used in thinking mode with sampling)")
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
    model_kwargs = {
        "torch_dtype": "auto",
        "device_map": "auto",
    }
    if args.use_flash_attn:
        model_kwargs["attn_implementation"] = "flash_attention_2"

    if args.model in MOE_MODELS:
        model = AutoModelForImageTextToText.from_pretrained(
            args.model,
            **model_kwargs
        )
    else:
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            args.model,
            **model_kwargs
        )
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

    # Save results - add "thinking" subfolder if thinking mode is enabled
    if args.enable_thinking:
        args.output_dir = os.path.join(args.output_dir, "thinking")
    output_path = setup_output_path(args)
    save_results(results, output_path)
    print(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()
