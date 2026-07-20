import os
from typing import Dict, Any, List
from PIL import Image
import json
import yaml
import argparse
import torch

from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoProcessor, AutoModelForImageTextToText

from infer_utils import (
    process_prompt,
    process_prompt_generic,
    parse_aug_params,
    make_augmenter,
    get_dataset_config,
    get_dataset_config_from_args,
    add_dataset_args,
    add_sampling_args,
    apply_sampling,
    add_augmentation_args,
    setup_output_path,
    save_results,
    DatasetConfig,
    DATASET_CONFIGS,
    AVAILABLE_AUGMENTATIONS,
)


MAX_RETRY = 5


def run_inference_on_dataset(dataset, model, processor, augmenter, prompt_config, args, dataset_config=None):
    """Run inference on dataset.

    Args:
        dataset: HuggingFace dataset
        model: VLM model
        processor: Model processor
        augmenter: Augmentation function
        prompt_config: Either a string (prompt suffix for generic mode) or a dict with
                      'vision' and 'standard' keys (for legacy MMMU Pro mode)
        args: Command line arguments
        dataset_config: DatasetConfig for generic datasets (None for MMMU Pro legacy mode)
    """
    results = []
    use_generic = dataset_config is not None

    for idx, data in enumerate(tqdm(dataset, desc=f"Processing {args.dataset_repo_id}")):
        # Get prompt and images
        if use_generic:
            # Generic mode: prompt_config is a string suffix
            prompt, images = process_prompt_generic(data, dataset_config, prompt_config)
        else:
            # Legacy MMMU Pro mode: prompt_config is a dict with vision/standard keys
            prompt, images = process_prompt(data, dataset.info.config_name, prompt_config)

        images = augmenter(images, idx)

        # Construct conversation with one (initial) utterance
        utterance = {
            "role": "user",
            "content": [{"type": "text", "text": prompt}],
        }
        for image in images:
            utterance["content"].append({"type": "image", "image": image})

        conversation = [utterance]

        # Preprocess inputs
        try:
            inputs = processor.apply_chat_template(
                conversation,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
            # Move to device, but only cast float tensors (pixel_values) to float16
            # input_ids must remain as integers (LongTensor)
            inputs = {
                k: v.to(model.device).to(torch.float16) if v.dtype.is_floating_point else v.to(model.device)
                for k, v in inputs.items()
            }
        except Exception as e:
            print(f"Error preprocessing inputs: {str(e)}")
            results.append("")
            continue

        # Generate output
        retry_count = 0
        generated_text = ""
        while not generated_text and retry_count < MAX_RETRY:
            try:
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=5000,
                    do_sample=False,  # Greedy decoding
                    return_dict_in_generate=False,
                    cache_implementation="dynamic",
                )
                len_input_ids = inputs["input_ids"].shape[-1]
                generated_ids = output_ids[0, len_input_ids:]
                generated_text = processor.decode(generated_ids, skip_special_tokens=True)
                print(generated_text)

                if not generated_text:
                    retry_count += 1
                    print(f"Retry {retry_count}/{MAX_RETRY} due to empty output.")

            except Exception as e:
                retry_count += 1
                print(f"Retry {retry_count}/{MAX_RETRY} due to error: {str(e)}")

        if not generated_text:
            print(f"Failed to get a non-empty output after {MAX_RETRY} retries.")

        # Add model response to data + remove images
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run VLM inference with augmentations on vision benchmarks",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # MMMU Pro (default)
  python infer_transformers_aug.py --model Qwen/Qwen2.5-VL-7B-Instruct --aug fog

  # DocVQA with preset config
  python infer_transformers_aug.py --dataset_repo_id HuggingFaceM4/DocumentVQA \\
      --dataset_config docvqa --dataset_split test

  # Custom dataset with field mapping
  python infer_transformers_aug.py --dataset_repo_id my/dataset \\
      --question_field query --image_field img --answer_field label
        """
    )

    # Model arguments
    parser.add_argument("--model", type=str, default="HuggingFaceTB/SmolVLM2-2.2B-Instruct")
    parser.add_argument("--mode", type=str, default="direct", choices=["direct", "cot"],
                        help="Inference mode: direct answer or chain-of-thought")

    # Dataset arguments
    add_dataset_args(parser)

    # Sampling arguments
    add_sampling_args(parser)

    # Augmentation arguments
    add_augmentation_args(parser)

    # Output arguments
    parser.add_argument("--output_dir", type=str, default="./output",
                        help="Directory for output files.")

    # Prompt customization
    parser.add_argument("--prompt_suffix", type=str, default=None,
                        help="Custom prompt suffix (overrides prompts.yaml)")

    args = parser.parse_args()

    # Validate augmentation name
    if args.aug not in AVAILABLE_AUGMENTATIONS:
        parser.error(f"Unknown augmentation '{args.aug}'. Available: {AVAILABLE_AUGMENTATIONS}")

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
    print(f"Loading dataset {args.dataset_repo_id} split='{args.dataset_split}'...")
    split_str = args.dataset_split

    load_kwargs = {
        "path": args.dataset_repo_id,
        "split": split_str,
    }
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
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map="auto"
    )
    print(f"Model loaded. Device: {model.device}")

    # Determine prompt config
    # Load from prompts.yaml
    script_dir = os.path.dirname(os.path.abspath(__file__))
    prompts_path = os.path.join(script_dir, "prompts.yaml")
    with open(prompts_path, "r") as file:
        prompts_yaml = yaml.safe_load(file)[args.mode]

    if args.prompt_suffix:
        # Custom suffix provided - use for both modes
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

    if isinstance(prompt_config, str):
        print(f"Prompt suffix: {prompt_config[:100]}...")
    else:
        print(f"Prompt config: vision='{prompt_config.get('vision', '')[:50]}...', standard='{prompt_config.get('standard', '')[:50]}...'")

    # Run inference
    print(f"Processing dataset...")
    results = run_inference_on_dataset(
        dataset=dataset,
        model=model,
        processor=processor,
        augmenter=augmenter,
        prompt_config=prompt_config,
        args=args,
        dataset_config=dataset_config,
    )
    print(f"Dataset processed. Total results: {len(results)}")

    # Save results using centralized output path (includes severity in filename)
    output_path = setup_output_path(args)
    save_results(results, output_path)
    print(f"Results saved to {output_path}")
