# VLM-RobustBench: A Comprehensive Benchmark for Robustness of Vision-Language Models

Code for the ICML 2026 paper **"VLM-RobustBench: A Comprehensive Benchmark for Robustness of Vision-Language Models"**.

[Rohit Saxena](mailto:rohitsaxena.uoe@gmail.com)¹, Alessandro Suglia¹, Pasquale Minervini¹·²
¹University of Edinburgh, ²Miniml.AI

📄 [ICML 2026 poster page](https://icml.cc/virtual/2026/poster/64996)

VLM-RobustBench evaluates 15 vision-language models from five families (4B–235B parameters, including proprietary GPT-5.4-mini) under 49 augmentation types at graded severities — 133 corrupted settings per model–dataset pair on MMBench and MMMU-Pro. Key findings: current VLMs are **semantically strong but spatially fragile**, and **visual severity is a weak predictor of model difficulty**.

## Directory Structure

```
vlm_robustbench/
├── code/                   # Inference and evaluation code
│   ├── aug.py              # 49 augmentation implementations + severity parameters
│   ├── infer_qwen3vl.py    # Qwen3-VL inference (4B, 8B, 30B, 32B, 235B)
│   ├── infer_internvl.py   # InternVL3.5 inference (4B, 8B, 14B, 38B)
│   ├── infer_molmo.py      # Molmo inference (legacy)
│   ├── infer_molmo2.py     # Molmo2 inference (4B, 8B)
│   ├── infer_gemma3.py     # Gemma-3-12B inference
│   ├── infer_gpt.py        # GPT-5.4-mini inference (API)
│   ├── infer_transformers_aug.py  # Generic HF Transformers inference with augmentations
│   ├── infer_utils.py      # Shared inference utilities (incl. stratified sampling)
│   ├── evaluate.py         # Evaluation / correctness checking
│   ├── combine_all_results.py  # Combine per-model JSONL -> all_results.csv
│   ├── prompts.yaml        # Prompt templates (direct, COT, thinking)
│   └── demo_aug.py         # Demo: visualize augmentations
└── README.md
```

## Requirements

```
torch, transformers, vllm, Pillow, numpy, pandas, datasets
```

For API models: `openai`

## Reproducibility

### Seed and Sampling

All experiments use a **20% stratified subsample** of each dataset:
- **Seed**: 42
- **Stratification field**: `category` (MMBench), `subject` (MMMU-Pro)
- Sampling code: `code/infer_utils.py:get_stratified_indices()`

### Step 1: Run Inference

Each inference script follows the same pattern:

```bash
# Example: Qwen3-VL-8B on MMBench with glass_blur at severity 1
python code/infer_qwen3vl.py \
    --model Qwen/Qwen3-VL-8B-Instruct \
    --dataset MMBench \
    --augmentation glass_blur \
    --severity 1 \
    --output_dir output/sampling_20perc/Qwen3-VL-8B-Instruct/MMBench

# Clean baseline (no augmentation)
python code/infer_qwen3vl.py \
    --model Qwen/Qwen3-VL-8B-Instruct \
    --dataset MMBench \
    --augmentation none \
    --output_dir output/sampling_20perc/Qwen3-VL-8B-Instruct/MMBench

# Binary augmentation (no severity parameter)
python code/infer_qwen3vl.py \
    --model Qwen/Qwen3-VL-8B-Instruct \
    --dataset MMBench \
    --augmentation flip_v \
    --output_dir output/sampling_20perc/Qwen3-VL-8B-Instruct/MMBench
```

**Augmentation configurations**: 42 severity-based augmentations x 3 levels (1, 3, 5) + 7 binary augmentations + clean + no_image = 135 configs per model per dataset.

## Models

### 12 Open-Weights Models

| Model | Family | Parameters |
|-------|--------|-----------|
| Qwen3-VL-4B-Instruct | Qwen | 4B |
| Qwen3-VL-8B-Instruct | Qwen | 8B |
| Qwen3-VL-30B-A3B-Instruct | Qwen | 30B (3B active) |
| Qwen3-VL-32B-Instruct | Qwen | 32B |
| Qwen3-VL-235B-A22B-Instruct | Qwen | 235B (22B active) |
| InternVL3.5-4B-Instruct | InternVL | 4B |
| InternVL3.5-8B-Instruct | InternVL | 8B |
| InternVL3.5-14B-Instruct | InternVL | 14B |
| InternVL3.5-38B-Instruct | InternVL | 38B |
| Molmo2-4B | Molmo | 4B |
| Molmo2-8B | Molmo | 8B |
| gemma-3-12b-it | Gemma | 12B |

### Additional Models (separate analysis)

| Model | Type |
|-------|------|
| gpt-5.4-mini | Proprietary (API) |
| Qwen3-VL-4B-Thinking | Thinking mode |
| Qwen3-VL-8B-Thinking | Thinking mode |

## Augmentation Details

49 augmentation types organized in 10 categories:
- **Blur** (5): gaussian_blur, motion_blur, defocus_blur, glass_blur, zoom_blur
- **Noise** (4): gaussian_noise, shot_noise, speckle_noise, salt_pepper
- **Weather** (5): fog, frost, snow, rain, spatter
- **Digital** (2): jpeg_compression, pixelate
- **Geometric** (5): rotate, shear, affine, perspective_transform, elastic_transform
- **Occlusion** (3): center_occlusion, random_occlusion, grid_mask
- **Color** (10): brightness, brightness_up, contrast, contrast_up, saturation, saturation_up, gamma, gamma_up, hue_shift, color_jitter
- **Resolution** (5): downsample, upsample, sharpen, posterize, solarize
- **VLM-specific** (3): text_overlay, watermark, add_border
- **Binary** (7): flip_h, flip_v, grayscale, invert, channel_swap, equalize, autocontrast

Severity levels: 1 (low), 3 (mid), 5 (high) for non-binary augmentations.

## Reference Models for mCE

- **MMBench**: Gemma-3-12B (baseline 85.3%)
- **MMMU-Pro**: Molmo2-8B (baseline 31.2%)

## Citation

```bibtex
@inproceedings{saxena2026vlmrobustbench,
  title     = {{VLM-RobustBench}: A Comprehensive Benchmark for Robustness of Vision-Language Models},
  author    = {Saxena, Rohit and Suglia, Alessandro and Minervini, Pasquale},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  year      = {2026}
}
```
