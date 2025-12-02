# RAC-LoRA: Randomized Asymmetric Chain of LoRA

Implementation of the RAC-LoRA algorithm from the paper:
*"Randomized Asymmetric Chain of LoRA: The First Meaningful Theoretical Framework for Low-Rank Adaptation"*

## Algorithm

```
For step = 1 to max_steps:
    1. Train for one step (update trainable matrix A or B)
    2. If step % k == 0:
        - Merge: W = W + (alpha/r) * B @ A
        - Resample sketch matrix
        - Reset trainable matrix to zero
```

## Key Parameters

| Parameter | Description |
|-----------|-------------|
| `--max_steps` | Total training steps (e.g., 1000) |
| `--merge_every_k_steps` | Merge every k steps. k=1 means merge every step |
| `--sketch_option` | `left` = freeze B, train A; `right` = freeze A, train B |
| `--sketch_distribution` | `gaussian`, `orthogonal`, or `rademacher` |
| `--lora_rank` | LoRA rank (r) |

## Usage Examples

### Merge every step (k=1)
```bash
cd GPT_experiments

CUDA_VISIBLE_DEVICES=0 python run_glue_raclora.py \
    --model_name_or_path roberta-base \
    --task_name rte \
    --do_train true \
    --do_eval true \
    --max_steps 1000 \
    --merge_every_k_steps 1 \
    --sketch_option left \
    --sketch_distribution gaussian \
    --lora_rank 8 \
    --learning_rate 4e-4 \
    --per_device_train_batch_size 8 \
    --output_dir ./output/raclora_k1 \
    --overwrite_output_dir true \
    --report_to none
```

### Merge every 10 steps (k=10)
```bash
CUDA_VISIBLE_DEVICES=0 python run_glue_raclora.py \
    --model_name_or_path roberta-base \
    --task_name rte \
    --do_train true \
    --do_eval true \
    --max_steps 1000 \
    --merge_every_k_steps 10 \
    --sketch_option left \
    --sketch_distribution gaussian \
    --lora_rank 8 \
    --learning_rate 4e-4 \
    --per_device_train_batch_size 8 \
    --output_dir ./output/raclora_k10 \
    --overwrite_output_dir true \
    --report_to none
```

### Merge every 100 steps (k=100)
```bash
CUDA_VISIBLE_DEVICES=0 python run_glue_raclora.py \
    --model_name_or_path roberta-base \
    --task_name rte \
    --do_train true \
    --do_eval true \
    --max_steps 1000 \
    --merge_every_k_steps 100 \
    --sketch_option right \
    --sketch_distribution orthogonal \
    --lora_rank 16 \
    --learning_rate 4e-4 \
    --per_device_train_batch_size 8 \
    --output_dir ./output/raclora_k100 \
    --overwrite_output_dir true \
    --report_to none
```

## Sketch Options

| Option | Frozen Matrix | Trainable Matrix | Paper Reference |
|--------|---------------|------------------|-----------------|
| `left` | B (sampled randomly) | A | Option 1 |
| `right` | A (sampled randomly) | B | Option 2 |

## Sketch Distributions

| Distribution | Description |
|--------------|-------------|
| `gaussian` | Standard Gaussian N(0, 1/r) |
| `orthogonal` | Random orthogonal matrix |
| `rademacher` | Random +1/-1 entries |

## How it Works

1. **Initialize**: Sample random sketch matrix (B if left, A if right)
2. **Train**: Update trainable matrix for k steps
3. **Merge**: Add low-rank update to base weights: `W += (alpha/r) * B @ A`
4. **Resample**: Sample new random sketch matrix, reset trainable to zero
5. **Repeat** until max_steps

**Total number of merges** = `max_steps / merge_every_k_steps`

## Files Structure

```
AsymmetryLoRA/
├── LoRASYM_peft/
│   ├── __init__.py
│   ├── raclora.py           # RACLoRAConfig, RACLoRAModel, RACLoRALinear
│   ├── raclora_trainer.py   # RACLoRATrainer, RACLoRACallback
│   ├── local_lorasym_all.py # Original AsymmLoRA implementation
│   └── local_peft_model_all.py
├── GPT_experiments/
│   ├── run_glue_raclora.py  # Main training script for RAC-LoRA
│   └── run_glue_origin_ft.py
└── RACLORA_README.md
```
