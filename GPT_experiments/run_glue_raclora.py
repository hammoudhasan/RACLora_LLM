#!/usr/bin/env python
# coding=utf-8
"""
Fine-tuning with RAC-LoRA (Randomized Asymmetric Chain of LoRA) on GLUE tasks.

RAC-LoRA Algorithm:
    For step = 1 to max_steps:
        1. Train for one step
        2. If step % k == 0: Merge W += (alpha/r) * B @ A, resample sketch

Usage Examples:
    # Merge every step (k=1), 1000 total steps
    python run_glue_raclora.py \
        --model_name_or_path roberta-base \
        --task_name rte \
        --max_steps 1000 \
        --merge_every_k_steps 1 \
        --sketch_option left \
        --lora_rank 8

    # Merge every 10 steps (k=10), 1000 total steps
    python run_glue_raclora.py \
        --model_name_or_path roberta-base \
        --task_name mrpc \
        --max_steps 1000 \
        --merge_every_k_steps 10 \
        --sketch_option right \
        --sketch_distribution orthogonal
"""

import logging
import os
import random
import sys
import warnings
from dataclasses import dataclass, field
from typing import Optional

import datasets
import numpy as np
from datasets import load_dataset

import torch
import transformers
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EvalPrediction,
    HfArgumentParser,
    PretrainedConfig,
    TrainingArguments,
    default_data_collator,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

import evaluate

from utils import Tee

# Add parent directory to path
from pathlib import Path
upper_dir = Path(__file__).parents[1]
sys.path.append(str(upper_dir))

from LoRASYM_peft.raclora import RACLoRAConfig, RACLoRAModel
from LoRASYM_peft.raclora_trainer import RACLoRATrainer

logger = logging.getLogger(__name__)

task_to_keys = {
    "cola": ("sentence", None),
    "mnli": ("premise", "hypothesis"),
    "mrpc": ("sentence1", "sentence2"),
    "qnli": ("question", "sentence"),
    "qqp": ("question1", "question2"),
    "rte": ("sentence1", "sentence2"),
    "sst2": ("sentence", None),
    "stsb": ("sentence1", "sentence2"),
    "wnli": ("sentence1", "sentence2"),
}


@dataclass
class DataTrainingArguments:
    """Arguments for data processing."""
    task_name: Optional[str] = field(
        default=None,
        metadata={"help": "The name of the GLUE task: " + ", ".join(task_to_keys.keys())},
    )
    max_seq_length: int = field(
        default=128,
        metadata={"help": "Maximum sequence length after tokenization."},
    )
    overwrite_cache: bool = field(
        default=False,
        metadata={"help": "Overwrite the cached preprocessed datasets."},
    )
    pad_to_max_length: bool = field(
        default=True,
        metadata={"help": "Pad all samples to max_seq_length."},
    )
    max_train_samples: Optional[int] = field(
        default=None,
        metadata={"help": "Truncate training examples for debugging."},
    )
    max_val_samples: Optional[int] = field(
        default=None,
        metadata={"help": "Truncate validation examples for debugging."},
    )

    def __post_init__(self):
        if self.task_name is not None:
            self.task_name = self.task_name.lower()
            if self.task_name not in task_to_keys.keys():
                raise ValueError("Unknown task: " + self.task_name)


@dataclass
class ModelArguments:
    """Arguments for model configuration."""
    model_name_or_path: str = field(
        metadata={"help": "Path to pretrained model or model identifier from huggingface.co/models"}
    )
    cache_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Where to store pretrained models downloaded from huggingface.co"},
    )
    token: str = field(
        default=None,
        metadata={"help": "HuggingFace token for accessing gated models."},
    )
    trust_remote_code: bool = field(
        default=False,
        metadata={"help": "Trust remote code from HuggingFace Hub."},
    )


@dataclass
class RACLoRAArguments:
    """Arguments specific to RAC-LoRA."""

    # LoRA parameters
    lora_rank: int = field(
        default=8,
        metadata={"help": "LoRA rank (r). Lower = fewer parameters."}
    )
    lora_alpha: int = field(
        default=16,
        metadata={"help": "LoRA alpha scaling factor. Usually 2x rank."}
    )
    lora_dropout: float = field(
        default=0.05,
        metadata={"help": "Dropout probability for LoRA layers."}
    )

    # RAC-LoRA parameters - SIMPLE VERSION
    merge_every_k_steps: int = field(
        default=1,
        metadata={"help": "Merge and resample every k steps. k=1 means merge every step."}
    )

    # Sketch configuration
    sketch_option: str = field(
        default="left",
        metadata={
            "help": "Which matrix to sketch (freeze): "
                    "'left' = freeze B, train A; "
                    "'right' = freeze A, train B"
        }
    )
    sketch_distribution: str = field(
        default="gaussian",
        metadata={
            "help": "Distribution for sketch matrices: "
                    "'gaussian' (default), 'orthogonal', 'rademacher'"
        }
    )
    trainable_init: str = field(
        default="zero",
        metadata={"help": "Initialization for trainable matrix: 'zero' (default), 'small_random'"}
    )

    # Random seed
    input_seed: Optional[int] = field(
        default=None,
        metadata={"help": "Random seed for reproducibility."}
    )


def main():
    parser = HfArgumentParser((
        ModelArguments,
        DataTrainingArguments,
        TrainingArguments,
        RACLoRAArguments
    ))

    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, training_args, raclora_args = parser.parse_json_file(
            json_file=os.path.abspath(sys.argv[1])
        )
    else:
        model_args, data_args, training_args, raclora_args = parser.parse_args_into_dataclasses()

    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
        level=logging.INFO,
    )

    # Log saving
    os.makedirs(training_args.output_dir, exist_ok=True)
    sys.stdout = Tee(os.path.join(training_args.output_dir, 'out.txt'))
    sys.stderr = Tee(os.path.join(training_args.output_dir, 'err.txt'))

    logger.info(f"Training arguments: {training_args}")
    logger.info(f"RAC-LoRA arguments: {raclora_args}")

    # Detect checkpoint
    last_checkpoint = None
    if os.path.isdir(training_args.output_dir) and training_args.do_train and not training_args.overwrite_output_dir:
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
        if last_checkpoint is not None:
            logger.info(f"Checkpoint detected: {last_checkpoint}")

    # Set seed
    seed = raclora_args.input_seed if raclora_args.input_seed is not None else training_args.seed
    set_seed(seed)

    # Load dataset
    raw_datasets = load_dataset(
        "glue",
        data_args.task_name,
        cache_dir=model_args.cache_dir,
        token=model_args.token,
    )

    # Determine labels
    is_regression = data_args.task_name == "stsb"
    if not is_regression:
        label_list = raw_datasets["train"].features["label"].names
        num_labels = len(label_list)
    else:
        num_labels = 1

    # Load model and tokenizer
    config = AutoConfig.from_pretrained(
        model_args.model_name_or_path,
        num_labels=num_labels,
        finetuning_task=data_args.task_name,
        cache_dir=model_args.cache_dir,
        token=model_args.token,
        trust_remote_code=model_args.trust_remote_code,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=model_args.cache_dir,
        token=model_args.token,
        trust_remote_code=model_args.trust_remote_code,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        model_args.model_name_or_path,
        config=config,
        cache_dir=model_args.cache_dir,
        token=model_args.token,
        trust_remote_code=model_args.trust_remote_code,
    )

    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        model.resize_token_embeddings(len(tokenizer))
        model.config.pad_token_id = tokenizer.pad_token_id

    # Create RAC-LoRA config
    raclora_config = RACLoRAConfig(
        r=raclora_args.lora_rank,
        lora_alpha=raclora_args.lora_alpha,
        lora_dropout=raclora_args.lora_dropout,
        max_steps=training_args.max_steps,
        merge_every_k_steps=raclora_args.merge_every_k_steps,
        sketch_option=raclora_args.sketch_option,
        sketch_distribution=raclora_args.sketch_distribution,
        trainable_init=raclora_args.trainable_init,
        modules_to_save=["classifier"],
        bias="none",
    )

    logger.info(f"RAC-LoRA Configuration:")
    logger.info(f"  Rank: {raclora_config.r}")
    logger.info(f"  Alpha: {raclora_config.lora_alpha}")
    logger.info(f"  max_steps: {raclora_config.max_steps}")
    logger.info(f"  merge_every_k_steps: {raclora_config.merge_every_k_steps}")
    logger.info(f"  Total merges: {raclora_config.max_steps // raclora_config.merge_every_k_steps}")
    logger.info(f"  Sketch option: {raclora_config.sketch_option}")
    logger.info(f"  Sketch distribution: {raclora_config.sketch_distribution}")

    # Wrap model with RAC-LoRA
    raclora_model = RACLoRAModel(model, raclora_config, adapter_name="default")

    # Print trainable parameters
    trainable_params = sum(p.numel() for p in raclora_model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in raclora_model.parameters())
    logger.info(f"Trainable params: {trainable_params:,} || All params: {all_params:,} || "
                f"Trainable%: {100 * trainable_params / all_params:.4f}")

    # Preprocess data
    sentence1_key, sentence2_key = task_to_keys[data_args.task_name]
    padding = "max_length" if data_args.pad_to_max_length else False
    max_seq_length = min(data_args.max_seq_length, tokenizer.model_max_length)

    def preprocess_function(examples):
        args = (
            (examples[sentence1_key],)
            if sentence2_key is None
            else (examples[sentence1_key], examples[sentence2_key])
        )
        return tokenizer(*args, padding=padding, max_length=max_seq_length, truncation=True)

    with training_args.main_process_first(desc="dataset map pre-processing"):
        raw_datasets = raw_datasets.map(
            preprocess_function,
            batched=True,
            load_from_cache_file=not data_args.overwrite_cache,
            desc="Running tokenizer on dataset",
        )

    train_dataset = raw_datasets["train"]
    if data_args.max_train_samples:
        train_dataset = train_dataset.select(range(min(len(train_dataset), data_args.max_train_samples)))

    val_dataset = raw_datasets["validation_matched" if data_args.task_name == "mnli" else "validation"]
    if data_args.max_val_samples:
        val_dataset = val_dataset.select(range(min(len(val_dataset), data_args.max_val_samples)))

    # Metrics
    metric = evaluate.load("glue", data_args.task_name)

    def compute_metrics(p: EvalPrediction):
        preds = p.predictions[0] if isinstance(p.predictions, tuple) else p.predictions
        preds = np.squeeze(preds) if is_regression else np.argmax(preds, axis=1)
        result = metric.compute(predictions=preds, references=p.label_ids)
        if len(result) > 1:
            result["combined_score"] = np.mean(list(result.values())).item()
        return result

    # Data collator
    if data_args.pad_to_max_length:
        data_collator = default_data_collator
    elif training_args.fp16:
        data_collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
    else:
        data_collator = None

    # Create RAC-LoRA trainer
    trainer = RACLoRATrainer(
        raclora_model=raclora_model,
        raclora_config=raclora_config,
        args=training_args,
        train_dataset=train_dataset if training_args.do_train else None,
        eval_dataset=val_dataset if training_args.do_eval else None,
        compute_metrics=compute_metrics,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    # Training
    if training_args.do_train:
        checkpoint = training_args.resume_from_checkpoint or last_checkpoint
        train_result = trainer.train(resume_from_checkpoint=checkpoint)
        metrics = train_result.metrics

        trainer.save_model()
        trainer.log_metrics("train", metrics)
        trainer.save_metrics("train", metrics)
        trainer.save_state()

    # Final validation
    if training_args.do_eval:
        logger.info("*** Final Validation ***")
        metrics = trainer.evaluate(eval_dataset=val_dataset)
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)


if __name__ == "__main__":
    main()
