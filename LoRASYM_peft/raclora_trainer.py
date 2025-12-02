"""
RAC-LoRA Trainer

Simple trainer that merges every k steps:
    For step = 1 to max_steps:
        1. Train for one step
        2. If step % k == 0: Merge W += (alpha/r) * B @ A, resample sketch
"""

import torch
import math
from typing import Optional, Dict, Any, List, Union
from transformers import Trainer, TrainingArguments
from transformers.trainer_callback import TrainerCallback
from torch.utils.data import DataLoader
import logging

logger = logging.getLogger(__name__)


class RACLoRACallback(TrainerCallback):
    """
    Callback to merge and resample every k steps.
    """

    def __init__(self, raclora_model, config):
        self.raclora_model = raclora_model
        self.config = config
        self.merge_count = 0

    def on_step_end(self, args, state, control, **kwargs):
        """Merge every k steps."""
        k = self.config.merge_every_k_steps

        if state.global_step % k == 0 and state.global_step > 0:
            self.merge_count += 1
            self.raclora_model.merge_and_resample()

        return control

    def on_train_end(self, args, state, control, **kwargs):
        """Final merge at end of training."""
        logger.info(f"Training complete. Total merges: {self.merge_count}. Final merge.")
        for module in self.raclora_model.model.modules():
            from .raclora import RACLoRALayer
            if isinstance(module, RACLoRALayer):
                if not module.merged:
                    module.merge()


class RACLoRATrainer(Trainer):
    """
    Trainer for RAC-LoRA that merges every k steps.
    """

    def __init__(
        self,
        raclora_model,
        raclora_config,
        *args,
        **kwargs
    ):
        self.raclora_model = raclora_model
        self.raclora_config = raclora_config

        # Create callback
        self.raclora_callback = RACLoRACallback(raclora_model, raclora_config)

        # Add callback
        callbacks = kwargs.get('callbacks', []) or []
        callbacks.append(self.raclora_callback)
        kwargs['callbacks'] = callbacks

        super().__init__(model=raclora_model, *args, **kwargs)


def train_raclora(
    model,
    raclora_config,
    train_dataset,
    training_args: TrainingArguments = None,
    val_dataset=None,
    compute_metrics=None,
    tokenizer=None,
    data_collator=None,
    **kwargs
):
    """
    High-level function to train with RAC-LoRA.

    Args:
        model: The RACLoRAModel to train
        raclora_config: RACLoRAConfig with max_steps and merge_every_k_steps
        train_dataset: Training dataset
        val_dataset: Optional validation dataset
        training_args: HuggingFace TrainingArguments
        compute_metrics: Optional metrics function
        tokenizer: Tokenizer
        data_collator: Data collator

    Returns:
        trainer: The trainer instance after training
    """
    trainer = RACLoRATrainer(
        raclora_model=model,
        raclora_config=raclora_config,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        tokenizer=tokenizer,
        data_collator=data_collator,
        **kwargs
    )

    trainer.train()
    return trainer


def train_raclora_manual(
    model,
    raclora_config,
    train_dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler=None,
    val_dataloader: DataLoader = None,
    device: str = "cuda",
    validation_interval: int = None,
    logging_steps: int = 100,
):
    """
    Manual training loop for RAC-LoRA.

    Args:
        model: The RACLoRAModel
        raclora_config: Config with max_steps and merge_every_k_steps
        train_dataloader: Training data loader
        optimizer: Optimizer
        scheduler: Optional LR scheduler
        val_dataloader: Optional validation loader
        device: Device
        validation_interval: Run validation every N steps
        logging_steps: Log every N steps
    """
    model = model.to(device)
    model.train()

    max_steps = raclora_config.max_steps
    k = raclora_config.merge_every_k_steps

    logger.info(f"RAC-LoRA Config:")
    logger.info(f"  max_steps: {max_steps}")
    logger.info(f"  merge_every_k_steps: {k}")
    logger.info(f"  sketch_option: {raclora_config.sketch_option}")
    logger.info(f"  sketch_distribution: {raclora_config.sketch_distribution}")
    logger.info(f"  Total merges: {max_steps // k}")

    global_step = 0
    merge_count = 0
    data_iter = iter(train_dataloader)

    while global_step < max_steps:
        # Get next batch
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_dataloader)
            batch = next(data_iter)

        batch = {key: val.to(device) if isinstance(val, torch.Tensor) else val
                for key, val in batch.items()}

        # Forward
        outputs = model(**batch)
        loss = outputs.loss if hasattr(outputs, 'loss') else outputs[0]

        # Backward
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        optimizer.zero_grad()

        global_step += 1

        # Merge every k steps
        if global_step % k == 0:
            merge_count += 1
            if global_step < max_steps:  # Don't resample on last step
                model.merge_and_resample()
                if logging_steps and global_step % logging_steps == 0:
                    logger.info(f"Step {global_step}/{max_steps} | Loss: {loss.item():.4f} | Merge #{merge_count}")
            else:
                # Final merge without resample
                from .raclora import RACLoRALayer
                for module in model.model.modules():
                    if isinstance(module, RACLoRALayer):
                        if not module.merged:
                            module.merge()
        elif logging_steps and global_step % logging_steps == 0:
            logger.info(f"Step {global_step}/{max_steps} | Loss: {loss.item():.4f}")

        # Validation
        if val_dataloader and validation_interval and global_step % validation_interval == 0:
            val_loss = _compute_validation_loss(model, val_dataloader, device)
            logger.info(f"Step {global_step} | Val Loss: {val_loss:.4f}")
            model.train()

    logger.info(f"Training complete. Total merges: {merge_count}")
    return model


def _compute_validation_loss(model, val_dataloader, device="cuda"):
    """Compute validation loss."""
    model.eval()
    total_loss = 0
    num_batches = 0

    with torch.no_grad():
        for batch in val_dataloader:
            batch = {key: val.to(device) if isinstance(val, torch.Tensor) else val
                    for key, val in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss if hasattr(outputs, 'loss') else outputs[0]
            total_loss += loss.item()
            num_batches += 1

    return total_loss / num_batches if num_batches > 0 else 0
