"""
RAC-LoRA: Randomized Asymmetric Chain of LoRA

Implementation based on the paper:
"Randomized Asymmetric Chain of LoRA: The First Meaningful Theoretical Framework for Low-Rank Adaptation"

Key Algorithm (Algorithm 1 from paper):
    For t = 0 to T-1:
        1. Sample sketch matrix B_S (Option 1) or A_S (Option 2)
        2. Solve subproblem for trainable matrix
        3. Merge update: W^{t+1} = W^t + (alpha/r) * B_S @ A (or B @ A_S)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import warnings
import re
from dataclasses import dataclass, field
from typing import Optional, List, Union, Dict, Any
from enum import Enum


class SketchOption(str, Enum):
    """Which matrix to freeze (sketch) and which to train."""
    LEFT = "left"    # Freeze B (sketch), train A - Option 1 in paper
    RIGHT = "right"  # Freeze A (sketch), train B - Option 2 in paper


class SketchDistribution(str, Enum):
    """Distribution for sampling sketch matrices."""
    GAUSSIAN = "gaussian"      # Standard Gaussian
    ORTHOGONAL = "orthogonal"  # Random orthogonal matrix
    RADEMACHER = "rademacher"  # Random +1/-1


@dataclass
class RACLoRAConfig:
    """
    Configuration for RAC-LoRA (Randomized Asymmetric Chain of LoRA).

    Key parameters:
        max_steps: Total number of training steps (e.g., 1000)
        merge_every_k_steps: Merge and resample every k steps (e.g., 1, 10, 100)
    """
    r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.0

    # RAC-LoRA specific parameters - SIMPLE VERSION
    max_steps: int = 1000  # Total training steps
    merge_every_k_steps: int = 1  # Merge every k steps (1 = every step)

    sketch_option: str = "left"  # "left" or "right"
    sketch_distribution: str = "gaussian"  # "gaussian", "orthogonal", "rademacher"

    # Standard parameters
    target_modules: Optional[List[str]] = None
    modules_to_save: Optional[List[str]] = None
    bias: str = "none"
    fan_in_fan_out: bool = False
    trainable_init: str = "zero"

    def __post_init__(self):
        if self.sketch_option not in ["left", "right"]:
            raise ValueError(f"sketch_option must be 'left' or 'right', got {self.sketch_option}")
        if self.sketch_distribution not in ["gaussian", "orthogonal", "rademacher"]:
            raise ValueError(f"sketch_distribution must be 'gaussian', 'orthogonal', or 'rademacher'")
        if self.target_modules is None:
            # Default target modules for common models
            self.target_modules = ["query", "value", "key", "dense", "q_proj", "v_proj", "k_proj", "o_proj"]


class RACLoRALinear(nn.Module):
    """
    Linear layer with RAC-LoRA adaptation.

    This is a standalone implementation that wraps an existing linear layer
    and adds LoRA parameters.
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        config: RACLoRAConfig,
        adapter_name: str = "default",
    ):
        super().__init__()

        self.base_layer = base_layer
        self.config = config
        self.adapter_name = adapter_name

        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.r = config.r
        self.lora_alpha = config.lora_alpha
        self.scaling = config.lora_alpha / config.r

        # Freeze base layer
        self.base_layer.weight.requires_grad = False
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad = False

        # Create LoRA matrices
        self.lora_A = nn.Linear(self.in_features, self.r, bias=False)
        self.lora_B = nn.Linear(self.r, self.out_features, bias=False)

        # Dropout
        self.lora_dropout = nn.Dropout(p=config.lora_dropout) if config.lora_dropout > 0 else nn.Identity()

        # State
        self.merged = False
        self.disable_adapters = False

        # Initialize
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize weights based on config."""
        with torch.no_grad():
            if self.config.sketch_option == "left":
                # Freeze B (sketch), train A
                self._sample_sketch_matrix(self.lora_B.weight, is_B=True)
                self._init_trainable_matrix(self.lora_A.weight)
                self.lora_B.weight.requires_grad = False
                self.lora_A.weight.requires_grad = True
            else:
                # Freeze A (sketch), train B
                self._sample_sketch_matrix(self.lora_A.weight, is_B=False)
                self._init_trainable_matrix(self.lora_B.weight)
                self.lora_A.weight.requires_grad = False
                self.lora_B.weight.requires_grad = True

    def _sample_sketch_matrix(self, weight: torch.Tensor, is_B: bool = True):
        """Sample a random sketch matrix based on the configured distribution."""
        if self.config.sketch_distribution == "gaussian":
            nn.init.normal_(weight, mean=0.0, std=1.0 / math.sqrt(self.r))
        elif self.config.sketch_distribution == "orthogonal":
            nn.init.orthogonal_(weight)
        elif self.config.sketch_distribution == "rademacher":
            weight.data = torch.sign(torch.randn_like(weight)) / math.sqrt(weight.shape[1])

    def _init_trainable_matrix(self, weight: torch.Tensor):
        """Initialize the trainable matrix."""
        if self.config.trainable_init == "zero":
            nn.init.zeros_(weight)
        elif self.config.trainable_init == "small_random":
            nn.init.normal_(weight, mean=0.0, std=0.01)

    def resample_and_reset(self):
        """
        Resample the sketch matrix and reset the trainable matrix.
        Called at the start of each chain iteration.
        """
        with torch.no_grad():
            if self.config.sketch_option == "left":
                self._sample_sketch_matrix(self.lora_B.weight, is_B=True)
                self._init_trainable_matrix(self.lora_A.weight)
            else:
                self._sample_sketch_matrix(self.lora_A.weight, is_B=False)
                self._init_trainable_matrix(self.lora_B.weight)

    def get_delta_weight(self) -> torch.Tensor:
        """Get the low-rank weight update: scaling * B @ A"""
        return (self.lora_B.weight @ self.lora_A.weight) * self.scaling

    def merge(self):
        """Merge the LoRA weights into the base weights."""
        if self.merged:
            warnings.warn("Already merged. Skipping.")
            return
        if self.r > 0:
            self.base_layer.weight.data += self.get_delta_weight()
            self.merged = True

    def unmerge(self):
        """Unmerge the LoRA weights from the base weights."""
        if not self.merged:
            warnings.warn("Not merged. Skipping.")
            return
        if self.r > 0:
            self.base_layer.weight.data -= self.get_delta_weight()
            self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        previous_dtype = x.dtype

        # Base forward
        result = self.base_layer(x)

        if self.disable_adapters or self.merged:
            return result

        # LoRA forward
        if self.r > 0:
            x = x.to(self.lora_A.weight.dtype)
            lora_out = self.lora_B(self.lora_A(self.lora_dropout(x))) * self.scaling
            result = result + lora_out

        return result.to(previous_dtype)


class RACLoRAModel(nn.Module):
    """
    RAC-LoRA Model wrapper that handles:
    - Injecting RACLoRALinear layers into the model
    - Chain iteration management (merge, resample, reset)
    """

    def __init__(self, model: nn.Module, config: RACLoRAConfig, adapter_name: str = "default"):
        super().__init__()

        self.model = model
        self.raclora_config = config  # Keep RAC-LoRA config separate
        self.adapter_name = adapter_name
        self.current_chain = 0

        # Preserve original model config for HuggingFace compatibility
        if hasattr(model, 'config'):
            self.config = model.config

        # Track which modules were replaced
        self.raclora_layers: Dict[str, RACLoRALinear] = {}

        # Inject adapters
        self._inject_adapters()

        # Handle modules_to_save
        self._setup_modules_to_save()

    def _inject_adapters(self):
        """Inject RACLoRA adapters into target modules."""
        target_modules = self.raclora_config.target_modules

        for name, module in list(self.model.named_modules()):
            if self._check_target_module(name, target_modules):
                if isinstance(module, nn.Linear):
                    self._replace_module(name, module)

    def _check_target_module(self, name: str, target_modules: List[str]) -> bool:
        """Check if a module should be replaced."""
        for target in target_modules:
            if name.endswith(target) or name.endswith(f".{target}"):
                return True
            # Support regex patterns
            if re.search(target, name):
                return True
        return False

    def _replace_module(self, name: str, module: nn.Linear):
        """Replace a linear module with RACLoRALinear."""
        raclora_layer = RACLoRALinear(module, self.raclora_config, self.adapter_name)

        # Navigate to parent and replace
        parts = name.split(".")
        parent = self.model
        for part in parts[:-1]:
            parent = getattr(parent, part)

        setattr(parent, parts[-1], raclora_layer)
        self.raclora_layers[name] = raclora_layer

    def _setup_modules_to_save(self):
        """Setup additional modules that should be trainable."""
        if self.raclora_config.modules_to_save:
            for name, module in self.model.named_modules():
                for save_name in self.raclora_config.modules_to_save:
                    if save_name in name:
                        for param in module.parameters():
                            param.requires_grad = True

    def merge_and_resample(self):
        """
        Merge current LoRA weights and resample for next chain iteration.
        This is the key operation in RAC-LoRA's chain.
        """
        for name, layer in self.raclora_layers.items():
            # Merge current weights into base
            layer.merge()
            layer.merged = False  # Reset for next iteration
            # Resample sketch and reset trainable
            layer.resample_and_reset()

        self.current_chain += 1

    def get_nb_trainable_parameters(self):
        """Get number of trainable parameters."""
        trainable_params = 0
        all_params = 0
        for param in self.model.parameters():
            all_params += param.numel()
            if param.requires_grad:
                trainable_params += param.numel()
        return trainable_params, all_params

    def print_trainable_parameters(self):
        """Print trainable parameters info."""
        trainable_params, all_params = self.get_nb_trainable_parameters()
        print(
            f"trainable params: {trainable_params:,} || "
            f"all params: {all_params:,} || "
            f"trainable%: {100 * trainable_params / all_params:.4f}"
        )

    def enable_adapter_layers(self):
        """Enable all adapter layers."""
        for layer in self.raclora_layers.values():
            layer.disable_adapters = False

    def disable_adapter_layers(self):
        """Disable all adapter layers."""
        for layer in self.raclora_layers.values():
            layer.disable_adapters = True

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        head_mask=None,
        inputs_embeds=None,
        labels=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        **kwargs
    ):
        # Filter out trainer-specific kwargs that the model doesn't expect
        kwargs.pop('num_items_in_batch', None)

        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            labels=labels,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.model, name)

    def save_pretrained(self, save_directory: str):
        """Save the adapter weights."""
        import os
        os.makedirs(save_directory, exist_ok=True)

        state_dict = {}
        for name, layer in self.raclora_layers.items():
            state_dict[f"{name}.lora_A.weight"] = layer.lora_A.weight
            state_dict[f"{name}.lora_B.weight"] = layer.lora_B.weight

        torch.save(state_dict, os.path.join(save_directory, "adapter_model.bin"))

        # Save config
        import json
        config_dict = {
            "r": self.raclora_config.r,
            "lora_alpha": self.raclora_config.lora_alpha,
            "lora_dropout": self.raclora_config.lora_dropout,
            "num_chains": self.raclora_config.num_chains,
            "sketch_option": self.raclora_config.sketch_option,
            "sketch_distribution": self.raclora_config.sketch_distribution,
            "target_modules": self.raclora_config.target_modules,
        }
        with open(os.path.join(save_directory, "adapter_config.json"), "w") as f:
            json.dump(config_dict, f, indent=2)


# Convenience alias
RACLoRALayer = RACLoRALinear
