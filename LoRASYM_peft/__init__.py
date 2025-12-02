# Keep original imports working (for peft 0.5.0)
try:
    from .local_lorasym_all import LoRASYMConfig, LoRASYMModel, LoRASYMLayer
    from .local_peft_model_all import (
        PeftModel_local,
        PeftModelForSequenceClassification_local,
        PeftModelForCausalLM_local,
    )
except ImportError:
    pass  # Will fail if peft version incompatible

# RAC-LoRA imports (standalone, works with any peft version)
from .raclora import (
    RACLoRAConfig,
    RACLoRAModel,
    RACLoRALinear,
    SketchOption,
    SketchDistribution,
)
from .raclora_trainer import (
    RACLoRATrainer,
    RACLoRACallback,
    train_raclora,
    train_raclora_manual,
)
