from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Optional, Union

import yaml


@dataclass
class LoRAConfig:
    rank: int = 8
    alpha: int = 8
    dropout: float = 0.0
    use_rslora: bool = False
    bias: Literal["none", "all", "lora_only"] = (
        "none"  # Options for bias in LoRA layers
    )
    target_modules: Optional[Union[list[str], str]] = None
    exclude_modules: Optional[Union[list[str], str]] = None
    loss_type: str = "ForCausalLM"

    # Training parameters
    model_name: str = "distilgpt2"
    learning_rate: float = 5e-4
    batch_size: int = 32
    num_epochs: int = 3
    weight_decay: float = 0.01
    warmup_steps: int = 0
    max_length: int = 128
    output_dir: str = "outputs"
    seed: int = 42

    def __post_init__(self):
        """Cast fields to correct types to handle string inputs from YAML."""
        self.rank = int(self.rank)
        self.alpha = int(self.alpha)
        self.dropout = float(self.dropout)
        self.learning_rate = float(self.learning_rate)
        self.batch_size = int(self.batch_size)
        self.num_epochs = int(self.num_epochs)
        self.weight_decay = float(self.weight_decay)
        self.warmup_steps = int(self.warmup_steps)
        self.max_length = int(self.max_length)
        if isinstance(self.target_modules, str):
            self.target_modules = [self.target_modules]
        if isinstance(self.exclude_modules, str):
            self.exclude_modules = [self.exclude_modules]

    def save_yaml(self, path: Union[str, Path]):
        """Save configuration to a YAML file."""
        with open(path, "w") as f:
            yaml.dump(asdict(self), f, default_flow_style=False)

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "LoRAConfig":
        """Load configuration from a YAML file."""
        with open(path, "r") as f:
            config_dict = yaml.safe_load(f)
        return cls(**config_dict)
