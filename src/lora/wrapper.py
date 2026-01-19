import torch
from torch import nn

from lora.config import LoRAConfig
from lora.layers import LoRAConv1D, LoRAConv2d, LoRAEmbedding, LoRALinear


class LoRAModelWrapper(nn.Module):
    def __init__(self, model: nn.Module, config: LoRAConfig):
        super(LoRAModelWrapper, self).__init__()
        self.model = model
        self.config = config

        if self.config.target_modules is None:
            self.config.target_modules = []
        elif isinstance(self.config.target_modules, str):
            self.config.target_modules = [self.config.target_modules]

        if self.config.exclude_modules is None:
            self.config.exclude_modules = []
        elif isinstance(self.config.exclude_modules, str):
            self.config.exclude_modules = [self.config.exclude_modules]

        orig_trainable_params = self._compute_trainable_params()

        self._disable_all_grads()
        self._apply_lora_layers(self.model)
        self._toggle_bias_grads()

        lora_trainable_params = self._compute_trainable_params()

        print(f"Original trainable parameters: {orig_trainable_params:,}")
        print(f"LoRA trainable parameters: {lora_trainable_params:,}")
        print(
            f"Trainable proportion: {round(lora_trainable_params * 100 / orig_trainable_params, 4)}%"
        )

    def forward(self, *args, **kwargs):
        # Simply forward the call to the underlying model
        return self.model(*args, **kwargs)

    def _target_module_name_check(self, name):
        for target_module in self.config.target_modules:
            if target_module in name:
                return True
        return False

    def _exclude_module_name_check(self, name):
        for exclude_module in self.config.exclude_modules:
            if exclude_module in name:
                return True
        return False

    def _compute_trainable_params(self):
        # Compute the number of trainable parameters in the model
        total_params = 0
        for param in self.parameters():  # Use self.parameters() to include LoRA weights
            if param.requires_grad:
                total_params += param.numel()
        return total_params

    def _disable_all_grads(self):
        # Freeze all the parameters in the model except the ones in exclude_modules
        for name, param in self.model.named_parameters():
            if not self._exclude_module_name_check(name):
                param.requires_grad = False

    def _apply_lora_layers(self, module):
        # Recursively apply LoRA layers to the target modules in the model
        for name, child in module.named_children():
            # Check if the module is in the target modules
            if self._target_module_name_check(name):
                # Replace Linear with LoRA versions
                if isinstance(child, nn.Linear):
                    lora_layer = LoRALinear(
                        in_features=child.in_features,
                        out_features=child.out_features,
                        bias=(child.bias is not None),
                        rank=self.config.rank,
                        alpha=self.config.alpha,
                        dropout=self.config.dropout,
                        use_rslora=self.config.use_rslora,
                    )
                    lora_layer._load_pretrained_weights(child.state_dict())
                    setattr(module, name, lora_layer)

                # Replace Embedding with LoRA versions
                elif isinstance(child, nn.Embedding):
                    lora_layer = LoRAEmbedding(
                        num_embeddings=child.num_embeddings,
                        embedding_dim=child.embedding_dim,
                        rank=self.config.rank,
                        alpha=self.config.alpha,
                        dropout=self.config.dropout,
                        use_rslora=self.config.use_rslora,
                    )
                    lora_layer._load_pretrained_weights(child.state_dict())
                    setattr(module, name, lora_layer)

                # Replace Conv2d with LoRA versions
                elif isinstance(child, nn.Conv2d):
                    lora_layer = LoRAConv2d(
                        in_channels=child.in_channels,
                        out_channels=child.out_channels,
                        kernel_size=child.kernel_size,
                        stride=child.stride,
                        padding=child.padding,
                        bias=(child.bias is not None),
                        rank=self.config.rank,
                        alpha=self.config.alpha,
                        dropout=self.config.dropout,
                        use_rslora=self.config.use_rslora,
                    )
                    lora_layer._load_pretrained_weights(child.state_dict())
                    setattr(module, name, lora_layer)

                # Replace Conv1D (transformers version used in GPT-2)
                elif child.__class__.__name__ == "Conv1D":
                    # GPT-2's Conv1D has attributes nx (in) and nf (out)
                    lora_layer = LoRAConv1D(
                        nx=child.nx,
                        nf=child.nf,
                        rank=self.config.rank,
                        alpha=self.config.alpha,
                        dropout=self.config.dropout,
                        use_rslora=self.config.use_rslora,
                    )
                    lora_layer._load_pretrained_weights(child.state_dict())
                    setattr(module, name, lora_layer)

            # Recurse into child modules
            if len(list(child.children())) > 0 and not self._exclude_module_name_check(
                name
            ):
                self._apply_lora_layers(child)

    def _toggle_bias_grads(self):
        # Toggle the gradients of bias parameters in the model
        for name, param in self.model.named_parameters():
            if not self._exclude_module_name_check(name):
                if ".bias" in name:
                    if self.config.bias == "none":
                        param.requires_grad = False
                    elif self.config.bias == "all":
                        param.requires_grad = True
                    elif (
                        self.config.bias == "lora_only"
                        and self._target_module_name_check(name)
                    ):
                        param.requires_grad = True

    def _merge_weights(self, module):
        for name, child in module.named_children():
            if isinstance(child, (LoRALinear, LoRAEmbedding, LoRAConv2d, LoRAConv1D)):
                merged_layer = child._merge_weights()
                setattr(module, name, merged_layer)

            if len(list(child.children())) > 0:
                self._merge_weights(child)

    def save_model(self, path, merge_weights=False):
        def _detach_cpu(param):
            return param.detach().cpu()

        if merge_weights:
            # Merge the weights of LoRA layers into the original model
            self._merge_weights(self.model)
            state_dict = {
                name.replace("model.", ""): _detach_cpu(param)
                for (name, param) in self.named_parameters()
            }
        else:
            state_dict = {
                name: _detach_cpu(param)
                for (name, param) in self.named_parameters()
                if param.requires_grad
            }

        torch.save(state_dict, path)
    def load_model(self, path: str):
        """Load LoRA weights from a checkpoint."""
        state_dict = torch.load(path, map_location="cpu")
        # Handle the case where the state_dict might have 'model.' prefix
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("model."):
                new_state_dict[k[6:]] = v
            else:
                new_state_dict[k] = v

        # Load the state dict into the underlying model (which has the LoRA layers)
        self.model.load_state_dict(
            new_state_dict, strict=False
        )
        print(f"Loaded LoRA weights from {path}")
