import math

import torch
import torch.nn.functional as F
from torch import nn


class LoRALayerBase:
    def __init__(self, rank, alpha, dropout=0.0, use_rslora=False):
        self.rank = rank
        self.alpha = alpha
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.use_rslora = use_rslora

        self.scaling = (
            self.alpha / self.rank**0.5 if use_rslora else self.alpha / self.rank
        )

    def _load_pretrained_weights(self, state_dict):
        self.weight.data = state_dict["weight"]
        if "bias" in state_dict and self.bias is not None:
            self.bias.data = state_dict["bias"]


class LoRALinear(nn.Linear, LoRALayerBase):
    def __init__(
        self,
        in_features,
        out_features,
        bias=True,
        rank=8,
        alpha=8,
        dropout=0.0,
        use_rslora=False,
        **kwargs,
    ):
        nn.Linear.__init__(self, in_features, out_features, bias=bias, **kwargs)
        LoRALayerBase.__init__(self, rank, alpha, dropout, use_rslora)

        self.weight.requires_grad = False  # Freeze the original weights

        self.lora_A = nn.Parameter(torch.zeros(in_features, rank))
        self.lora_B = nn.Parameter(torch.zeros(rank, out_features))

        # Initialize the LoRA weights
        nn.init.kaiming_uniform_(
            self.lora_A, a=math.sqrt(5)
        )  # Based on the Microsoft implementation
        nn.init.zeros_(self.lora_B)

    def _merge_weights(self):
        merged_weight = (
            self.weight.data + self.scaling * (self.lora_A @ self.lora_B).T
        )  # W'

        state_dict = {"weight": merged_weight}
        if self.bias is not None:
            state_dict["bias"] = self.bias

        merged_linear = nn.Linear(
            self.in_features, self.out_features, bias=(self.bias is not None)
        )
        merged_linear.load_state_dict(state_dict)

        return merged_linear

    def forward(self, x):
        orig_layer_out = F.linear(x, self.weight, self.bias)
        lora_mult = (self.lora_A @ self.lora_B) * self.scaling
        lora_out = self.dropout(x) @ lora_mult
        return orig_layer_out + lora_out


class LoRAEmbedding(nn.Embedding, LoRALayerBase):
    def __init__(
        self,
        num_embeddings,
        embedding_dim,
        rank=8,
        alpha=8,
        dropout=0.0,
        use_rslora=True,
        **kwargs,
    ):
        nn.Embedding.__init__(self, num_embeddings, embedding_dim, **kwargs)
        LoRALayerBase.__init__(self, rank, alpha, dropout, use_rslora)

        self.weight.requires_grad = False  # freeze embedding

        self.lora_A = nn.Parameter(torch.zeros(num_embeddings, rank))
        self.lora_B = nn.Parameter(torch.zeros(rank, embedding_dim))

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def _merge_weights(self):
        merged_weight = self.weight.data + self.scaling * (self.lora_A @ self.lora_B)
        state_dict = {"weight": merged_weight}
        merged_emb = nn.Embedding(self.num_embeddings, self.embedding_dim)
        merged_emb.load_state_dict(state_dict)
        return merged_emb

    def forward(self, x):
        orig_layer_out = F.embedding(
            x,
            self.weight,
            self.padding_idx,
            self.max_norm,
            self.norm_type,
            self.scale_grad_by_freq,
            self.sparse,
        )

        lora_A_out = F.embedding(
            x,
            self.lora_A,
            self.padding_idx,
            self.max_norm,
            self.norm_type,
            self.scale_grad_by_freq,
            self.sparse,
        )

        lora_out = (lora_A_out @ self.lora_B) * self.scaling
        return orig_layer_out + lora_out


class LoRAConv2d(nn.Conv2d, LoRALayerBase):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        bias=True,
        rank=8,
        alpha=8,
        dropout=0.0,
        use_rslora=True,
        **kwargs,
    ):
        nn.Conv2d.__init__(
            self,
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            bias,
            **kwargs,
        )
        LoRALayerBase.__init__(self, rank, alpha, dropout, use_rslora)

        self.weight.requires_grad = False  # freeze

        self.lora_A = nn.Parameter(torch.zeros(rank, in_channels, *self.kernel_size))
        self.lora_B = nn.Parameter(torch.zeros(rank, out_channels))

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def _merge_weights(self):
        lora_A_flatten = self.lora_A.flatten(
            1
        )  # Shape: (rank, in_channels * kernel_size[0] * kernel_size[1])
        lora_mult = (
            self.lora_B.T @ lora_A_flatten * self.scaling
        )  # Shape: (out_channels, in_channels * kernel_size[0] * kernel_size[1])
        lora_mult = lora_mult.reshape(
            self.out_channels, self.in_channels, *self.kernel_size
        )  # Reshape to (out_channels, in_channels, kernel_size[0], kernel_size[1])
        merged_weight = self.weight.data + lora_mult

        merged_conv = nn.Conv2d(
            self.in_channels,
            self.out_channels,
            self.kernel_size,
            self.stride,
            self.padding,
            bias=(self.bias is not None),
        )

        state_dict = {"weight": merged_weight}
        if self.bias is not None:
            state_dict["bias"] = self.bias

        merged_conv.load_state_dict(state_dict)
        return merged_conv

    def forward(self, x):
        orig_layer_out = F.conv2d(x, self.weight, self.bias, self.stride, self.padding)
        lora_A_out = F.conv2d(x, self.lora_A, None, self.stride, self.padding)
        lora_A_out = lora_A_out.permute(
            0, 2, 3, 1
        )  # Change to (batch_size, height, width, rank)
        lora_out = (
            self.dropout(lora_A_out) @ self.lora_B * self.scaling
        )  # Shape: (batch_size, height, width, out_channels)
        lora_out = lora_out.permute(
            0, 3, 1, 2
        )  # Change back to (batch_size, out_channels, height, width)
        return orig_layer_out + lora_out


class LoRAConv1D(nn.Module, LoRALayerBase):
    def __init__(
        self, nx, nf, rank=8, alpha=8, dropout=0.0, use_rslora=False, **kwargs
    ):
        nn.Module.__init__(self)
        LoRALayerBase.__init__(self, rank, alpha, dropout, use_rslora)

        self.nx = nx
        self.nf = nf
        self.weight = nn.Parameter(torch.empty(nx, nf))
        self.bias = nn.Parameter(torch.zeros(nf))

        self.weight.requires_grad = False

        self.lora_A = nn.Parameter(torch.zeros(nx, rank))
        self.lora_B = nn.Parameter(torch.zeros(rank, nf))

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def _load_pretrained_weights(self, state_dict):
        self.weight.data = state_dict["weight"]
        if "bias" in state_dict:
            self.bias.data = state_dict["bias"]

    def _merge_weights(self):
        merged_weight = self.weight.data + (self.lora_A @ self.lora_B) * self.scaling
        self.weight.data = merged_weight
        return self

    def forward(self, x):
        size_out = x.size()[:-1] + (self.nf,)
        orig_out = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        lora_mult = (self.lora_A @ self.lora_B) * self.scaling
        lora_out = torch.mm(self.dropout(x).view(-1, x.size(-1)), lora_mult)
        return (orig_out + lora_out).view(size_out)
