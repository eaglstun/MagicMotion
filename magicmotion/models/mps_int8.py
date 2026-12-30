"""Optional weight-only INT8 storage for CogVideoX denoising projections."""

import torch
from torch import nn
from torch.nn import functional as F


class Int8Linear(nn.Module):
    """Store one symmetric scale per 64 weights and unpack only for this call."""

    group_size = 64

    @torch.no_grad()
    def __init__(self, linear):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        if linear.weight.dtype != torch.bfloat16 or self.in_features % self.group_size:
            raise ValueError("Expected BF16 weights with complete groups of 64")
        # Conversion runs on CPU before placement. Reuse the FP32 scratch
        # space without modifying the original memory-mapped checkpoint.
        groups = linear.weight.float().reshape(-1, self.group_size)
        scale = groups.abs().amax(dim=1, keepdim=True).div_(127)
        scale.masked_fill_(scale == 0, 1)
        groups.div_(scale).round_().clamp_(-127, 127)
        # Accelerate's sequential CPU offload can leave buffers resident.
        # Keep both tensors as frozen parameters so they move together.
        self.weight = nn.Parameter(
            groups.to(torch.int8).view_as(linear.weight), requires_grad=False
        )
        self.scale = nn.Parameter(scale, requires_grad=False)
        self.bias = linear.bias
        self.training = linear.training

    def unpack(self):
        groups = self.weight.view(-1, self.group_size)
        return groups.float().mul_(self.scale).bfloat16().view_as(self.weight)

    def forward(self, x):
        return F.linear(x, self.unpack(), self.bias)


def quantize_denoisers(pipe):
    """Pack the attention and FF projections before Accelerate installs hooks."""
    projections = {
        "attn1.to_q",
        "attn1.to_k",
        "attn1.to_v",
        "attn1.to_out.0",
        "ff.net.0.proj",
        "ff.net.2",
    }
    count = 0
    for model in (pipe.controlnet, pipe.transformer):
        for block in model.transformer_blocks:
            for path, layer in block.named_modules():
                if (
                    path in projections
                    and type(layer) is nn.Linear
                    and layer.weight.device.type == "cpu"
                    and layer.weight.dtype == torch.bfloat16
                    and layer.in_features % Int8Linear.group_size == 0
                    and not layer._forward_hooks
                    and not layer._forward_pre_hooks
                    and not hasattr(layer, "_hf_hook")
                ):
                    parent, name = path.rsplit(".", 1)
                    setattr(block.get_submodule(parent), name, Int8Linear(layer))
                    count += 1
    return count
