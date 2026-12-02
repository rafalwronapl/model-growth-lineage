"""FP32 layer execution with CPU activations, KV tensors, and readouts."""
from pathlib import Path

import torch

from atlas.decomp_pron_llama import StreamL


class DeviceStream(StreamL):
    def __init__(self, path: Path, device: str):
        super().__init__(path)
        self.device = torch.device(device)
        self.layer.to(self.device, dtype=torch.float32)
        self.rot.to(self.device)

    def cossin(self, length):
        if length not in self.cs:
            x = torch.zeros(1, 1, self.d, device=self.device)
            positions = torch.arange(length, device=self.device)[None]
            cos, sin = self.rot(x, positions)
            self.cs[length] = cos[0], sin[0]
        return self.cs[length]

    def step_full(self, x):
        result = super().step_full(x.to(self.device))
        if self.want:
            self.cap = self.cap.cpu()
        if self.wantkv:
            self.kv = [tensor.cpu() for tensor in self.kv]
        return result.cpu()

    def step_last(self, x, keys, values, length, frozen=None, bvar=None):
        mask = None if frozen is None else frozen.to(self.device)
        variances = None if bvar is None else {
            name: tensor.to(self.device) for name, tensor in bvar.items()
        }
        return tuple(tensor.cpu() for tensor in super().step_last(
            x.to(self.device), keys.to(self.device), values.to(self.device),
            length, mask, variances,
        ))


def use_fp32(device):
    torch.set_float32_matmul_precision("highest")
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
