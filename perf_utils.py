# -*- coding: utf-8 -*-
"""
训练效率 / 模型规模 / 显存占用
"""

import json
import torch

def count_nonpad_tokens(x: torch.Tensor, pad_id: int) -> int:
    return int((x != pad_id).sum().item())

def model_num_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def model_size_mb(model) -> float:
    total = 0
    for p in model.parameters():
        total += p.numel() * p.element_size()
    return total / (1024 ** 2)

def reset_gpu_peak_mem():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

def gpu_peak_mem_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024 ** 2)

def get_hw_info() -> dict:
    return {
        "pytorch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
        "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }

def save_json(obj: dict, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
