import importlib.metadata
import os
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def environment_info():
    import torch

    packages = {}
    for name in ("torch", "transformers", "accelerate", "huggingface_hub", "safetensors", "PyYAML", "bitsandbytes"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    gpus = []
    for index in range(torch.cuda.device_count()):
        with torch.cuda.device(index):
            free, total = torch.cuda.mem_get_info()
            gpus.append({
                "index": index,
                "name": torch.cuda.get_device_name(index),
                "total_memory_bytes": total,
                "free_memory_bytes": free,
                "compute_capability": list(torch.cuda.get_device_capability(index)),
                "bf16_supported": torch.cuda.is_bf16_supported(including_emulation=False),
            })
    return {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "python_prefix": sys.prefix,
        "packages": packages,
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda_version": torch.version.cuda,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "gpus": gpus,
        "disk_free_bytes": shutil.disk_usage(PROJECT_ROOT).free,
    }
