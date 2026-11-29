"""Check CPU PyTorch/autograd and record the environment; does not train a model."""
from pathlib import Path
import json
import os
import platform
import sys

import numpy as np
import sklearn
import torch


def main():
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "config/training.json").read_text(encoding="utf-8"))
    torch.set_num_threads(config["torch_num_threads"])
    if torch.version.cuda is not None:
        raise RuntimeError("Expected the CPU-only PyTorch build for this checkpoint.")

    # A small arithmetic/gradient check, not a model benchmark or training result.
    values = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    values.square().sum().backward()
    torch.testing.assert_close(values.grad, 2 * values.detach())

    available_cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    memory_gib = None
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text().splitlines():
            if line.startswith("MemTotal:"):
                memory_gib = round(int(line.split()[1]) / 1024**2, 2)
                break
    report = {
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pytorch": str(torch.__version__),
        "scikit_learn": sklearn.__version__,
        "cuda_build": torch.version.cuda,
        "available_logical_cpus": available_cpus,
        "memory_visible_to_linux_gib": memory_gib,
        "torch_num_threads": torch.get_num_threads(),
        "cpu_autograd_check": "passed",
        "model_training_performed": False
    }
    output = root / "results/training-environment.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("OK: CPU PyTorch and gradients work. No model training was performed.")
    print("Wrote results/training-environment.json")


if __name__ == "__main__":
    main()
