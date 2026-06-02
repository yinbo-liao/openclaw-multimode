#!/usr/bin/env python3
"""Verify GPU environment for PaddleOCR acceleration.

Checks:
- PaddlePaddle CUDA compilation
- CUDA device availability
- GPU memory (via nvidia-smi if available)
- TensorRT support
- MKL-DNN support

Outputs structured JSON with all GPU details.
Exit code 0 if GPU is usable, 1 otherwise.

Usage:
    python scripts/check_gpu.py
    python scripts/check_gpu.py --json    (JSON output only)
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def check_nvidia_smi() -> dict:
    """Query nvidia-smi for GPU details."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version,cuda_version"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            lines = result.stdout.strip().split("\n")
            if len(lines) >= 2:  # Header + data
                fields = [f.strip() for f in lines[1].split(", ")]
                return {
                    "name": fields[0] if len(fields) > 0 else "unknown",
                    "memory_total_mb": fields[1] if len(fields) > 1 else "unknown",
                    "memory_free_mb": fields[2] if len(fields) > 2 else "unknown",
                    "driver_version": fields[3] if len(fields) > 3 else "unknown",
                    "cuda_version": fields[4] if len(fields) > 4 else "unknown",
                }
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return {"available": False}


def check_paddle_gpu() -> dict:
    """Check PaddlePaddle GPU capabilities."""
    result = {"paddle_available": False, "cuda_compiled": False, "cuda_available": False}

    try:
        import paddle
        result["paddle_available"] = True
        result["paddle_version"] = paddle.__version__
        result["cuda_compiled"] = paddle.is_compiled_with_cuda()

        if result["cuda_compiled"]:
            try:
                device = paddle.device.get_device()
                result["cuda_available"] = device.startswith("gpu")
                if result["cuda_available"]:
                    paddle.set_device("gpu")
                    result["gpu_count"] = paddle.device.cuda.device_count()
            except Exception as e:
                result["cuda_error"] = str(e)
    except ImportError:
        result["error"] = "PaddlePaddle not installed"

    return result


def check_tensorrt() -> dict:
    """Check TensorRT availability."""
    result = {"available": False}
    try:
        import tensorrt as trt
        result["available"] = True
        result["version"] = trt.__version__
    except ImportError:
        pass
    return result


def check_mkldnn() -> dict:
    """Check MKL-DNN (oneDNN) availability."""
    result = {"available": False}
    try:
        import paddle
        if hasattr(paddle, 'is_compiled_with_mkldnn'):
            result["available"] = paddle.is_compiled_with_mkldnn()
    except ImportError:
        pass
    return result


def main():
    parser = argparse.ArgumentParser(description="Check GPU environment for PaddleOCR")
    parser.add_argument("--json", action="store_true", help="JSON output only")
    args = parser.parse_args()

    results = {
        "paddle": check_paddle_gpu(),
        "nvidia_gpu": check_nvidia_smi(),
        "tensorrt": check_tensorrt(),
        "mkldnn": check_mkldnn(),
    }

    # Determine overall status
    paddle = results["paddle"]
    if not paddle["paddle_available"]:
        results["overall"] = "no_paddle"
    elif paddle["cuda_available"]:
        results["overall"] = "gpu_ready"
    elif paddle["cuda_compiled"]:
        results["overall"] = "cuda_compiled_no_device"
    else:
        results["overall"] = "cpu_only"

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print("=" * 50)
        print("GPU Environment Check for PaddleOCR")
        print("=" * 50)

        print(f"\nPaddlePaddle: {'✓' if paddle['paddle_available'] else '✗'}")
        if paddle.get("paddle_version"):
            print(f"  Version: {paddle['paddle_version']}")
        print(f"  CUDA Compiled: {'✓' if paddle['cuda_compiled'] else '✗'}")
        print(f"  CUDA Available: {'✓' if paddle.get('cuda_available') else '✗'}")

        nvidia = results["nvidia_gpu"]
        if "name" in nvidia:
            print(f"\nGPU: {nvidia['name']}")
            print(f"  Memory: {nvidia.get('memory_total_mb', 'N/A')}")
            print(f"  Driver: {nvidia.get('driver_version', 'N/A')}")
            print(f"  CUDA: {nvidia.get('cuda_version', 'N/A')}")
        else:
            print("\nGPU: Not detected via nvidia-smi")

        print(f"\nTensorRT: {'✓' if results['tensorrt']['available'] else '✗'}")
        print(f"MKL-DNN: {'✓' if results['mkldnn']['available'] else '✗'}")

        print(f"\nOverall: {results['overall'].upper()}")
        print("-" * 50)

    # Exit code
    sys.exit(0 if results["overall"] in ("gpu_ready", "cuda_compiled_no_device") else 1)


if __name__ == "__main__":
    main()
