"""Check that PyTorch is installed correctly and can use the NVIDIA GPU.

Usage:
    .venv\\Scripts\\python.exe scripts\\check_gpu.py
"""

import sys
import time

import torch
import torchvision


def main() -> int:
    print(f"Python      : {sys.version.split()[0]}")
    print(f"PyTorch     : {torch.__version__}")
    print(f"torchvision : {torchvision.__version__}")
    print(f"CUDA build  : {torch.version.cuda}")

    if not torch.cuda.is_available():
        print("RESULT      : FAIL - PyTorch cannot see a CUDA GPU.")
        return 1

    device = torch.device("cuda")
    name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"GPU         : {name}")
    print(f"Capability  : sm_{major}{minor}")
    print(f"GPU memory  : {total_gb:.1f} GB")
    print(f"Arch list   : {', '.join(torch.cuda.get_arch_list())}")
    print(f"cuDNN       : {torch.backends.cudnn.version()}")

    # Same calculation on CPU and GPU; results must match.
    torch.manual_seed(0)
    a = torch.randn(2048, 2048)
    b = torch.randn(2048, 2048)
    cpu_result = a @ b
    gpu_result = (a.to(device) @ b.to(device)).cpu()
    max_diff = (cpu_result - gpu_result).abs().max().item()
    print(f"Max diff    : {max_diff:.6f} (CPU vs GPU matrix multiply)")

    # A small convolution, the main building block of image models.
    conv = torch.nn.Conv2d(3, 16, kernel_size=3, padding=1).to(device)
    images = torch.randn(8, 3, 224, 224, device=device)
    out = conv(images)
    print(f"Conv output : {tuple(out.shape)}")

    # Rough speed comparison.
    big_a = torch.randn(4096, 4096)
    big_b = torch.randn(4096, 4096)
    start = time.perf_counter()
    _ = big_a @ big_b
    cpu_time = time.perf_counter() - start

    big_a_gpu, big_b_gpu = big_a.to(device), big_b.to(device)
    _ = big_a_gpu @ big_b_gpu  # warm-up
    torch.cuda.synchronize()
    start = time.perf_counter()
    _ = big_a_gpu @ big_b_gpu
    torch.cuda.synchronize()
    gpu_time = time.perf_counter() - start
    print(f"Speed       : CPU {cpu_time * 1000:.1f} ms, GPU {gpu_time * 1000:.1f} ms "
          f"(4096x4096 matrix multiply)")

    ok = max_diff < 0.1
    print(f"RESULT      : {'OK' if ok else 'FAIL'} - GPU is {'usable' if ok else 'giving wrong results'}.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
