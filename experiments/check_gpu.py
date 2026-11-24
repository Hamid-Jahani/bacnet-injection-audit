"""Diagnostic: is CUDA / torch / the GPU usable for acceleration?"""
from __future__ import annotations


def main() -> None:
    import torch

    print("torch version      :", torch.__version__)
    print("built with CUDA    :", torch.version.cuda)            # None => CPU-only build
    print("cuDNN version      :", torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None)
    avail = torch.cuda.is_available()
    print("cuda available     :", avail)
    print("device count       :", torch.cuda.device_count())

    if not avail:
        print("\n>>> GPU NOT usable. If torch shows '+cpu', reinstall a CUDA build, e.g.:")
        print("    uv pip install --reinstall-package torch --index-url https://download.pytorch.org/whl/cu126 torch")
        return

    i = torch.cuda.current_device()
    print("current device     :", i, torch.cuda.get_device_name(i))
    cap = torch.cuda.get_device_capability(i)
    print("compute capability :", f"{cap[0]}.{cap[1]}")
    props = torch.cuda.get_device_properties(i)
    print("total VRAM (GB)    :", round(props.total_memory / 1024**3, 2))
    print("multiprocessors    :", props.multi_processor_count)
    free, total = torch.cuda.mem_get_info(i)
    print("free / total VRAM  :", f"{free/1024**3:.2f} / {total/1024**3:.2f} GB")

    # real op on the GPU to confirm kernels run
    a = torch.randn(4096, 4096, device="cuda")
    b = torch.randn(4096, 4096, device="cuda")
    torch.cuda.synchronize()
    import time
    t = time.perf_counter()
    for _ in range(10):
        c = a @ b
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t) / 10
    print("matmul 4096^3      : OK  (%.1f GFLOP/s)" % (2 * 4096**3 / dt / 1e9))
    print("\n>>> GPU is usable.")


if __name__ == "__main__":
    main()
