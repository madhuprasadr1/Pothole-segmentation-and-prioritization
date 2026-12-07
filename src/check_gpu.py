"""Step 0: verify that PyTorch sees your CUDA GPU (e.g. RTX 2050/3050) and Ultralytics is installed."""
import sys


def main():
    import torch

    print(f"Python      : {sys.version.split()[0]}")
    print(f"PyTorch     : {torch.__version__}  (CUDA build: {torch.version.cuda})")
    ok = torch.cuda.is_available()
    print(f"CUDA usable : {ok}")
    if ok:
        p = torch.cuda.get_device_properties(0)
        print(f"GPU         : {p.name}  |  VRAM {p.total_memory / 1024 ** 3:.1f} GB")
        x = torch.randn(1024, 1024, device="cuda")
        print("GPU matmul test OK:", float((x @ x).mean()) == float((x @ x).mean()))
    else:
        print("\n!! CUDA not available. You probably installed the CPU build of PyTorch.")
        print("   Re-install the CUDA build from https://pytorch.org/get-started/locally/ (see README step 3).")
    try:
        import ultralytics

        print(f"Ultralytics : {ultralytics.__version__}")
    except Exception as e:  # noqa: BLE001
        print("Ultralytics import failed:", e)


if __name__ == "__main__":
    main()
