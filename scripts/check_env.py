"""Check dependencies, GPU, optional GUI, and the selected model files."""

import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ego_stereo.models import FFS, GLOVE, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hands", action="store_true", help="Check the glove detector too"
    )
    parser.add_argument("--gui", action="store_true", help="Check Tk and the display")
    parser.add_argument(
        "--cpu", action="store_true", help="SGBM only, skip CUDA and weights"
    )
    args = parser.parse_args()
    if args.cpu and args.hands:
        parser.error("--hands requires CUDA")
    print("Python", sys.version.split()[0], sys.executable)
    errors = []

    def check(name, probe):
        try:
            detail = probe()
            print("[OK]", name, detail or "")
        except Exception as exc:
            print("[FAIL]", name, str(exc))
            errors.append(name)

    def gpu():
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("请检查 nvidia-smi 和 PyTorch CUDA 版本")
        torch.ones(1, device="cuda").sum().item()
        return f"{torch.cuda.get_device_name()} (torch {torch.__version__}, CUDA {torch.version.cuda})"

    def gui():
        import tkinter as tk

        root = tk.Tk()
        root.withdraw()
        root.destroy()

    modules = [
        "numpy",
        "scipy",
        "cv2",
        "av",
        "mcap.reader",
        "mcap_protobuf.decoder",
        "open3d",
        "pyarrow",
        "rerun",
        "rerun_cli",
    ]
    if not args.cpu:
        modules += ["torchvision", "timm", "omegaconf", "core.foundation_stereo"]
    if args.hands:
        modules.append("ultralytics")
    for module in modules:
        check(
            module,
            lambda name=module: getattr(
                importlib.import_module(name), "__version__", ""
            ),
        )
    if args.gui:
        check("Tk", gui)
    if not args.cpu:
        check("CUDA", gpu)
        check("FFS SHA256", lambda: verify(FFS))
    if args.hands:
        check("YOLO SHA256", lambda: verify(GLOVE))
    if errors:
        raise SystemExit("检查未通过，请查看 README。失败项为 " + ", ".join(errors))


if __name__ == "__main__":
    main()
