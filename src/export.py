"""Optional: export the trained model for faster / edge inference.

  python src/export.py --format engine --half     # TensorRT (fastest on NVIDIA GPU; Windows needs TensorRT installed)
  python src/export.py --format onnx              # portable (ONNX Runtime, Jetson, CPU)
Then run infer_video.py with --weights weights/pothole_seg_best.engine
"""
import argparse

from utils import ROOT, device_arg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "weights" / "pothole_seg_best.pt"))
    ap.add_argument("--format", default="onnx", choices=["onnx", "engine", "openvino", "tflite"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    from ultralytics import YOLO

    print("Exported:", YOLO(a.weights).export(format=a.format, imgsz=a.imgsz, half=a.half, device=device_arg(a.device)))


if __name__ == "__main__":
    main()
