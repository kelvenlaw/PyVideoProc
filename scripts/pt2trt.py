import argparse
import json
import os
import sys

import torch


def detect_backend() -> str:
    # ROCm builds expose HIP version here; otherwise prefer CUDA path.
    return "amd" if getattr(torch.version, "hip", None) else "cuda"


def parser_args() -> argparse.Namespace:
    print("""
==========================================================================
🚀 Ultralytics YOLO to TensorRT Conversion Script
   
   --weights  : Path to Ultralytics YOLO model (.pt)
   --fp16     : Enable FP16 precision. Default: False
   --device   : CUDA Device. Default: cuda:0
===========================================================================
          """)

    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", "--w", dest="weights", type=str, required=True)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--format",
        type=str,
        default="auto",
        choices=["auto", "engine", "onnx"],
        help="Export format. auto: engine on CUDA+TensorRT, onnx on ROCm.",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parser_args()
    backend = detect_backend()
    export_format = args.format
    if export_format == "auto":
        export_format = "onnx" if backend == "amd" else "engine"

    if args.device == "auto":
        if torch.cuda.is_available():
            args.device = "cuda:0"
        else:
            args.device = "cpu"

    print("==> Check Environment")

    tensorrt = None
    if export_format == "engine":
        if backend == "amd":
            raise RuntimeError(
                "ROCm/AMD backend does not support TensorRT engine export. "
                "Use '--format onnx' or keep '--format auto'."
            )
        try:
            import tensorrt as trt  # type: ignore

            tensorrt = trt
        except Exception as e:
            raise RuntimeError(
                "TensorRT is required for '--format engine' but is not available."
            ) from e

    print(
        f"[\033[92mINFO\033[0m] Python: {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    )
    print(f"       Torch: {torch.__version__}")
    print(f"       CUDA: {torch.version.cuda}")
    print(f"       HIP: {getattr(torch.version, 'hip', None)}")
    print(
        f"       GPU Devices: {[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}"
    )
    print(f"       Backend: {backend}")
    print(f"       Export format: {export_format}")
    print(f"       Tensorrt: {tensorrt.__version__ if tensorrt else 'N/A'}")

    print("\n==> Get Class Names")

    from ultralytics import YOLO

    pt_model = YOLO(args.weights)

    print(f"[\033[92mINFO\033[0m] {pt_model.names}")
    json_str = json.dumps(pt_model.names, ensure_ascii=False)
    with open("class_names.json", "w", encoding="utf-8") as file:
        file.write(json_str)

    f0 = args.weights[:-3]

    if export_format == "engine":
        if args.fp16:
            f = f"{f0}_1x3x576x1024_fp16.engine"
        else:
            f = f"{f0}_1x3x576x1024_fp32.engine"
    else:
        # Ultralytics default ONNX export filename is <weights_basename>.onnx
        f = f"{f0}.onnx"

    if not os.path.exists(f):
        print("\n==> Exporting Model")

        print("[\033[92mINFO\033[0m] Args Parameters:")
        print(f"       - weights: {args.weights}")
        print(f"       - fp16:    {args.fp16}")
        print(f"       - device:  {args.device}")
        print(f"       - format:  {export_format}")

        pt_model.export(
            format=export_format,
            batch=1,
            imgsz=(576, 1024),
            half=args.fp16,
            workspace=None,
            device=torch.device(args.device),
        )

        if export_format == "engine":
            os.rename(f0 + ".engine", f)

    if export_format != "engine":
        print(
            f"[\033[92mINFO\033[0m] Export completed: {f}. "
            "Skipping TensorRT/pvp alignment check for non-engine export."
        )
        sys.exit(0)

    import cv2

    img_bgr = cv2.imread("assets/zidane.jpg")
    img_bgr = cv2.resize(img_bgr, (1024, 576))

    # ultralytics
    trt_model = YOLO(f, task="detect")
    results = trt_model.predict(
        img_bgr, device=torch.device(args.device), half=args.fp16, imgsz=(576, 1024)
    )
    for r in results:
        trt_bboxes = r.boxes.xyxy.cpu().numpy()

    # our
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import pvp

    img_bgr = torch.as_tensor(img_bgr.copy(), device=torch.device(args.device))
    our_model = pvp.Yolo26DetTRT(engine_path=f, conf_thres=0.25, device_id=0)
    our_bboxes = our_model(img_bgr)[:, :4].cpu().numpy()

    print(f"==> trt_bboxes:\n {trt_bboxes}")
    print(f"==> our_bboxes:\n {our_bboxes}")
