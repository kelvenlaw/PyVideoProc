import os
import time

import supervision as sv
import torch
import torch.multiprocessing as mp


def detect_backend(requested_backend: str) -> str:
    backend = (requested_backend or "auto").lower()
    if backend not in {"auto", "cuda", "amd"}:
        raise ValueError(f"Unsupported backend: {requested_backend}")

    if backend in {"cuda", "amd"}:
        return backend

    # auto: prefer CUDA/TensorRT path when pvp extension is importable.
    try:
        import pvp  # noqa: F401

        return "cuda"
    except Exception:
        return "amd"


class Pipeline(mp.Process):
    def __init__(
        self,
        gpu,
        input_url,
        output_url,
        backend="auto",
        det_model_path="./yolo11n.pt",
    ):
        super().__init__()
        self.gpu = gpu
        self.input_url = input_url
        self.output_url = output_url
        self.backend = backend
        self.det_model_path = det_model_path

        if detect_backend(backend) == "cuda":
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)

    def run(self):
        selected_backend = detect_backend(self.backend)
        print(
            f"[{time.strftime('%m/%d/%Y-%H:%M:%S', time.localtime())}] "
            f"Pipeline backend={selected_backend}, input={self.input_url}"
        )
        if selected_backend == "cuda":
            self._run_cuda()
        else:
            self._run_amd()

    def _make_annotators(self):
        return sv.ByteTrack(), sv.BoxAnnotator(), sv.LabelAnnotator(), sv.TraceAnnotator()

    def _annotate(self, frame_bgr, tracker_results, box_annotator, label_annotator, trace_annotator):
        labels = [
            f"#{tracker_id} {class_id}"
            for tracker_id, class_id in zip(tracker_results.tracker_id, tracker_results.class_id)
        ]
        annotated_frame = box_annotator.annotate(scene=frame_bgr, detections=tracker_results)
        annotated_frame = trace_annotator.annotate(scene=annotated_frame, detections=tracker_results)
        annotated_frame = label_annotator.annotate(
            scene=annotated_frame,
            detections=tracker_results,
            labels=labels,
        )
        return annotated_frame

    def _run_cuda(self):
        import pvp

        decoder = pvp.Decoder(
            self.input_url,
            enable_frame_skip=False,
            output_width=1024,
            output_height=576,
            enable_auto_reconnect=True,
            reconnect_delay_ms=10000,
            max_reconnects=0,
            open_timeout_ms=5000,
            read_timeout_ms=5000,
            buffer_size=4 * 1024 * 1024,
            max_delay_ms=200,
            reorder_queue_size=32,
            decoder_threads=2,
            surfaces=2,
        )

        encoder = pvp.Encoder(
            output_url=self.output_url,
            width=decoder.get_width(),
            height=decoder.get_height(),
            fps=25,
            codec="libx264",
            bitrate=1000000,
        )

        det = pvp.Yolo26DetTRT(
            engine_path="./yolo26n_1x3x576x1024_fp16.engine",
            conf_thres=0.25,
        )

        tracker, box_annotator, label_annotator, trace_annotator = self._make_annotators()

        frame_count = 0
        sum_wait = 0
        sum_det = 0
        sum_track = 0
        sum_draw = 0
        sum_encode = 0

        try:
            while True:
                t0 = time.time()
                try:
                    frame, pts = decoder.next_frame()
                except Exception as e:
                    print(f"Error: {e}")
                    continue

                if pts < 0 or frame.numel() == 0:
                    break

                t1 = time.time()
                det_results = det(frame)
                t2 = time.time()

                det_results = det_results.cpu().numpy()
                det_results = sv.Detections(
                    xyxy=det_results[:, :4],
                    confidence=det_results[:, 4],
                    class_id=det_results[:, 5].astype(int),
                )
                tracker_results = tracker.update_with_detections(det_results)
                t3 = time.time()

                annotated_frame = self._annotate(
                    frame.cpu().numpy(),
                    tracker_results,
                    box_annotator,
                    label_annotator,
                    trace_annotator,
                )
                t4 = time.time()

                encoder.encode(torch.from_numpy(annotated_frame), pts)
                t5 = time.time()

                frame_count += 1
                sum_wait += t1 - t0
                sum_det += t2 - t1
                sum_track += t3 - t2
                sum_draw += t4 - t3
                sum_encode += t5 - t4

                if frame_count == 1000:
                    print(
                        f"[{time.strftime('%m/%d/%Y-%H:%M:%S', time.localtime())}] Pipeline: {self.input_url}, "
                        f"Det: {sum_det:.2f}ms, "
                        f"Track: {sum_track:.2f}ms, "
                        f"Draw: {sum_draw:.2f}ms, "
                        f"Encode: {sum_encode:.2f}ms, "
                        f"Wait: {sum_wait:.2f}ms "
                    )
                    frame_count = 0
                    sum_wait = 0
                    sum_det = 0
                    sum_track = 0
                    sum_draw = 0
                    sum_encode = 0
        finally:
            encoder.finish()

    def _run_amd(self):
        import cv2
        from ultralytics import YOLO

        # On ROCm builds, torch.cuda is also used for AMD devices.
        device = f"cuda:{self.gpu}" if torch.cuda.is_available() else "cpu"
        model = YOLO(self.det_model_path)

        cap = cv2.VideoCapture(self.input_url)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open input stream: {self.input_url}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1024
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 576
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if fps and fps > 0 else 25.0

        writer = cv2.VideoWriter(
            self.output_url,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(
                "Failed to open output stream with OpenCV writer. "
                "For AMD mode, prefer a local MP4 output_url."
            )

        tracker, box_annotator, label_annotator, trace_annotator = self._make_annotators()

        frame_count = 0
        sum_wait = 0
        sum_det = 0
        sum_track = 0
        sum_draw = 0
        sum_encode = 0

        try:
            while True:
                t0 = time.time()
                ok, frame = cap.read()
                if not ok:
                    break

                if frame.shape[1] != width or frame.shape[0] != height:
                    frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
                t1 = time.time()

                result = model.predict(frame, device=device, verbose=False)[0]
                if result.boxes is None or result.boxes.xyxy is None or result.boxes.xyxy.numel() == 0:
                    det_results = sv.Detections.empty()
                else:
                    det_results = sv.Detections(
                        xyxy=result.boxes.xyxy.detach().cpu().numpy(),
                        confidence=result.boxes.conf.detach().cpu().numpy(),
                        class_id=result.boxes.cls.detach().cpu().numpy().astype(int),
                    )
                t2 = time.time()

                tracker_results = tracker.update_with_detections(det_results)
                t3 = time.time()

                annotated_frame = self._annotate(
                    frame.copy(),
                    tracker_results,
                    box_annotator,
                    label_annotator,
                    trace_annotator,
                )
                t4 = time.time()

                writer.write(annotated_frame)
                t5 = time.time()

                frame_count += 1
                sum_wait += t1 - t0
                sum_det += t2 - t1
                sum_track += t3 - t2
                sum_draw += t4 - t3
                sum_encode += t5 - t4

                if frame_count == 1000:
                    print(
                        f"[{time.strftime('%m/%d/%Y-%H:%M:%S', time.localtime())}] Pipeline: {self.input_url}, "
                        f"Det: {sum_det:.2f}ms, "
                        f"Track: {sum_track:.2f}ms, "
                        f"Draw: {sum_draw:.2f}ms, "
                        f"Encode: {sum_encode:.2f}ms, "
                        f"Wait: {sum_wait:.2f}ms "
                    )
                    frame_count = 0
                    sum_wait = 0
                    sum_det = 0
                    sum_track = 0
                    sum_draw = 0
                    sum_encode = 0
        finally:
            cap.release()
            writer.release()


if __name__ == "__main__":
    # You can move this list into a separate YAML file and load it with PyYAML or similar.
    # Example:
    #   import yaml
    #   with open("streams.yaml", "r", encoding="utf-8") as f:
    #       args = yaml.safe_load(f)
    args = [
        # {
        #     "gpu": 0,
        #     "input_url": "rtsp://127.0.0.1:8554/live/input",
        #     "output_url": "rtmp://127.0.0.1:1935/live/out",
        #     "backend": "auto",
        # },
        # {
        #     "gpu": 0,
        #     "input_url": "rtsp://127.0.0.1:8554/live/input",
        #     "output_url": "output_annotated.mp4",
        #     "backend": "auto",
        # },
        {
            "gpu": 0,
            "input_url": "input01.mp4",
            "output_url": "output_annotated.mp4",
            "backend": "auto",
        },
        {
            "gpu": 0,
            "input_url": "input02.mp4",
            "output_url": "output02_annotated.mp4",
            "backend": "auto",
        },
        {
            "gpu": 0,
            "input_url": "input03.mp4",
            "output_url": "output03_annotated.mp4",
            "backend": "auto",
        },
        {
            "gpu": 0,
            "input_url": "input04.mp4",
            "output_url": "output04_annotated.mp4",
            "backend": "auto",
        },
    ]

    # Use the 'spawn' start method to avoid CUDA context inheritance issues,
    # ensuring that each subprocess initializes CUDA independently.
    # When used with NVIDIA MPS (Multi-Process Service), spawn mode enables
    # multiple processes to share the same GPU compute resources, improving concurrency efficiency.
    mp.set_start_method("spawn")
    process_pool = []
    for i in args:
        vp = Pipeline(
            i["gpu"],
            i["input_url"],
            i["output_url"],
            backend=i.get("backend", "auto"),
            det_model_path=i.get("det_model_path", "./yolo11n.pt"),
        )
        vp.start()
        process_pool.append(vp)

    for vp in process_pool:
        vp.join()
