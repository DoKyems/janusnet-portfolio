"""Render source video and YOLO detections side by side in one MP4."""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable

import cv2
import numpy as np


def fps_value(value: str) -> float:
    fps = float(value)
    if not math.isfinite(fps) or fps <= 0:
        raise argparse.ArgumentTypeError("FPS must be finite and greater than zero.")
    return fps


def confidence_value(value: str) -> float:
    confidence = float(value)
    if not 0 <= confidence <= 1:
        raise argparse.ArgumentTypeError("Confidence must be between zero and one.")
    return confidence


def compose_preview(frame: np.ndarray, annotated: np.ndarray) -> np.ndarray:
    if annotated.shape != frame.shape:
        raise ValueError("Detection overlay and source frame have different dimensions.")

    height, width = frame.shape[:2]
    header = 42
    # MP4 encoders can truncate odd dimensions. Pad instead of cropping the image.
    canvas = np.full((height + header + height % 2, width * 2, 3), (24, 24, 24), dtype=np.uint8)
    canvas[header:header + height, :width] = frame
    canvas[header:header + height, width:] = annotated
    for offset, label in ((0, "Source"), (width, "YOLO detections")):
        cv2.putText(canvas, label, (offset + 10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (245, 245, 245), 1, cv2.LINE_AA)
    return canvas


def export_video(
    source: Path,
    output: Path,
    target_fps: float,
    annotate: Callable[[np.ndarray], np.ndarray],
) -> tuple[int, float]:
    if not math.isfinite(target_fps) or target_fps <= 0:
        raise ValueError("Target FPS must be finite and greater than zero.")
    if source.resolve() == output.resolve() or (output.exists() and source.samefile(output)):
        raise ValueError("The input video and output must be different files.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".video-export-", dir=output.parent) as temp_dir:
        temp_path = Path(temp_dir) / "preview.mp4"
        cap = cv2.VideoCapture(str(source))
        writer = None
        try:
            if not cap.isOpened():
                raise ValueError(f"Cannot open input video: {source}")

            source_fps = cap.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(source_fps) or source_fps <= 0:
                raise ValueError("Input video has no valid frame rate.")
            output_fps = min(target_fps, source_fps)

            written = 0
            source_index = 0
            next_index = 0
            while cap.grab():
                if source_index == next_index:
                    ok, frame = cap.retrieve()
                    if not ok or frame is None:
                        raise RuntimeError(f"Cannot decode frame {source_index}.")
                    preview = compose_preview(frame, annotate(frame))
                    frame_size = (preview.shape[1], preview.shape[0])
                    if writer is None:
                        expected_size = frame_size
                        writer = cv2.VideoWriter(
                            str(temp_path), cv2.VideoWriter_fourcc(*"mp4v"), output_fps, frame_size,
                        )
                        if not writer.isOpened():
                            raise RuntimeError("Cannot open the MP4 encoder.")
                    if frame_size != expected_size:
                        raise RuntimeError(f"Input dimensions changed at frame {source_index}.")
                    writer.write(preview)
                    written += 1
                    next_index = round(written * source_fps / output_fps)
                source_index += 1

            if not written:
                raise ValueError("Input video contains no readable frames.")
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        probe = cv2.VideoCapture(str(temp_path))
        try:
            ok, _ = probe.read()
            if not ok or round(probe.get(cv2.CAP_PROP_FRAME_COUNT)) != written:
                raise RuntimeError(f"The MP4 encoder did not save all {written} frames.")
        finally:
            probe.release()

        temp_path.replace(output)

    return written, output_fps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Source video")
    parser.add_argument("--weights", type=Path, required=True, help="Trusted local YOLO detection checkpoint")
    parser.add_argument("--output", type=Path, default=Path("video_outputs/clean_detection.mp4"))
    parser.add_argument("--fps", type=fps_value, default=10.0)
    parser.add_argument("--conf", type=confidence_value, default=0.25)
    parser.add_argument("--device", default=None, help="YOLO device, e.g. cpu or 0")
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"Input video does not exist: {args.input}")
    if not args.weights.is_file() or args.weights.suffix.lower() != ".pt":
        parser.error("--weights must point to a local .pt file.")
    if args.output.suffix.lower() != ".mp4":
        parser.error("--output must end in .mp4.")

    from ultralytics import YOLO

    try:
        detector = YOLO(str(args.weights), task="detect")

        def annotate(frame: np.ndarray) -> np.ndarray:
            result = detector.predict(frame, conf=args.conf, device=args.device, verbose=False)[0]
            if result.boxes is None:
                raise ValueError("The checkpoint did not return object detection boxes.")
            return result.plot(conf=False)

        frames, fps = export_video(args.input, args.output, args.fps, annotate)
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        parser.exit(1, f"Video export failed: {error}\n")

    print(f"Saved {frames} frames at {fps:g} FPS to {args.output}")


if __name__ == "__main__":
    main()
