# JanusNet

**Object detection robustness on drone video** · PyTorch · YOLO · FastSAM · OpenCV

JanusNet is a computer vision research project that evaluates how a YOLO object detector responds to input perturbations on aerial imagery. It compares detector performance on VisDrone validation images and visualizes how predictions change on the same moments in a video.

## Project Work

- Built a PyTorch evaluation pipeline using FastSAM masks and a YOLO detector.
- Compared four conditions: clean, fabrication, vanishing, and the FastSAM-based combined condition. The evaluation tracked detection quality with mAP@0.50, precision, recall, and F1, alongside image similarity metrics.
- Built an OpenCV video renderer that pairs predictions from the same source frame and overlays bounding boxes and class names. The local demo samples a 25 FPS source at 10 FPS and writes one synchronized side-by-side MP4.

## Run the Baseline Demo

The included renderer shows the original video on the left and YOLO boxes and class labels on the right. Use a video and a trusted local YOLO detection checkpoint.

```sh
python -m pip install -r requirements.txt
python visualize_detections.py input.mp4 --weights best.pt --output video_outputs/comparison.mp4 --fps 10
```

The renderer uses the lower of the requested FPS and the source FPS. It exports a single silent MP4. Use `--device cpu` or `--device 0` to select a device and `--conf 0.35` to change the confidence threshold.

## Validation Results

The values below are from one local VisDrone validation run. Detection metrics are shown as percentages. The baseline demo above does not reproduce the perturbation experiments.

| Condition | mAP@0.50 | Precision | Recall | F1 | SSIM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | 45.39% | 56.30% | 43.38% | 49.01% | 1.0000 |
| Fabrication | 32.64% | 41.25% | 28.83% | 33.94% | 0.9949 |
| Vanishing | 24.94% | 36.17% | 28.51% | 31.91% | 0.9987 |
| FastSAM combined | 16.18% | 24.08% | 21.22% | 22.56% | 0.9901 |

In this run, mAP@0.50 was 29.21 percentage points lower in the combined condition than in the clean condition. The 16-second local video demo contains 160 sampled frames at 3840 x 1080. Rendering took approximately 39 seconds on an RTX 5060 Ti.

## Repository Scope

| File | Purpose |
| --- | --- |
| [visualize_detections.py](visualize_detections.py) | Runnable baseline inference and video export |
| [requirements.txt](requirements.txt) | Tested OpenCV, NumPy, and Ultralytics versions |

The dataset, model checkpoints, input videos, generated outputs, and robustness experiment pipeline are kept locally.
