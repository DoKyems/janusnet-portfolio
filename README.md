# JanusNet

**How robust is object detection on drone footage?**

Computer vision research project · PyTorch · YOLO · FastSAM · OpenCV · VisDrone

JanusNet examines how changes to aerial images affect a YOLO detector. Two kinds of evidence are used together. A validation experiment measures changes in detection quality, and a frame-aligned video demo makes predictions visible as bounding boxes and class labels.

[Results](#validation-results) · [Run the demo](#run-the-demo) · [Tests and files](#tests-and-files)

![JanusNet comparison at 8 seconds, with clean detections on the left and detections after the combined condition on the right](docs/comparison.jpg)

**A frame from the local experiment at 00:08.** Both panels show predictions from the same detector at the same instant. The left panel shows the original input and the right shows the combined condition. The validation table below summarizes labeled images across the split.

## Repository map

| Directory | Contents and provenance |
| --- | --- |
| [data](data) | Project dataset loader, VisDrone annotation conversion, and ten-class YOLO dataset configuration |
| [training](training) | Supervised YOLO baseline training entry point added for this repository |
| [evaluation](evaluation/validation_metrics.csv) | Recorded metrics from the original four-condition validation run, including LPIPS, SSIM, PSNR and timing |
| [docs](docs/comparison.jpg) | Still extracted from the original side-by-side video |
| Root | Runnable baseline video renderer, tests, and dependencies |

### Train a supervised detector

Place the VisDrone train and validation splits under your dataset directory. Each split contains `annotations/` and `images/`. Run the converter once to produce YOLO labels. Edit `path` in `data/visdrone.yaml` to the absolute dataset directory, then run from the repository root with a trusted local detection checkpoint.

```sh
python -m pip install -r requirements.txt
python data/preprocessing.py /path/to/VisDrone
python training/train_detector.py --data data/visdrone.yaml --model detector.pt --epochs 50 --device 0
```

Training artifacts are written under `runs/baseline/`. This entry point trains a standard object detector. The original validation table used a fixed checkpoint and the local JanusNet experiment pipeline.

## Project At a Glance

| | |
| --- | --- |
| **Research question** | How much does detection quality change across four input conditions on the same aerial validation set? |
| **Research components** | FastSAM foreground/background separation, PyTorch generators, YOLO evaluation, and OpenCV video rendering |
| **Main finding** | mAP@0.50 went from **45.39%** on clean images to **16.18%** in the combined condition in one local validation run |
| **Runnable demo** | The source video and its YOLO detections play side by side in one MP4 |

## Implementation

### Robustness Evaluation

I built an evaluation pipeline around a fixed YOLO checkpoint and the VisDrone validation split. The experiment compared clean images, a fabrication condition intended to induce extra detections, a vanishing condition intended to suppress existing detections, and a combined condition using regions identified by FastSAM. Each condition was evaluated with the same detector and ground-truth annotations. I tracked detection metrics alongside image similarity to see whether the two changed together.

### Video Export

The included demo samples frames from the source timeline, runs YOLO on each selected frame, and renders a matching pair. The untouched source goes on the left. The same frame with class labels and bounding boxes goes on the right. The labels sit under separate panel headers, and the script validates the encoded MP4 before replacing an existing output. The default sampling rate is 10 FPS.

## Validation Results

| Input condition | mAP@0.50 ↑ | Precision ↑ | Recall ↑ | F1 ↑ | SSIM ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | **45.39%** | 56.30% | 43.38% | 49.01% | 1.0000 |
| Fabrication | 32.64% | 41.25% | 28.83% | 33.94% | 0.9949 |
| Vanishing | 24.94% | 36.17% | 28.51% | 31.91% | 0.9987 |
| FastSAM combined | **16.18%** | 24.08% | 21.22% | 22.56% | 0.9901 |

The combined condition had the largest mAP@0.50 drop at **29.21 percentage points**. Recall also fell by **22.17 percentage points**, so the detector recovered a smaller share of labeled objects in this run. SSIM remained **0.9901**, showing that high structural image similarity and a substantial detection drop can occur together. These observations are from a single run with one detector checkpoint and validation split.

## Run the Demo

Use a local video and a trusted local YOLO detection checkpoint. The demo was tested with Python 3.13 and the dependencies listed in [requirements.txt](requirements.txt).

```sh
python -m pip install -r requirements.txt
python visualize_detections.py input.mp4 --weights best.pt --output video_outputs/comparison.mp4 --fps 10
```

| Option | Behavior |
| --- | --- |
| `--fps` | Output and sampling rate. Defaults to 10 FPS and is capped at the input FPS. |
| `--conf` | Detection confidence threshold. Defaults to 0.25. |
| `--device` | Pick an inference device, for example `cpu` or `0` for the first CUDA GPU. |
| `--output` | Destination for the single, silent MP4. |

The baseline demo was verified end to end with a 25 FPS, 16-second source. The exported video decoded as **160 frames at 10 FPS**, with a **3840 × 1122** canvas including panel headers. The robustness table above reports a separate local experiment whose perturbation pipeline is outside the scope of this demo.

## Tests and Files

```sh
python -m unittest -v
```

The tests generate a short synthetic input. They check panel alignment, frame count and playback rate, odd-height padding, overlay shape validation, and output preservation when inference fails midway through an export.

| File | Purpose |
| --- | --- |
| [visualize_detections.py](visualize_detections.py) | CLI, YOLO inference, synchronized panels, and MP4 export |
| [test_visualize_detections.py](test_visualize_detections.py) | Automated checks without model weights or a dataset |
| [requirements.txt](requirements.txt) | Tested OpenCV, NumPy, and Ultralytics versions |

Datasets, model checkpoints, source clips, and generated videos are stored locally.
