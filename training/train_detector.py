"""Train a supervised YOLO detection baseline on a labeled local dataset."""

import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local detection checkpoint or model YAML")
    parser.add_argument("--data", type=Path, required=True, help="Local YOLO dataset YAML")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    for path in (args.model, args.data):
        if not path.is_file():
            parser.error(f"Missing input: {path}")
    if args.epochs < 1 or args.batch < 1:
        parser.error("Epochs and batch size must be positive")
    detector = YOLO(str(args.model.resolve()), task="detect")
    detector.train(data=str(args.data.resolve()), epochs=args.epochs, batch=args.batch,
                   device=args.device, imgsz=640, workers=0, project="runs/baseline")


if __name__ == "__main__":
    main()
