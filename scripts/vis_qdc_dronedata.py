"""
Standalone visualization of the QDC drone leaf detection model.

Runs models/qdc/detection_dronedata.pt on the QDC "Drone Leaf Data" images and
draws the groundtruth boxes (green) and the predicted boxes (red, with
confidence) on each image. It does not use the MCCP pipeline.
"""
import os
import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# Default paths are resolved relative to the repository root
repo_dir = Path(__file__).resolve().parent.parent

GT_COLOR = (0, 200, 0)    # BGR green
PRED_COLOR = (0, 0, 255)  # BGR red


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments for visualization."""
    parser = argparse.ArgumentParser(
        description='Visualize predictions and groundtruth of the QDC drone leaf detection model'
    )
    parser.add_argument('--model', type=str,
                        default=str(repo_dir / 'models/qdc/detection_dronedata.pt'),
                        help='Path to the YOLO model (.pt)')
    parser.add_argument('--images', type=str,
                        default='/home/alexiatoumpa/data/QDC/Drone Leaf Data/val/images',
                        help='Directory with the input images')
    parser.add_argument('--labels', type=str,
                        default='/home/alexiatoumpa/data/QDC/Drone Leaf Data/val/labels',
                        help='Directory with the YOLO groundtruth labels (cls cx cy w h, normalized)')
    parser.add_argument('--output', '-o', type=str,
                        default=str(repo_dir / 'output/qdc_dronedata_vis'),
                        help='Output directory for visualization images')
    parser.add_argument('--n_images', type=int, default=None,
                        help='Visualize only the first N images (default: all)')
    parser.add_argument('--conf', type=float, default=0.25,
                        help='Confidence threshold (default: 0.25)')
    parser.add_argument('--iou', type=float, default=0.45,
                        help='IoU threshold for NMS (default: 0.45)')
    parser.add_argument('--device', type=str, default=None,
                        help="Device, e.g. 'cpu' or '0' (default: automatic)")
    return parser.parse_args()


def load_gt_boxes(label_path: Path, img_w: int, img_h: int) -> np.ndarray:
    """Load a YOLO label file and return the boxes as pixel xyxy, shape (N, 4)."""
    if not label_path.exists():
        return np.zeros((0, 4))
    try:
        arr = np.loadtxt(label_path, ndmin=2)
    except ValueError:  # empty label file
        return np.zeros((0, 4))
    if arr.size == 0:
        return np.zeros((0, 4))
    cx, cy, w, h = arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4]
    return np.stack([(cx - w / 2) * img_w, (cy - h / 2) * img_h,
                     (cx + w / 2) * img_w, (cy + h / 2) * img_h], axis=1)


def draw_boxes(img: np.ndarray, boxes: np.ndarray, color, labels=None, thickness: int = 2) -> None:
    """Draw xyxy pixel boxes on img in place, with optional text labels."""
    for i, (x1, y1, x2, y2) in enumerate(boxes.astype(int)):
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
        if labels is not None:
            cv2.putText(img, labels[i], (x1, max(y1 - 4, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def draw_legend(img: np.ndarray, n_gt: int, n_pred: int) -> None:
    """Draw a legend with the number of groundtruth and predicted boxes."""
    cv2.rectangle(img, (0, 0), (260, 54), (255, 255, 255), -1)
    cv2.putText(img, f"Groundtruth: {n_gt}", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, GT_COLOR, 2, cv2.LINE_AA)
    cv2.putText(img, f"Prediction: {n_pred}", (8, 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, PRED_COLOR, 2, cv2.LINE_AA)


def main() -> None:
    args = parse_arguments()

    img_paths = sorted(p for p in Path(args.images).iterdir()
                       if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    if args.n_images is not None:
        img_paths = img_paths[:args.n_images]
    if not img_paths:
        raise FileNotFoundError(f"No images found in {args.images}")

    os.makedirs(args.output, exist_ok=True)
    model = YOLO(args.model)

    for img_path in img_paths:
        img = cv2.imread(str(img_path))
        img_h, img_w = img.shape[:2]

        result = model.predict(img, conf=args.conf, iou=args.iou,
                               device=args.device, verbose=False)[0]
        pred_boxes = result.boxes.xyxy.cpu().numpy()
        pred_conf = result.boxes.conf.cpu().numpy()
        gt_boxes = load_gt_boxes(Path(args.labels) / (img_path.stem + '.txt'), img_w, img_h)

        draw_boxes(img, gt_boxes, GT_COLOR)
        draw_boxes(img, pred_boxes, PRED_COLOR, labels=[f"{c:.2f}" for c in pred_conf])
        draw_legend(img, len(gt_boxes), len(pred_boxes))

        cv2.imwrite(os.path.join(args.output, img_path.name), img)

    print(f"Visualized {len(img_paths)} images. Saved to: {args.output}")


if __name__ == '__main__':
    main()
