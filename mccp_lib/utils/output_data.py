from mccp_lib.utils.proc_data import ncxcywh_to_axyxy, nxyxy_to_axyxy, compute_iou

import numpy as np
import pandas as pd
import os
import cv2
import matplotlib.pyplot as plt
from typing import Union, List, Tuple, Optional, Any, Dict


def _mean_or_none(value: Any) -> Any:
    if value is None:
        return None
    return np.mean(value)


def store_detection_data(results: Dict[str, List[float]], filename: str = "results") -> None:

    if filename.lower().endswith(".csv"):
        output_file = filename
    else:
        output_file = filename + ".csv"

    metrics_keys = {
        "Class empirical coverage": 'cls_empirical_coverage',
        "Top-1 Accuracy": 'top1_accuracy',
        "Top-5 Accuracy": 'top5_accuracy',
        "Test MSS": 'mss',
        "Test MPIW": 'mpiw',
        "IoU largest boxes": 'iou_largest',
        "IoU smallest boxes": 'iou_smallest',
        "IoU predicted boxes": 'iou_predicted',
        "mAP50-95 largest boxes": 'map_largest',
        "mAP50-95 smallest boxes": 'map_smallest',
        "mAP50-95 predicted boxes": 'map_predicted',
        "Interval size c1": 'bc1_interval',
        "Coverage c1": 'bc1_cov',
        "Interval size c2": 'bc2_interval',
        "Coverage c2": 'bc2_cov',
        "Interval size c3": 'bc3_interval',
        "Coverage c3": 'bc3_cov',
        "Interval size c4": 'bc4_interval',
        "Coverage c4": 'bc4_cov',
        }

    # Skip the metrics that are not in the results dictionary
    metrics = {label: _mean_or_none(results[key])
               for label, key in metrics_keys.items() if key in results}
    
    df = pd.DataFrame([metrics])

    # Check if file exists to decide whether to write header
    write_header = not os.path.exists(output_file)

    df.to_csv(output_file, mode='a', index=False, header=write_header)

    print(f"\n✅ Results saved to {output_file}")


def _format_metric(value: Any) -> str:
    if value is None:
        return "None"
    return f"{np.mean(value):.4f}"


def print_detection_data(results: Dict[str, List[float]]) -> None:

    metrics = {
        "MCCP :: Classification empirical coverage": 'cls_empirical_coverage',
        "MCCP :: Top-1 Accuracy": 'top1_accuracy',
        "MCCP :: Top-5 Accuracy": 'top5_accuracy',
        "MCCP :: MSS": 'mss',
        "MCCP :: MPIW": 'mpiw',
        "MCCP :: IoU largest boxes": 'iou_largest',
        "MCCP :: IoU smallest boxes": 'iou_smallest',
        "MCCP :: IoU predicted boxes": 'iou_predicted',
        "MCCP :: mAP50-95 largest boxes": 'map_largest',
        "MCCP :: mAP50-95 smallest boxes": 'map_smallest',
        "MCCP :: mAP50-95 predicted boxes": 'map_predicted',
        "MCCP :: Interval size x1": 'bc1_interval',
        "MCCP :: Coverage x1": 'bc1_cov',
        "MCCP :: Interval size y1": 'bc2_interval',
        "MCCP :: Coverage y1": 'bc2_cov',
        "MCCP :: Interval size x2": 'bc3_interval',
        "MCCP :: Coverage x2": 'bc3_cov',
        "MCCP :: Interval size y2": 'bc4_interval',
        "MCCP :: Coverage y2": 'bc4_cov',
        }
    
    # Print results (skip the metrics that are not in the results dictionary)
    for label, key in metrics.items():
        if key in results:
            print(f"{label}: {_format_metric(_mean_or_none(results[key]))}")


def plot_image(img: np.ndarray) -> None:
    plt.imshow(img)
    plt.show()
    print("Image plotted.")


def save_image(img: np.ndarray, filepath: str) -> None:
    # cv2.imwrite("image.png", img_out[..., ::-1])
    plt.imsave(filepath, img)
    print(f"Image saved to {filepath}")


def draw_all_boxes(img_path: str, 
                  rows: np.ndarray, 
                  out_path: str = "", 
                  data_format: str = 'cxcywh', 
                  ious: List[List[float]] = [[], [], []],
                  show: bool = False,
                  print_values: bool = False,
                  save: bool = False) -> None:
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(img_path)

    h, w = img.shape[:2]
    iou_small = ious[0]
    iou_median = ious[1]
    iou_large = ious[2]

    for _, row in rows.iterrows():
        s = row["l_bbox"]
        if isinstance(s, str):
            l_bbox = np.fromstring(s.strip("[]"), sep=" ")
        else:
            l_bbox = s
        s = row["s_bbox"]
        if isinstance(s, str):
            s_bbox = np.fromstring(s.strip("[]"), sep=" ")
        else:
            s_bbox = s
        s = row["true_bbox"]
        if isinstance(s, str):
            t_bbox = np.fromstring(s.strip("[]"), sep=" ")
        else:
            t_bbox = s
        s = row["pred_bbox"]
        if isinstance(s, str):
            p_bbox = np.fromstring(s.strip("[]"), sep=" ")
        else:
            p_bbox = s

        if data_format == 'cxcywh':
            l_xyxy = ncxcywh_to_axyxy(l_bbox, w, h)
            s_xyxy = ncxcywh_to_axyxy(s_bbox, w, h)
            t_xyxy = ncxcywh_to_axyxy(t_bbox, w, h)
            p_xyxy = ncxcywh_to_axyxy(p_bbox, w, h)

        elif data_format == 'xyxy':
            l_xyxy = nxyxy_to_axyxy(l_bbox, w, h)
            s_xyxy = nxyxy_to_axyxy(s_bbox, w, h)
            t_xyxy = nxyxy_to_axyxy(t_bbox, w, h)
            p_xyxy = nxyxy_to_axyxy(p_bbox, w, h)

        # compute median box
        m_xyxy = np.median(np.stack([l_xyxy, s_xyxy]), axis=0).astype(int)
        
        # Ensure they are numpy arrays
        s_xyxy = np.array(s_xyxy)
        l_xyxy = np.array(l_xyxy)
        p_xyxy = np.array(p_xyxy)
 
        # compute IoU with ground truth
        iou_s = compute_iou(s_xyxy, t_xyxy, data_format='xyxy')
        iou_m = compute_iou(m_xyxy, t_xyxy, data_format='xyxy')
        iou_l = compute_iou(l_xyxy, t_xyxy, data_format='xyxy')
        iou_small.append(iou_s)
        iou_median.append(iou_m)
        iou_large.append(iou_l)

        # draw
        between_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.rectangle(between_mask, l_xyxy[:2], l_xyxy[2:], 255, -1)
        cv2.rectangle(between_mask, s_xyxy[:2], s_xyxy[2:], 0, -1)
        between_pixels = between_mask != 0
        green = np.array([0, 255, 0], dtype=np.uint8)
        red = np.array([255, 0, 0], dtype=np.uint8)
        img[between_pixels] = (
            img[between_pixels] * 0.85 + red * 0.3 #0.15
        ).astype(np.uint8)

        # cv2.rectangle(img, l_xyxy[:2], l_xyxy[2:], (0, 0, 255), 2) # large bbox in red
        # cv2.rectangle(img, s_xyxy[:2], s_xyxy[2:], (255, 0, 0), 2) # small bbox in blue
        # cv2.rectangle(img, t_xyxy[:2], t_xyxy[2:], (0, 255, 0), 2) # true bbox in green
        # cv2.rectangle(img, m_xyxy[:2], m_xyxy[2:], (0, 255, 255), 2) # median in yellow
        # cv2.rectangle(img, p_xyxy[:2], p_xyxy[2:], (255, 255, 0), 2) # predicted bbox in cyan


    if print_values:
        if show:
            text_lines = [
                f"IoU (small boxes vs. GT): {np.mean(iou_small):.4f}",
                f"IoU (large boxes vs. GT): {np.mean(iou_large):.4f}",
            ]

            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.55
            font_thickness = 1
            line_padding = 6
            box_padding = 10

            # Measure all lines to size the background box.
            line_sizes = [cv2.getTextSize(line, font, font_scale, font_thickness)[0] for line in text_lines]
            max_text_width = max(size[0] for size in line_sizes)
            text_height = max(size[1] for size in line_sizes)

            box_x1, box_y1 = 10, 10
            box_width = max_text_width + 2 * box_padding
            box_height = len(text_lines) * text_height + (len(text_lines) - 1) * line_padding + 2 * box_padding
            box_x2 = box_x1 + box_width
            box_y2 = box_y1 + box_height

            # Draw a filled white box with a border for readability.
            cv2.rectangle(img, (box_x1, box_y1), (box_x2, box_y2), (255, 255, 255), -1)
            cv2.rectangle(img, (box_x1, box_y1), (box_x2, box_y2), (0, 0, 0), 1)

            y = box_y1 + box_padding + text_height
            for line in text_lines:
                cv2.putText(img, line, (box_x1 + box_padding, y), font, font_scale, (0, 0, 0), font_thickness, cv2.LINE_AA)
                y += text_height + line_padding

        print(f"Image: {img_path}")
        print(f"  IoU (small boxes vs. GT): {np.mean(iou_small):.4f}")
        print(f"  IoU (large boxes vs. GT): {np.mean(iou_large):.4f}")

    if show:
        plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        plt.axis('off')
        plt.show()
        
    if save:
        print(out_path)
        cv2.imwrite(out_path, img)

    return [iou_small, iou_median, iou_large]


def draw_all_boxes_with_pred(img_path: str,
                             rows: pd.DataFrame,
                             out_path: str = "",
                             data_format: str = 'xyxy',
                             ious: Optional[List[List[float]]] = None,
                             show: bool = False,
                             print_values: bool = False,
                             save: bool = False) -> List[List[float]]:
    """
    Same as draw_all_boxes, but additionally draws the prediction model's own
    bounding box on top of the shaded region between the smallest and largest
    boxes. The ground truth (red), smallest (green) and predicted (cyan) boxes
    are drawn as thin outlines. Also reports its IoU with the ground truth.

    Returns [iou_small, iou_median, iou_large, iou_pred].
    """
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(img_path)

    h, w = img.shape[:2]
    iou_small, iou_median, iou_large, iou_pred = ious if ious is not None else ([], [], [], [])
    to_abs = ncxcywh_to_axyxy if data_format == 'cxcywh' else nxyxy_to_axyxy

    def _parse(s: Any) -> np.ndarray:
        return np.fromstring(s.strip("[]"), sep=" ") if isinstance(s, str) else s

    red = np.array([255, 0, 0], dtype=np.uint8)
    for _, row in rows.iterrows():
        l_xyxy = np.array(to_abs(_parse(row["l_bbox"]), w, h))
        s_xyxy = np.array(to_abs(_parse(row["s_bbox"]), w, h))
        t_xyxy = np.array(to_abs(_parse(row["true_bbox"]), w, h))
        p_xyxy = np.array(to_abs(_parse(row["pred_bbox"]), w, h))
        m_xyxy = np.median(np.stack([l_xyxy, s_xyxy]), axis=0).astype(int)

        # compute IoU with ground truth
        iou_small.append(compute_iou(s_xyxy, t_xyxy, data_format='xyxy'))
        iou_median.append(compute_iou(m_xyxy, t_xyxy, data_format='xyxy'))
        iou_large.append(compute_iou(l_xyxy, t_xyxy, data_format='xyxy'))
        iou_pred.append(compute_iou(p_xyxy, t_xyxy, data_format='xyxy'))

        # shaded region between the largest and smallest boxes
        between_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.rectangle(between_mask, l_xyxy[:2], l_xyxy[2:], 255, -1)
        cv2.rectangle(between_mask, s_xyxy[:2], s_xyxy[2:], 0, -1)
        between_pixels = between_mask != 0
        img[between_pixels] = (img[between_pixels] * 0.85 + red * 0.3).astype(np.uint8)

        # thin outlines (BGR): ground truth in red, smallest box in green, predicted box in cyan
        cv2.rectangle(img, t_xyxy[:2], t_xyxy[2:], (0, 0, 255), 1)
        cv2.rectangle(img, s_xyxy[:2], s_xyxy[2:], (0, 255, 0), 1)
        cv2.rectangle(img, p_xyxy[:2], p_xyxy[2:], (255, 255, 0), 1)

    if print_values:
        if show:
            text_lines = [
                f"IoU (small boxes vs. GT): {np.mean(iou_small):.4f}",
                f"IoU (large boxes vs. GT): {np.mean(iou_large):.4f}",
                f"IoU (predicted boxes vs. GT): {np.mean(iou_pred):.4f}",
            ]

            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.55
            font_thickness = 1
            line_padding = 6
            box_padding = 10

            # Measure all lines to size the background box.
            line_sizes = [cv2.getTextSize(line, font, font_scale, font_thickness)[0] for line in text_lines]
            max_text_width = max(size[0] for size in line_sizes)
            text_height = max(size[1] for size in line_sizes)

            box_x1, box_y1 = 10, 10
            box_x2 = box_x1 + max_text_width + 2 * box_padding
            box_y2 = box_y1 + len(text_lines) * text_height + (len(text_lines) - 1) * line_padding + 2 * box_padding

            # Draw a filled white box with a border for readability.
            cv2.rectangle(img, (box_x1, box_y1), (box_x2, box_y2), (255, 255, 255), -1)
            cv2.rectangle(img, (box_x1, box_y1), (box_x2, box_y2), (0, 0, 0), 1)

            y = box_y1 + box_padding + text_height
            for line in text_lines:
                cv2.putText(img, line, (box_x1 + box_padding, y), font, font_scale, (0, 0, 0), font_thickness, cv2.LINE_AA)
                y += text_height + line_padding

        print(f"Image: {img_path}")
        print(f"  IoU (small boxes vs. GT): {np.mean(iou_small):.4f}")
        print(f"  IoU (large boxes vs. GT): {np.mean(iou_large):.4f}")
        print(f"  IoU (predicted boxes vs. GT): {np.mean(iou_pred):.4f}")

    if show:
        plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        plt.axis('off')
        plt.show()

    if save:
        print(out_path)
        cv2.imwrite(out_path, img)

    return [iou_small, iou_median, iou_large, iou_pred]


def plot_save_bin_iou(bin_iou: pd.DataFrame, filename: str = "bin_iou.png", title: Optional[str] = None) -> None:
    """
    Grouped bar plot of the mean IoU of every box-size bin (one bar per IoU column),
    with the number of samples of the bin written under its label.
    """
    iou_cols = [c for c in bin_iou.columns if c.startswith("iou_")]
    x = np.arange(len(bin_iou))
    width = 0.8 / max(len(iou_cols), 1)

    fig, ax = plt.subplots(figsize=(max(8, len(bin_iou) * 1.2), 5))
    for i, col in enumerate(iou_cols):
        ax.bar(x + (i - (len(iou_cols) - 1) / 2) * width, bin_iou[col].fillna(0), width,
               label=col.replace("iou_", "IoU ").replace("_", " "))
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\n(n={n})" for b, n in zip(bin_iou["bin"], bin_iou["n_samples"])])
    ax.set_xlabel("Box-size bin (number of samples)")
    ax.set_ylabel("Mean IoU with ground truth")
    ax.set_ylim(0, 1)
    if title is not None:
        ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(filename)
    plt.close(fig)
    print(f"Bin IoU plot saved to {filename}")


def plot_save_bin_areas(bin_areas: List[np.ndarray], filename: str = "bin_areas.png", title: Optional[str] = None) -> None:
    """
    Box plot of the ground-truth box areas inside every box-size bin (log scale), showing
    how diverse the areas are within a bin. The mean is marked with a diamond and the
    number of samples of the bin is written under its label.
    """
    x = np.arange(1, len(bin_areas) + 1)
    fig, ax = plt.subplots(figsize=(max(8, len(bin_areas) * 1.2), 5))
    ax.boxplot(bin_areas, positions=x, widths=0.6, showmeans=True)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{i}\n(n={len(a)})" for i, a in zip(x, bin_areas)])
    ax.set_yscale("log")
    ax.set_xlabel("Box-size bin (number of samples)")
    ax.set_ylabel("Box area (normalized, log scale)")
    if title is not None:
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(filename)
    plt.close(fig)
    print(f"Bin areas plot saved to {filename}")


def plot_save_bin_errors(bin_errors: List[np.ndarray], filename: str = "bin_errors.png") -> None:
    """Plot per-coordinate errors or one maximum normalized score per box."""
    joint = bin_errors[0].ndim == 1
    labels = ["Max normalized error"] if joint else [f"{c} absolute error" for c in ("x1", "y1", "x2", "y2")]
    bins = np.arange(1, len(bin_errors) + 1)
    fig, axes = plt.subplots(len(labels), 1, sharex=True, sharey=True,
                             figsize=(max(8, len(bins) * 0.4), 5 if joint else 11))
    axes = np.atleast_1d(axes)
    for coord, (ax, label) in enumerate(zip(axes, labels)):
        errors = bin_errors if joint else [scores[:, coord] for scores in bin_errors]
        # A horizontal median mark also represents constant or single-sample bins.
        varying = [i for i, values in enumerate(errors) if np.ptp(values) > 0]
        if varying:
            ax.violinplot([errors[i] for i in varying], positions=bins[varying],
                          widths=0.85, showextrema=False)
        ax.scatter(bins, [np.median(values) for values in errors],
                   marker="_", color="navy", s=70, label="Median")
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend()
    axes[0].set_ylim(bottom=0)
    axes[-1].set_xticks(bins)
    axes[-1].set_xlabel("Box-size bin (increasing ground-truth area)")
    fig.suptitle("Calibration errors by box-size bin")
    fig.tight_layout()
    fig.savefig(filename)
    plt.close(fig)
    print(f"Bin errors plot saved to {filename}")


def plot_save_confusion_matrix(cm: np.ndarray, filename: str = "confusion_matrix.png") -> None:
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    plt.figure(figsize=(12, 10))
    plt.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(label="Fraction of prediction sets")

    plt.xlabel("Classes in prediction set")
    plt.ylabel("Ground-truth class")
    plt.title("Normalized Set-valued Confusion Matrix")

    ticks = range(0, cm.shape[0], 5)
    plt.xticks(ticks)
    plt.yticks(ticks)

    plt.tight_layout()

    # Save as PNG
    plt.savefig(filename, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close()
