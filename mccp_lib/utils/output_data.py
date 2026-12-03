from mccp_lib.utils.proc_data import ncxcywh_to_axyxy, nxyxy_to_axyxy, compute_iou

import numpy as np
import pandas as pd
import os
import cv2
import matplotlib.pyplot as plt
from typing import Any, List, Dict


def _mean_or_none(value: Any) -> Any:
    if value is None:
        return None
    return np.mean(value)


def store_detection_data(results: Dict[str, List[float]], filename: str = "results") -> None:

    if filename.lower().endswith(".csv"):
        output_file = filename
    else:
        output_file = filename + ".csv"

    metrics = {
        "Class empirical coverage": _mean_or_none(results['cls_empirical_coverage']),
        "Top-1 Accuracy": _mean_or_none(results['top1_accuracy']),
        "Top-5 Accuracy": _mean_or_none(results['top5_accuracy']),
        "Test MSS": _mean_or_none(results['mss']),
        "Test MPIW": _mean_or_none(results['mpiw']),
        "IoU largest boxes": _mean_or_none(results['iou_largest']),
        "IoU smallest boxes": _mean_or_none(results['iou_smallest']),
        "Interval size cx": _mean_or_none(results['bc1_interval']),
        "Coverage cx": _mean_or_none(results['bc1_cov']),
        "Interval size cy": _mean_or_none(results['bc2_interval']),
        "Coverage cy": _mean_or_none(results['bc2_cov']),
        "Interval size w": _mean_or_none(results['bc3_interval']),
        "Coverage w": _mean_or_none(results['bc3_cov']),
        "Interval size h": _mean_or_none(results['bc4_interval']),
        "Coverage h": _mean_or_none(results['bc4_cov']),
        }
    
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
        "MCCP :: Classification empirical coverage": _mean_or_none(results['cls_empirical_coverage']),
        "MCCP :: Top-1 Accuracy": _mean_or_none(results['top1_accuracy']),
        "MCCP :: Top-5 Accuracy": _mean_or_none(results['top5_accuracy']),
        "MCCP :: MSS": _mean_or_none(results['mss']),
        "MCCP :: MPIW": _mean_or_none(results['mpiw']),
        "MCCP :: IoU largest boxes": _mean_or_none(results['iou_largest']),
        "MCCP :: IoU smallest boxes": _mean_or_none(results['iou_smallest']),
        "MCCP :: Interval size cx": _mean_or_none(results['bc1_interval']),
        "MCCP :: Coverage cx": _mean_or_none(results['bc1_cov']),
        "MCCP :: Interval size cy": _mean_or_none(results['bc2_interval']),
        "MCCP :: Coverage cy": _mean_or_none(results['bc2_cov']),
        "MCCP :: Interval size w": _mean_or_none(results['bc3_interval']),
        "MCCP :: Coverage w": _mean_or_none(results['bc3_cov']),
        "MCCP :: Interval size h": _mean_or_none(results['bc4_interval']),
        "MCCP :: Coverage h": _mean_or_none(results['bc4_cov']),
        }
    
    # Print results
    for k, v in metrics.items():
        print(f"{k}: {_format_metric(v)}")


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
        cv2.rectangle(img, l_xyxy[:2], l_xyxy[2:], (0, 0, 255), 2) # large bbox in red
        cv2.rectangle(img, s_xyxy[:2], s_xyxy[2:], (255, 0, 0), 2) # small bbox in blue
        cv2.rectangle(img, t_xyxy[:2], t_xyxy[2:], (0, 255, 0), 2) # true bbox in green
        # cv2.rectangle(img, m_xyxy[:2], m_xyxy[2:], (0, 255, 255), 2) # median in yellow
        cv2.rectangle(img, p_xyxy[:2], p_xyxy[2:], (255, 255, 0), 2) # predicted bbox in cyan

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


