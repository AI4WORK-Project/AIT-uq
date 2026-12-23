import sys
import os
import argparse
from typing import List, Tuple

# Add parent directory to path to allow imports from mccp_lib when running from scripts folder
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from mccp_lib.utils.output_data import draw_all_boxes

import pandas as pd
import numpy as np


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments for visualization."""
    parser = argparse.ArgumentParser(
        description='Visualize MCCP detection outputs from CSV files'
    )
    
    parser.add_argument(
        '--input', '-i',
        type=str,
        required=True,
        help='Path to CSV file containing detection results'
    )
    
    parser.add_argument(
        '--output', '-o',
        type=str,
        required=True,
        help='Output directory for visualization images'
    )
    
    parser.add_argument(
        '--format',
        type=str,
        default='xyxy',
        choices=['xyxy', 'xywh', 'cxcywh'],
        help='Bounding box format (default: xyxy)'
    )
    
    return parser.parse_args()


def visualize_all_images(csv_path: str, out_dir: str, data_format: str = 'xyxy') -> None:
    """
    Visualize all detection outputs from CSV file.
    
    Args:
        csv_path: Path to CSV file containing detection results
        out_dir: Output directory for saving visualization images
        data_format: Format of bounding box coordinates
    """
    df = pd.read_csv(csv_path)
    os.makedirs(out_dir, exist_ok=True)

    ious: List[List[float]] = [[], [], []]  # to store small/median/large IoUs

    for img_path, group in df.groupby("datapath_x"):
        img_name = os.path.basename(img_path)
        out_path = os.path.join(out_dir, img_name)

        ious = draw_all_boxes(img_path, group, out_path=out_path, data_format=data_format, 
                              ious=ious, save=True)
        
    # After processing all images, print mean IoUs 
    mean_iou_s = np.mean(ious[0]) if ious[0] else 0.0
    mean_iou_m = np.mean(ious[1]) if ious[1] else 0.0
    mean_iou_l = np.mean(ious[2]) if ious[2] else 0.0
    
    print(f"Mean IoU (small boxes vs. GT): {mean_iou_s:.4f}") 
    print(f"Mean IoU (median boxes vs. GT): {mean_iou_m:.4f}") 
    print(f"Mean IoU (large boxes vs. GT): {mean_iou_l:.4f}")
    print(f"Visualization images saved to: {out_dir}")


def main() -> None:
    """Main entry point for the MCCP visualization script."""
    args = parse_arguments()
    
    # Check if input file exists
    if not os.path.exists(args.input):
        print(f"Error: Input file '{args.input}' not found.")
        sys.exit(1)
        
    visualize_all_images(args.input, args.output, args.format)


if __name__ == "__main__":
    main()