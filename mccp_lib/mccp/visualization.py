import cv2
import os
import numpy as np
from typing import Union, List, Tuple, Optional, Any, Dict

class Visualization():
    """
    MCCP Visualization class.
    """
    def __init__(self, mccp_instance: Any, directory: str = "visualizations") -> None:
        self.mccp = mccp_instance
        self.evaluation = mccp_instance.evaluation
        self.directory = "./output/" + directory # "/home/alexiatoumpa/dev/Github/mccp_lib/output/visualizations"

        self.image_midsection = {1: "_harvesting_seq1_cropped_frame_",
                                 2: "_harvesting_seq2_cropped_frame_",
                                 3: "_boxes_on_ground_cropped_frame_",
                                 5: "_box_person_variations_cropped_frame_",
                                 6: "_person_test_video_cropped_frame_",
                                 9: "_rows_moving_cropped_frame_",
                                 10: "_rows_while_movin_cropped_frame_",
                                 11: "_unloading_boxes_cropped_frame_",
                                 0: "Strawberries-Harvesting_frame_",
                                 }
        

    def convert_yolo_to_pixel_coords(self, cx: float, cy: float, w: float, h: float, img_width: int, img_height: int) -> Tuple[int, int, int, int]:
        """
        Convert YOLO format (cx, cy, w, h) to pixel coordinates (x_min, y_min, x_max, y_max).
        :param cx: Center x-coordinate (normalized)
        :param cy: Center y-coordinate (normalized)
        :param w: Width (normalized)
        :param h: Height (normalized)
        :param img_width: Width of the image in pixels
        :param img_height: Height of the image in pixels
        :return: Tuple of (x_min, y_min, x_max, y_max) in pixel coordinates
        """
        x_min = int((cx - w / 2) * img_width)
        y_min = int((cy - h / 2) * img_height)
        x_max = int((cx + w / 2) * img_width)
        y_max = int((cy + h / 2) * img_height)

        return x_min, y_min, x_max, y_max
    

    def convert_yolo_xyxy_to_pixel_coords(self, x1: float, y1: float, x2: float, y2: float, img_width: int, img_height: int) -> Tuple[int, int, int, int]:
        """
        Convert YOLO format (x1, y1, x2, y2) to pixel coordinates (x_min, y_min, x_max, y_max).
        :param x1: Top-left x-coordinate (normalized)
        :param y1: Top-left y-coordinate (normalized)
        :param x2: Bottom-right x-coordinate (normalized)
        :param y2: Bottom-right y-coordinate (normalized)
        :param img_width: Width of the image in pixels
        :param img_height: Height of the image in pixels
        :return: Tuple of (x_min, y_min, x_max, y_max) in pixel coordinates
        """
        x_min = int(x1 * img_width)
        y_min = int(y1 * img_height)
        x_max = int(x2 * img_width)
        y_max = int(y2 * img_height)

        return x_min, y_min, x_max, y_max


    # def draw_yolo_bounding_boxes(self, image, bboxes, color=(0, 255, 0), thickness=2):
    #     """
    #     Draw bounding boxes on the image.
    #     :param image: The input image as a numpy array.
    #     :param bboxes: A list of bounding boxes, each defined by [cx, cy, w, h].
    #     :param color: Color of the bounding box lines.
    #     :param thickness: Thickness of the bounding box lines.
    #     :return: Image with drawn bounding boxes.
    #     """
    #     for bbox in bboxes:
    #         cx, cy, w, h = map(float, bbox)
    #         if self.mccp.data_type=="yolo":
    #             x_min, y_min, x_max, y_max = self.convert_yolo_to_pixel_coords(cx, cy, w, h, image.shape[1], image.shape[0])
    #         else:
    #             x_min = cx - w // 2
    #             y_min = cy - h // 2
    #             x_max = cx + w // 2
    #             y_max = cy + h // 2

    #         cv2.rectangle(image, (x_min, y_min), (x_max, y_max), color, thickness)
    #     return image
    

    def draw_bounding_boxes(self, image: np.ndarray, bboxes: List[List[float]], color: Tuple[int, int, int] = (0, 255, 0), thickness: int = 2) -> np.ndarray:
        """
        Draw bounding boxes on the image.
        :param image: The input image as a numpy array.
        :param bboxes: A list of bounding boxes, each defined by [x1, y1, x2, y2].
        :param color: Color of the bounding box lines.
        :param thickness: Thickness of the bounding box lines.
        :return: Image with drawn bounding boxes.
        """
        for bbox in bboxes:
            x_min, y_min, x_max, y_max = map(float, bbox)
            x_min, y_min, x_max, y_max = self.convert_yolo_xyxy_to_pixel_coords(x_min, y_min, x_max, y_max, image.shape[1], image.shape[0])
            cv2.rectangle(image, (x_min, y_min), (x_max, y_max), color, thickness)
        return image

    # TODO: FIX
    def visualize_outputs(self, results: Dict[str, Any],
                          dir_path: str = "/home/alexiatoumpa/dev/Github/yolov5-eterry-detection/dataset/images/train",
                          save_images: bool = True,
                          output_dir: str = "/home/alexiatoumpa/dev/Github/mccp_lib/output/visualizations") -> None:

        # Parse a directory of images from the validation set
        frames = np.unique(self.mccp.y_val[:,0])
        for f in frames:
            if f < 100000:
                midsec_ = self.image_midsection[0]
                image_name = midsec_ + f"{int(f):06d}.jpg"
            else:
                first_part, last_part = self.split_unique_id(f)
                midsec_ = self.image_midsection[int(first_part)]
                image_name = first_part + midsec_ + last_part + ".jpg"

            image_path = os.path.join(dir_path, image_name)

            image = cv2.imread(image_path)

            # Get groundtruth boxes for the current frame
            bboxes_indices = np.where(self.mccp.y_val[:,0] == f)[0]
            bboxes_frame = self.mccp.y_val[bboxes_indices, 2:]
            # visualize groundtruth bounding boxes
            image = self.visualize_bbox(image, bboxes_frame, color=(0, 255, 0))

            # Get predicted boxes for the current frame
            results_bboxes_indices = bboxes_indices
            big_bboxes_frame = results['bbox_largest'][results_bboxes_indices]
            small_bboxes_frame = results['bbox_smallest'][results_bboxes_indices]
            # visualize predicted bounding boxes
            image = self.visualize_bbox(image, big_bboxes_frame, color=(255, 0, 0))
            image = self.visualize_bbox(image, small_bboxes_frame, color=(0, 0, 255))

            # Get baseline predicted boxes for the current frame
            x_ = self.evaluation.x_data
            baseline_bboxes_frame = x_[bboxes_indices, 2:6]
            # visualize baseline predicted bounding boxes
            image = self.visualize_bbox(image, baseline_bboxes_frame, color=(255, 255, 0))

            if save_images:
                self.output_visualizations(image, image_name=image_name, output_path=output_dir)


    def split_unique_id(self, uid: Union[int, float], first_len: int = 2, last_len: int = 6) -> Tuple[str, str]:
        s = str(int(uid)).zfill(first_len + last_len)  # pad with zeros if needed
        return s[:first_len], s[-last_len:]


    def visualize_bbox(self, image: np.ndarray, bboxes_frame: np.ndarray, color: Tuple[int, int, int] = (0, 255, 0)) -> np.ndarray:
        """
        Visualize bounding boxes on an image and save the result.
        :param image: The input image as a numpy array.
        :param bboxes_frame: Bounding boxes for the current frame.
        :param color: Color of the bounding box lines.
        :return: Image with drawn bounding boxes.
        """
        image_with_boxes = self.draw_bounding_boxes(image, bboxes_frame, color=color)
        return image_with_boxes
    

    def output_visualizations(self, image: np.ndarray, image_name: str = 'image.jpg', 
                              output_path: str = "./output/visualizations") -> None:
        cv2.imwrite(os.path.join(output_path, image_name), image)
