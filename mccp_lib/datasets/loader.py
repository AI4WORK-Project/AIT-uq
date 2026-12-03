import mccp_lib.utils as utils

import json
import re
import numpy as np
from pathlib import Path
from PIL import Image
import pandas as pd
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional
from torchvision.datasets import CocoDetection


class DatasetLoader():
    def __init__(self) -> None:
        self.dataset_type = "coco"
        self.data_format = "cxcywh"
        self.datapath_x = []
        self.datapath_y = []
        self.filename_mapping = {}
        self.num_classes = 0
        self.pred_cls_idx = 0
        self.pred_probs_start_idx = 0
        self.gt_cls_idx = 0


    def load_data(self,
                  dataset_type: str,
                  data_path: str = "/data/coco/val2017", 
                  ann_path: Optional[str] = None) -> Tuple[List[str], List[np.ndarray]]:
        
        self.dataset_type = dataset_type
        
        if self.dataset_type == "coco80":
            images = []
            annotations = []
            self.data_format = "cxcywh"
            img_format = "jpg" # {jpg, png}
            self.num_classes = 80  # COCO has 80 classes
            self.pred_cls_idx = 0
            self.pred_probs_start_idx = 2
            self.gt_cls_idx = 0

            # Load COCO dataset with Ultralytics
            img_dir = Path(data_path)
            try:
                label_dir = Path(ann_path)
            except TypeError:
                label_dir = None
            # Get all image paths
            img_paths = sorted(list(img_dir.glob("*." + img_format)))   # or "*.png" if needed
            try:
                for img_path in img_paths:
                    label_path = label_dir / (img_path.stem + ".txt")
                    
                    if label_path.exists():
                        # Load YOLO label file: cls cx cy w h
                        try:
                            arr = np.loadtxt(label_path, ndmin=2)
                            self.datapath_y.append(str(label_path))
                        except:
                            arr = np.zeros((0, 5))  # empty label file
                            self.datapath_y.append(str(''))
                    else:
                        arr = np.zeros((0, 5))
                        self.datapath_y.append(str(''))

                    annotations.append(arr)
                    images.append(np.array(Image.open(img_path).convert("RGB")))

                    self.datapath_x.append(str(img_path))
            except Exception as e:
                print(f"Error loading labels: {e}")

            data_y = annotations
            data_x = images
            return data_x, data_y
        elif self.dataset_type =="coco90":
            images = []
            annotations = []
            self.data_format = "cxcywh"
            img_format = "jpg" # {jpg, png}
            self.num_classes = 90  # COCO original has 91 classes
            self.pred_cls_idx = 0
            self.pred_probs_start_idx = 2
            self.gt_cls_idx = 0

            dataset = CocoDetection(root=data_path, annFile=ann_path)
            for idx in range(len(dataset)):
                image, target = dataset[idx]

                if len(target) > 0:
                    arr = np.array(
                        [[obj["category_id"], *obj["bbox"]] for obj in target],
                        dtype=float,
                    )
                    # Remove background/no-object class (0) and remap foreground labels
                    # from 1..90 to 0..89 to match model outputs.
                    arr = arr[arr[:, 0] > 0]
                    if arr.shape[0] > 0:
                        arr[:, 0] = arr[:, 0] - 1

                    if arr.shape[1] >= 5 and arr.shape[0] > 0:
                        img_width, img_height = image.size
                        arr[:, 1:5] = utils.proc_data.axywh_to_ncxcywh(
                            arr[:, 1:5],
                            img_width,
                            img_height,
                        )
                else:
                    arr = np.zeros((0, 5), dtype=float)

                images.append(np.array(image.convert("RGB")))
                annotations.append(arr)

                image_id = dataset.ids[idx]
                img_info = dataset.coco.loadImgs(image_id)[0]
                self.datapath_x.append(str(Path(data_path) / img_info["file_name"]))
                self.datapath_y.append(str(image_id))

            data_x = images
            data_y = annotations
            return data_x, data_y
                
        elif self.dataset_type == "obp":
            self.data_format = "xyxy" #"cxcywh"
            self.num_classes = 2
            self.pred_cls_idx = 1
            self.pred_probs_start_idx = 3
            self.gt_cls_idx = 1
            data_x, data_y, self.filename_mapping = self.obp_yolo_file_to_numpy(data_path, ann_path)

            data_x, data_y = utils.proc_data.batch_obp_yolo_data(data_x, data_y, batch_size=1)
            data_x = np.array(data_x)
            data_y = np.array(data_y) if data_y is not None else None
            return data_x, data_y

        elif self.dataset_type == "autoload":
            self.data_format = "xyxy"
            self.num_classes = 0
            self.pred_cls_idx = 0
            self.pred_probs_start_idx = 0
            self.gt_cls_idx = 0
            data_x, data_y, self.filename_mapping = self.autoload_file_to_numpy(data_path, ann_path)

            data_x, data_y = utils.proc_data.batch_autoload_data(data_x, data_y, batch_size=1)

            data_x = np.array(data_x)
            data_y = np.array(data_y) if data_y is not None else None
            return data_x, data_y

        elif self.dataset_type == "custom":
            # Complete this section for any custom dataset that is not already included.
            # Need to complete these variables of the Dataset class, based on this dataset:
            # self.data_format : (str) defines the format the coordinates ["cxcywh", "xywh", "xyxy"]
            # self.datapath_x : (list) includes the paths of the images
            # self.datapath_y : (list) includes the paths of the annotation files
            # self.filename_mapping : (dict) (Optional) maps the detections to an input image.
            # self.num_classes : (int) number of groundtruth classes
            # self.pred_cls_idx : (int) index of the predicted class in the predicted output
            # self.pred_probs_start_idx : (int) index of the start of the predicted class probabilities in the predicted output
            # self.gt_cls_idx : (int) index of the groundtruth class in the groundtruth output
            # Return data_x and data_y, of numpy format, that include the data and groundtruth.
            raise ValueError("Custom dataset had no function to be loaded. \nPlease complete the loading function in mccp_lib/datasets/loader.py.")
        return


    def obp_yolo_file_to_numpy(self, data_x_filename: str, data_y_filename: Optional[str]) -> Tuple[np.ndarray, Optional[np.ndarray], dict]:
        filenames, filename_mapping = utils.proc_data.load_csv_with_frame_mapping(data_x_filename)
        data_x = utils.proc_data.obp_yolo_file_predictions_to_numpy(data_x_filename)

        if data_y_filename is None:
            return data_x, None, filename_mapping

        data_y = utils.proc_data.obp_yolo_file_labels_to_numpy(data_y_filename)
        aligned_data_x, aligned_data_y = utils.proc_data.align_obp_predicted_and_groundtruth_data(data_x, data_y)
        return aligned_data_x, aligned_data_y, filename_mapping


    def autoload_file_to_numpy(self, data_x_filename: str, data_y_filename: Optional[str]) -> Tuple[np.ndarray, Optional[np.ndarray], dict]:
        """
        Load prediction and groundtruth bounding boxes from CSV and JSON files.

        Returns
        -------
        Tuple[np.ndarray, Optional[np.ndarray], dict]
            data_x: Shape (N, 5), with each row:
                [frame_id, x_min, y_min, x_max, y_max]
            data_y: Shape (M, 5), with each row:
                [image_id, x_min, y_min, x_max, y_max]
            filename_mapping: dict mapping frame_id to image_id

        Example:
            frame_000348.png -> frame_id = 348
        """
        data_x = self.autoload_prediction_file_to_numpy(data_x_filename)
        data_y = self.autoload_annotation_file_to_numpy(data_y_filename) if data_y_filename is not None else None

        # Create a mapping from frame_id to image_id
        filename_mapping = {}
        if data_y is not None:
            for row in data_y:
                image_id = int(row[0])
                frame_id = int(row[0])  # Assuming frame_id is the same as image_id for this example
                filename_mapping[frame_id] = image_id

        if data_y_filename is None:
            return data_x, None, filename_mapping

        aligned_data_x, aligned_data_y = utils.proc_data.align_obp_predicted_and_groundtruth_data(data_x, data_y)
        return aligned_data_x, aligned_data_y, filename_mapping


    def autoload_prediction_file_to_numpy(self, filename: str) -> np.ndarray:
        """
        Load prediction bounding boxes from CSV.

        Returns
        -------
        np.ndarray
            Shape (N, 5), with each row:
            [frame_id, x_min, y_min, x_max, y_max]

        Example:
            frame_000348.png -> frame_id = 348
        """
        df = pd.read_csv(filename)

        frame_ids = (
            df["image_name"]
            .str.extract(r"frame_(\d+)\.png")[0]
            .astype(int)
        )

        predictions = np.column_stack([
            frame_ids.to_numpy(),
            df["x_min"].to_numpy(),
            df["y_min"].to_numpy(),
            df["x_max"].to_numpy(),
            df["y_max"].to_numpy(),
        ])

        return predictions


    def autoload_annotation_file_to_numpy(self, filename: str) -> np.ndarray:
        """
        filename: path to the JSON file containing predictions in the following format:
        {
            "licenses": [
                {
                    "name": "",
                    "id": 0,
                    "url": ""
                }
            ],
            "info": {
                "contributor": "",
                "date_created": "",
                "description": "",
                "url": "",
                "version": "",
                "year": ""
            },
            "categories": [
                {
                    "id": 1,
                    "name": "pallet",
                    "supercategory": "",

                    "keypoints": [
                        "corner1",
                        "corner2",
                        "corner3",
                        "corner4",
                        "center"
                    ],

                    "skeleton": [
                        [1, 2],
                        [3, 4],
                        [1, 5],
                        [2, 3],
                        [4, 5],
                        [2, 5],
                        [4, 1],
                        [3, 5]
                    ]
                }
            ],
            "images": [
                {
                    "id": 1,
                    "width": 1280,
                    "height": 720,
                    "file_name": "frame_000000.png",
                    "license": 0,
                    "flickr_url": "",
                    "coco_url": "",
                    "date_captured": 0
                },
                ...
            ],
            "annotations": [
                {
                    "id": 563,
                    "image_id": 295,
                    "category_id": 1,

                    "segmentation": [],

                    "area": 6481.5975,

                    "bbox": [
                        482.03,
                        370.35,
                        176.37,
                        36.75
                    ],

                    "iscrowd": 0,

                    "attributes": {
                        "occluded": False,
                        "track_id": 0,
                        "keyframe": False
                    },

                    "keypoints": [
                        482.81, 407.10, 2,
                        658.40, 401.63, 2,
                        656.70, 370.35, 2,
                        482.03, 374.46, 2,
                        569.55, 391.70, 2
                    ],

                    "num_keypoints": 5
                },
                ...
            ]
        }
        Returns rows as:
        [image_id, x_min, y_min, x_max, y_max]
        """
        with open(filename, "r") as f:
            data = json.load(f)

        # Map:
        # image_id -> frame filename
        image_id_to_name = {
            image["id"]: image["file_name"]
            for image in data["images"]
        }

        annotations = []

        for annotation in data["annotations"]:
            image_id = annotation["image_id"]
            # Get the corresponding frame name
            frame_name = image_id_to_name[image_id]
            # Extract the frame ID from the frame name
            frame_match = re.search(r"frame_(\d+)\.png", frame_name)
            if frame_match is None:
                raise ValueError(f"Could not extract frame ID from filename: {frame_name}")
            frame_id = int(frame_match.group(1))
            
            x_min, y_min, width, height = annotation["bbox"]

            x_max = x_min + width
            y_max = y_min + height

            annotations.append([
                frame_id,
                x_min,
                y_min,
                x_max,
                y_max,
            ])

        print(f"Loaded {len(annotations)} annotations:", annotations[:5], "...")  # Print first 5 for verification

        return np.asarray(annotations, dtype=float)
    

    def dataset_analysis(self, data_y: np.ndarray) -> None:
        num_objects = sum(arr.shape[0] for arr in data_y)
        # print(f"Number of groundtruth objects in dataset: {num_objects}")

        # Define thresholds (COCO-style, scaled for normalized coordinates)
        # Here assuming 1x1 image, so thresholds are:
        # small < 0.01, medium 0.01-0.09, large >= 0.09
        area_thresholds = [0.01, 0.09]  # small < 0.01, medium 0.01-0.09, large >= 0.09

        all_data = np.concatenate(data_y, axis=0)

        # Histogram of classes in dataset
        # self.create_class_histogram(all_data[:, 0]) # for coco dataset
        self.create_class_histogram(all_data[:, 1]) # for obp/hmo dataset

        # Histogram of classes and sizes
        # self.create_cls_bbox_histogram(all_data[:,0], all_data[:,-4:], area_thresholds=area_thresholds) # for coco dataset
        self.create_cls_bbox_histogram(all_data[:,1], all_data[:,-4:], area_thresholds=area_thresholds) # for obp/hmo dataset

        # Histogram of bbox sizes
        self.create_bbox_size_histogram(all_data[:,-4:], area_thresholds=area_thresholds)
        return
    

    def create_class_histogram(self, data: np.ndarray, save_img: bool = True) -> None:
        class_ids, counts = np.unique(data.astype(int), return_counts=True)
        class_counts = dict(zip(class_ids, counts))
        if save_img:
            classes = list(class_counts.keys())
            counts = list(class_counts.values())
            plt.figure()
            plt.bar(classes, counts)
            plt.xlabel("Class ID")
            plt.ylabel("Number of instances")
            plt.title("Instances per Class")
            # plt.show()
            # Save the figure
            plt.savefig("class_counts.png", dpi=300, bbox_inches="tight")  # PNG file
            plt.close()  # Close the plot to free memory
        return
    

    def create_cls_bbox_histogram(self, data_cls: np.ndarray, data_bbox: np.ndarray, save_img: bool = True, area_thresholds: List[float] = [0.01, 0.09]) -> None:
        # Compute normalized area (w*h)
        areas = data_bbox[:, 2] * data_bbox[:, 3]  # normalized area

        small_thr = area_thresholds[0]
        medium_thr = area_thresholds[1]

        size_category = []
        for a in areas:
            if a < small_thr:
                size_category.append("small")
            elif a < medium_thr:
                size_category.append("medium")
            else:
                size_category.append("large")

        size_category = np.array(size_category)

        # Now, create a count per class and per size
        classes = np.unique(data_cls.astype(int))

        # Prepare data for plotting
        counts_dict = {cls: {"small":0, "medium":0, "large":0} for cls in classes}

        for cls, sz in zip(data_cls.astype(int), size_category):
            # if cls == 0:
            #     continue  # skip person class
            counts_dict[cls][sz] += 1

        # Plot histogram
        if save_img:
            fig, ax = plt.subplots(figsize=(8,5))

            size_labels = ["small", "medium", "large"]
            bar_width = 0.2
            x = np.arange(len(classes))

            for i, sz in enumerate(size_labels):
                counts = [counts_dict[cls][sz] for cls in classes]
                ax.bar(x + i*bar_width, counts, width=bar_width, label=sz)

            ax.set_xticks(x + bar_width)
            ax.set_xticklabels([str(int(c)) for c in classes])
            ax.set_xlabel("Class ID")
            ax.set_ylabel("Number of instances")
            ax.set_title("Instances per Class and Area Size")
            ax.legend()
            plt.tight_layout()

            # Save figure
            plt.savefig("class_size_histogram.png", dpi=300, bbox_inches="tight")
            plt.close()

        return
    

    def create_bbox_size_histogram(self, data_bbox: np.ndarray, save_img: bool = True, area_thresholds: List[float] = [0.01, 0.09]) -> None:
        # Compute normalized area (w*h)
        areas = data_bbox[:, 2] * data_bbox[:, 3]  # normalized area

        small_thr = area_thresholds[0]
        medium_thr = area_thresholds[1]

        small = np.sum(areas < small_thr)
        medium = np.sum((areas >= small_thr) & (areas < medium_thr))
        large = np.sum(areas >= medium_thr)

        # Plot
        labels = ["Small", "Medium", "Large"]
        counts = [small, medium, large]

        if save_img:
            plt.figure()
            plt.bar(labels, counts)
            plt.xlabel("Bounding Box Size")
            plt.ylabel("Count")
            plt.title("Bounding Box Size Distribution")

            # Save figure
            plt.savefig("bbox_size_histogram.png", dpi=300, bbox_inches="tight")
            plt.close()

    

    