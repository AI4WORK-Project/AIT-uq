import mccp_lib.utils as utils

import json
import re
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional
from torchvision.datasets import CocoDetection


class DatasetLoader():
    def __init__(self) -> None:
        self.dataset_type = "coco"
        self.data_format = "cxcywh"
        self.datapath_x = []
        self.datapath_y = []
        self.img_widths = []
        self.img_heights = []
        self.filename_mapping = {}
        self.num_classes = 0
        self.pred_cls_idx = 0
        self.pred_probs_start_idx = 0
        self.gt_cls_idx = 0


    def load_data(self,
                  dataset_type: str,
                  data_path: str = "/data/coco/val2017", 
                  ann_path: Optional[str] = None,
                  qdc_limit: Optional[int] = 200) -> Tuple[List[str], List[np.ndarray]]:
        
        self.dataset_type = dataset_type
        
        if self.dataset_type == "coco80":
            images = []
            annotations = []
            self.img_widths = []
            self.img_heights = []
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
            # try:
            for img_path in img_paths:
                img = Image.open(img_path).convert("RGB")
                images.append(np.array(img))
                self.datapath_x.append(str(img_path))
                self.img_widths.append(img.width)
                self.img_heights.append(img.height)
                if label_dir is not None:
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
            # except Exception as e:
            #     print(f"Error loading labels: {e}")

            data_y = annotations if label_dir is not None else None
            data_x = images

            return data_x, data_y
        
        elif self.dataset_type =="coco90":
            images = []
            annotations = []
            self.img_widths = []
            self.img_heights = []
            self.data_format = "cxcywh"
            img_format = "jpg" # {jpg, png}
            self.num_classes = 90  # COCO original has 90 classes (+ background)
            self.pred_cls_idx = 0
            self.pred_probs_start_idx = 2
            self.gt_cls_idx = 0

            dataset = CocoDetection(root=data_path, annFile=ann_path)
            number_of_images = len(dataset)
            for idx in range(number_of_images):
                image, target = dataset[idx]
                img_width, img_height = image.size
                self.img_widths.append(img_width)
                self.img_heights.append(img_height)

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

        
        elif self.dataset_type == "eterry":
            images = []
            annotations = []
            self.img_widths = []
            self.img_heights = []
            self.data_format = "cxcywh"
            img_format = "png" # {jpg, png} # TODO: make input argument
            self.num_classes = 2  # ETERRY has 2 classes

            # Load ETERRY dataset with Ultralytics
            img_dir = Path(data_path)
            try:
                label_dir = Path(ann_path)
            except TypeError:
                label_dir = None
            # Get all image paths
            # img_paths = sorted(list(img_dir.glob("*.jpg")))   # or "*.png" if needed
            img_paths = sorted(list(img_dir.glob("*." + img_format)))   # or "*.png" if needed
            try:
                for img_path in img_paths:
                    label_path = label_dir / (img_path.stem + ".txt")
                    
                    # Load image and get dimensions
                    img = Image.open(img_path).convert("RGB")
                    img_width, img_height = img.size
                    self.img_widths.append(img_width)
                    self.img_heights.append(img_height)
                    
                    if label_path.exists():
                        # Load YOLO label file: cls cx cy w h
                        try:
                            arr = np.loadtxt(label_path, ndmin=2)
                            
                            # If arr has coordinate data (last 4 columns), convert from xyxy to ncxcywh
                            if arr.shape[1] >= 5:  # Has class + 4 coordinates
                                # Convert xyxy coordinates (last 4 columns) to normalized cxcywh
                                xyxy_coords = arr[:, -4:]  # Last 4 columns
                                ncxcywh_coords = utils.proc_data.xyxy_to_ncxcywh(xyxy_coords, img_width, img_height)
                                
                                # Replace last 4 columns with converted coordinates
                                arr[:, -4:] = ncxcywh_coords
                            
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

            # Convert to NumPy array
            data_y = annotations
            data_x = images

            # filenames, filename_mapping = utils.proc_data.load_csv_with_frame_mapping(data_x_filename)
            # data_x = utils.proc_data.obp_yolo_file_predictions_to_numpy(data_x_filename)
            # aligned_data_x, aligned_data_y = utils.proc_data.align_obp_predicted_and_groundtruth_data(data_x, data_y)

            # data_x, data_y = utils.proc_data.batch_obp_yolo_data(data_x, data_y, batch_size=1)

            return data_x, data_y

        elif self.dataset_type == "npy":
            # TODO: no widths/heights registered
            self.img_widths = []
            self.img_heights = []
            self.data_format = "xyxy"
            self.num_classes = 0 # TODO: set based on dataset
            data_x = self.load_npy_data(data_path)
            data_y = None
            if ann_path is not None:
                data_y = self.load_npy_data(ann_path)
            return data_x, data_y
        
        elif self.dataset_type == "obp":
            # TODO: no widths/heights registered
            self.img_widths = []
            self.img_heights = []
            self.data_format = "xyxy"
            self.num_classes = 2  # OBP has 2 classes
            self.pred_cls_idx = 1
            self.pred_probs_start_idx = 3
            self.gt_cls_idx = 1
            data_x, data_y, self.filename_mapping = self.obp_yolo_file_to_numpy(data_path, ann_path)
            data_x, data_y = utils.proc_data.batch_obp_yolo_data(data_x, data_y, batch_size=1)
            data_x = np.array(data_x)
            data_y = np.array(data_y) if data_y is not None else None
            return data_x, data_y

        elif self.dataset_type == "cityscapes":
            images = []
            annotations = []
            self.img_widths = []
            self.img_heights = []
            self.data_format = "cxcywh"
            img_format = "png"  # leftImg8bit images are stored as png
            # Instance categories used for detection that match the COCO dataset classes. 
            # The Cityscapes dataset has more classes, but we will only use these for detection.
            class_to_idx = {"person":0, "rider":0, "bicycle":1, "car":2, "motorcycle":3, "bus":5, "on rails":6, "truck":7, "traffic light":9}
            self.num_classes = max(class_to_idx.values()) + 1 # len(class_to_idx)
            self.pred_cls_idx = 0
            self.pred_probs_start_idx = 2
            self.gt_cls_idx = 0

            # data_path -> .../leftImg8bit[/split][/city], ann_path -> .../gtFine[/split][/city]
            img_root = Path(data_path)
            ann_root = Path(ann_path) if ann_path is not None else None

            img_paths = sorted(img_root.rglob("*_leftImg8bit." + img_format))

            for img_path in img_paths:
                img = Image.open(img_path).convert("RGB")
                img_width, img_height = img.size
                self.img_widths.append(img_width)
                self.img_heights.append(img_height)

                arr = np.zeros((0, 5))
                label_path = None
                if ann_root is not None:
                    rel_dir = img_path.relative_to(img_root).parent
                    label_name = img_path.name.replace(
                        "_leftImg8bit." + img_format, "_gtFine_polygons.json"
                    )
                    label_path = ann_root / rel_dir / label_name

                if label_path is not None and label_path.exists():
                    try:
                        with open(label_path, "r") as f:
                            gt = json.load(f)

                        boxes = []
                        for obj in gt.get("objects", []):
                            label = obj.get("label")
                            if label not in class_to_idx:
                                continue
                            polygon = np.array(obj["polygon"], dtype=float)
                            x1, y1 = polygon[:, 0].min(), polygon[:, 1].min()
                            x2, y2 = polygon[:, 0].max(), polygon[:, 1].max()
                            boxes.append([class_to_idx[label], x1, y1, x2 - x1, y2 - y1])

                        if len(boxes) > 0:
                            arr = np.array(boxes, dtype=float)
                            arr[:, 1:5] = utils.proc_data.axywh_to_ncxcywh(
                                arr[:, 1:5], img_width, img_height
                            )

                        self.datapath_y.append(str(label_path))
                    except Exception as e:
                        print(f"Error loading labels: {e}")
                        arr = np.zeros((0, 5))
                        self.datapath_y.append(str(''))
                else:
                    self.datapath_y.append(str(''))

                images.append(np.array(img))
                annotations.append(arr)
                self.datapath_x.append(str(img_path))

            data_x = images
            data_y = annotations if ann_root is not None else None

            return data_x, data_y
        

        elif self.dataset_type == "bdd100k":
            images = []
            annotations = []
            self.img_widths = []
            self.img_heights = []
            self.data_format = "cxcywh"
            img_format = "jpg"  # BDD100K images are stored as jpg
            # "traffic sign"
            # BDD100K has more classes, but we will only use these for detection, that match the COCO dataset classes.
            class_to_idx = {"person":0, "rider":0, "bicycle":1, "car":2, "motorcycle":3, "bus":5, "train":6, "truck":7, "traffic light":9}
            self.num_classes = max(class_to_idx.values()) + 1 # len(class_to_idx)
            self.pred_cls_idx = 0
            self.pred_probs_start_idx = 2
            self.gt_cls_idx = 0

            # data_path -> image directory, ann_path -> directory with one JSON file per image
            img_dir = Path(data_path)
            ann_dir = Path(ann_path) if ann_path is not None else None

            img_paths = sorted(img_dir.glob("*." + img_format))

            # # img_paths in val set has 10K images
            # # Load a random subset of these images.
            # num_img_subset = 5000  # Load only 5000 images
            # if len(img_paths) > num_img_subset:
            #     img_paths = sorted(np.random.choice(img_paths, size=num_img_subset, replace=False))

            for img_path in img_paths:
                img = Image.open(img_path).convert("RGB")
                img_width, img_height = img.size
                self.img_widths.append(img_width)
                self.img_heights.append(img_height)

                arr = np.zeros((0, 5))
                label_path = ann_dir / (img_path.stem + ".json") if ann_dir is not None else None

                if label_path is not None and label_path.exists():
                    try:
                        with open(label_path, "r") as f:
                            gt = json.load(f)

                        # Support both the per-image "frames" format and a flat "labels" list
                        if "frames" in gt:
                            objects = gt["frames"][0].get("objects", []) if gt["frames"] else []
                        else:
                            objects = gt.get("labels", [])

                        boxes = []
                        for obj in objects:
                            category = obj.get("category")
                            box2d = obj.get("box2d")
                            if category not in class_to_idx or box2d is None:
                                continue
                            x1, y1 = box2d["x1"], box2d["y1"]
                            x2, y2 = box2d["x2"], box2d["y2"]
                            boxes.append([class_to_idx[category], x1, y1, x2 - x1, y2 - y1])

                        if len(boxes) > 0:
                            arr = np.array(boxes, dtype=float)
                            arr[:, 1:5] = utils.proc_data.axywh_to_ncxcywh(
                                arr[:, 1:5], img_width, img_height
                            )

                        self.datapath_y.append(str(label_path))
                    except Exception as e:
                        print(f"Error loading labels: {e}")
                        arr = np.zeros((0, 5))
                        self.datapath_y.append(str(''))
                else:
                    self.datapath_y.append(str(''))

                images.append(np.array(img))
                annotations.append(arr)
                self.datapath_x.append(str(img_path))

            data_x = images
            data_y = annotations if ann_dir is not None else None

            return data_x, data_y

        elif self.dataset_type == "healthcare":
            # Load healthcare dataset: data_path and ann_path point to the same csv file
            df = pd.read_csv(data_path)
            df = df.dropna(subset=["hr", "hrv", "stress_index"]).reset_index(drop=True)

            self.datapath_x = [str(data_path)]
            self.datapath_y = [str(ann_path if ann_path is not None else data_path)]

            data_x = df[["hr", "hrv"]].to_numpy(dtype=float)
            data_y = df[["stress_index"]].to_numpy(dtype=float)

            return data_x, data_y

        elif self.dataset_type == "qdc":
            images = []
            annotations = []
            self.img_widths = []
            self.img_heights = []
            self.data_format = "cxcywh"
            img_format = "jpg" # {jpg, png}
            self.num_classes = 14  # 14 grape varieties in QDC dataset
            self.pred_cls_idx = 0
            self.pred_probs_start_idx = 2
            self.gt_cls_idx = 0

            img_dir = Path(data_path)
            try:
                label_dir = Path(ann_path)
            except TypeError:
                label_dir = None
            # Get all image paths
            img_paths = sorted(list(img_dir.glob("*." + img_format)))[:qdc_limit]

            for img_path in img_paths:
                img = Image.open(img_path).convert("RGB")
                images.append(np.array(img))
                self.datapath_x.append(str(img_path))
                self.img_widths.append(img.width)
                self.img_heights.append(img.height)
                if label_dir is not None:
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
            # except Exception as e:
            #     print(f"Error loading labels: {e}")

            data_y = annotations if label_dir is not None else None
            data_x = images

            return data_x, data_y

        elif self.dataset_type == "qdc_drone":
            images = []
            annotations = []
            self.img_widths = []
            self.img_heights = []
            self.data_format = "cxcywh"
            img_format = "jpg" # {jpg, png}
            self.num_classes = 1  # single class (Leaf) in QDC drone dataset
            self.pred_cls_idx = 0
            self.pred_probs_start_idx = 2
            self.gt_cls_idx = 0

            img_dir = Path(data_path)
            try:
                label_dir = Path(ann_path)
            except TypeError:
                label_dir = None
            # Get all image paths
            img_paths = sorted(list(img_dir.glob("*." + img_format)))[:qdc_limit]

            for img_path in img_paths:
                img = Image.open(img_path).convert("RGB")
                images.append(np.array(img))
                self.datapath_x.append(str(img_path))
                self.img_widths.append(img.width)
                self.img_heights.append(img.height)
                if label_dir is not None:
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
            # except Exception as e:
            #     print(f"Error loading labels: {e}")

            data_y = annotations if label_dir is not None else None
            data_x = images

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
             # self.img_widths : (list) includes the widths of the images
             # # self.img_heights : (list) includes the heights of the images
             # Return data_x and data_y, of numpy format, that include the data and groundtruth.
             raise ValueError("Custom dataset had no function to be loaded. \nPlease complete the loading function in mccp_lib/datasets/loader.py.")

        return
    

    def load_npy_data(self, data_file: str) -> Tuple[np.ndarray, np.ndarray]:
        # data format: .npy
        data = np.load(data_file)
        return data


    def obp_yolo_file_to_numpy(self, data_x_filename: str, data_y_filename: Optional[str]) -> Tuple[np.ndarray, Optional[np.ndarray], dict]:
        filenames, filename_mapping = utils.proc_data.load_csv_with_frame_mapping(data_x_filename)
        data_x = utils.proc_data.obp_yolo_file_predictions_to_numpy(data_x_filename)

        if data_y_filename is None:
            return data_x, None, filename_mapping
        
        data_y = utils.proc_data.obp_yolo_file_labels_to_numpy(data_y_filename)
        aligned_data_x, aligned_data_y = utils.proc_data.align_obp_predicted_and_groundtruth_data(data_x, data_y)
        return aligned_data_x, aligned_data_y, filename_mapping
    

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

    

    