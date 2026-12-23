import mccp_lib.models.cnn as cnn_model
import mccp_lib.models.mqnn as mqnn_model

from pyexpat import model
import onnx
import os

from torchvision.models import resnet50, ResNet50_Weights
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights
from tensorflow.keras.backend import clear_session
# from torchvision.utils import draw_bounding_boxes
# from torchvision.transforms.functional import to_pil_image
import torch.nn.functional as F

from transformers import DetrForObjectDetection, DetrImageProcessor

import torch
import numpy as np
import tensorflow as tf
import onnx
import tf2onnx
from PIL import Image
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
import torchvision
from torchvision.ops import boxes as box_ops
import math
from typing import Union, List, Tuple, Optional, Any, Dict


class Model():
    def __init__(self,
                 model_path: str = "",
                 model_type: str = "cnn") -> None:
        self.model = None
        self.model_type = model_type
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        

    def _print_device(self, what: str, device: Any) -> None:
        """Print a uniformly formatted message showing which device something is on."""
        print(f"[{self.model_type}] {what} loaded on device: {device}")

    def set_model(self, model_path: str = "") -> Any:

        if model_path:
            # load pre-trained model
            self.model = self.load_model(model_path=model_path)
        else:
            # train self-defined model
            self.model = self.train_model()

        return self.model          


    def load_model(self, model_path: str = "") -> Any:

        self._print_device("Model", self.device)

        if self.model_type == "onnx":
            self.model = onnx.load(model_path + ".onnx")
            # Check the ONNX model
            onnx.checker.check_model(model)
            print("The ONNX model is valid.")
            return self.model
            
        elif self.model_type == "h5":
            # Create the same model from json and load weights
            json_file_loaded = open(model_path + '.json','r')
            loaded_model_json = json_file_loaded.read()
            # load model using the saved json file
            self.model = tf.keras.models.model_from_json(loaded_model_json)
            #load weights into newly loaded_model
            self.model.load_weights(model_path + '.h5')
            return self.model

        elif self.model_type == "torch": # pt format
            self.model = torch.hub.load('.', 'custom', path=model_path, source='local')
            self.model = self.model.to(self.device)
            self.model.eval()
            self.enable_dropout()
            return self.model

        elif self.model_type == "resnet50":
            print("Loading ResNet50 model...")
            # model = models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
            self.model = resnet50(weights=ResNet50_Weights.DEFAULT)
            self.model = self.model.to(self.device)
            self.model.eval()
            self.enable_dropout()
            return self.model

        elif self.model_type == "fasterrcnn":
            print("Loading Faster R-CNN model...")
            # Step 1: Initialize model with the best available weights
            self.model = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT, box_score_thresh=0.9)
            self.model = self.model.to(self.device)
            self.model.eval()
            # self.enable_dropout()
            return self.model

        elif self.model_type == "yolov11":
            print("Loading YOLOv11 model...")
            # Load a model
            if model_path == "pretrained":
                print("Loading pretrained YOLOv11n model...")
                self.model = YOLO("models/yolo/yolov11n.pt")  # pretrained YOLOv11n model
            else:
                # Try to load custom model
                if os.path.exists(model_path + '.pt'):
                    print(f"Loading custom YOLOv11 model from {model_path}.pt")
                    self.model = YOLO(model_path + '.pt')  # custom YOLOv11 model
                elif os.path.exists(model_path):
                    print(f"Loading custom YOLOv11 model from {model_path}")
                    self.model = YOLO(model_path)  # custom YOLOv11 model
                else:
                    print(f"Custom model path not found: {model_path}")
                    print("Falling back to pretrained YOLOv11n model...")
                    self.model = YOLO("models/yolo/yolov11n.pt")  # pretrained YOLOv11n model
            self.model = self.model.to(self.device)
            # YOLO.to() should already move the underlying nn.Module, but move it explicitly to be certain.
            self.model.model = self.model.model.to(self.device)
            print(f"YOLOv11 model is on device: {next(self.model.model.parameters()).device}")
            return self.model

        elif self.model_type == "yolov8":
            print("Loading YOLOv8 model...")
            # Load a model
            self.model = YOLO("models/yolo/yolov8n.pt")  # pretrained YOLO8 model
            self.model = self.model.to(self.device)
            return self.model

        elif self.model_type == "yolov5":
            print("Loading YOLOv5 model...")
            # yolov5's select_device() needs a GPU index (e.g. "0"), not the bare "cuda" string.
            yolov5_device = str(self.device.index or 0) if self.device.type == "cuda" else "cpu"
            # Check if we want pretrained model or custom model
            if model_path == "pretrained":
                print("Loading pretrained YOLOv5n model...")
                self.model = torch.hub.load('ultralytics/yolov5', 'yolov5n', autoshape=False, device=yolov5_device)
            else:
                # Try to load custom model
                if os.path.exists(model_path + '.pt'):
                    print(f"Loading custom YOLOv5 model from {model_path}.pt")
                    self.model = torch.hub.load('ultralytics/yolov5', 'custom', path=model_path + '.pt', autoshape=False, device=yolov5_device)
                elif os.path.exists(model_path):
                    print(f"Loading custom YOLOv5 model from {model_path}")
                    self.model = torch.hub.load('ultralytics/yolov5', 'custom', path=model_path, autoshape=False, device=yolov5_device)
                else:
                    print(f"Custom model path not found: {model_path}")
                    print("Falling back to pretrained YOLOv5n model...")
                    self.model = torch.hub.load('ultralytics/yolov5', 'yolov5n', autoshape=False, device=yolov5_device)
            
            self.model = self.model.to(self.device)
            return self.model

        elif self.model_type == "detr":
            print("Loading DETR model...")
            self.model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50")#, device_map="auto")
            self.model = self.model.to(self.device)
            self.model.eval()
            # # enable dropout in transformer layers only
            # for module in self.model.modules():
            #     if hasattr(module, "dropout") or hasattr(module, "activation_dropout"):
            #         module.train()   # IMPORTANT: overrides eval for dropout only
            return self.model

        elif self.model_type == "qdc_detection":
            print("Loading QDC detection model...")
            self.model = YOLO(model_path)
            self.model.model = self.model.model.to(self.device)      
            print(f"Model is on device: {next(self.model.model.parameters()).device}")
            return self.model
            
        elif self.model_type == "qdc_detection_dronedata":
            print("Loading QDC drone data detection model...")
            self.model = YOLO(model_path)
            self.model.model = self.model.model.to(self.device)      
            print(f"Model is on device: {next(self.model.model.parameters()).device}")
            return self.model
            
        elif self.model_type == "custom":
             # Add custom model in self.model and return self.model
             raise ValueError("Custom model cannot be loaded because function in /mccp_lib/models/loader.py is incomplete.")

        else:
            raise ValueError("Invalid model type.")
    

    def train_model(self, **kwargs: Any) -> Any:
        if self.model_type == "cnn":
            model = cnn_model.train_cnn_model(**kwargs)
        elif self.model_type == "mqnn":
            model = mqnn_model.train_mqnn_model(**kwargs)
        else:
            raise ValueError("Invalid model type. Choose from 'cnn' or 'mqnn'.")
        return model
    

    def prediction(self, data: Union[np.ndarray, List[np.ndarray], str, Any]) -> Union[np.ndarray, List[np.ndarray]]:

        if self.model_type == "resnet50":

            # Convert NumPy array → PIL Image
            data = Image.fromarray(data)

            # Step 2: Initialize the inference transforms
            preprocess = ResNet50_Weights.DEFAULT.transforms()
            # Step 3: Apply inference preprocessing transforms
            batch = preprocess(data).unsqueeze(0).to(self.device)
            # Step 4: Use the model and print the predicted category
            prediction = self.model(batch).squeeze(0).softmax(0)
            clear_session()

        elif self.model_type == "fasterrcnn":
            # Support single image (H, W, C) and batch input (B, H, W, C).
            if isinstance(data, list):
                input_images = data
            elif isinstance(data, np.ndarray) and data.ndim == 4:
                input_images = [img for img in data]
            else:
                input_images = [data]

            pil_images = [Image.fromarray(img) for img in input_images]

            # Step 2: Initialize the inference transforms
            weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
            preprocess = weights.transforms()

            # Step 3: Apply inference preprocessing transforms
            batch = [preprocess(img).to(self.device) for img in pil_images]

            # Step 4: Use the model and visualize the prediction
            original_image_sizes = [(img.height, img.width) for img in pil_images]
            detections_batch = self._fasterrcnn_forward_with_class_probs(
                images=batch,
                original_image_sizes=original_image_sizes,
            )

            # prediction of a single image (numpy: (N, 96)) is in the format: [cls, conf, p(class1), p(class2), ..., x1, y1, x2, y2]
            # where the box coordinates are in absolute xyxy format (not normalized)

            batch_predictions = []

            for img, detections in zip(pil_images, detections_batch):
                boxes = detections["boxes"] # (N, 4) in xyxy format
                conf = detections["scores"] # (N,)
                cls = detections["labels"].float() # (N,)
                probs = detections["class_probs"] # (N, num_classes_without_background)

                if boxes.numel() == 0:
                    detection_rows = torch.zeros(
                        (0, 2 + probs.shape[1] + 4),
                        dtype=probs.dtype,
                        device=probs.device,
                    )
                else:
                    boxes_cxcywh = self.xyxy2cxcywh(boxes)

                    # Normalize box coordinates to [0, 1] using original image size.
                    norm_gain = torch.tensor(
                        [img.width, img.height, img.width, img.height],
                        device=boxes_cxcywh.device,
                        dtype=boxes_cxcywh.dtype,
                    )
                    boxes_cxcywh = (boxes_cxcywh / norm_gain).clamp(0.0, 1.0)

                    labels_col = cls.unsqueeze(1)
                    scores_col = conf.unsqueeze(1)
                    probs_col = probs
                    detection_rows = torch.cat(
                        [labels_col, scores_col, probs_col, boxes_cxcywh],
                        dim=1,
                    )

                batch_predictions.append(detection_rows.cpu().numpy())

            clear_session()

            if len(batch_predictions) == 1:
                prediction = batch_predictions[0]
            else:
                prediction = batch_predictions

            # prediction (numpy: (B, N, 96)) is in the format: [cls, conf, p(class1), p(class2), ..., cx, cy, w, h]
            # where the box coordinates are normalized
        
        elif self.model_type == "h5":
            prediction = self.model(np.expand_dims(data, axis=0), training=True, 
                                     verbose=0)
            clear_session()

        elif self.model_type == "yolov11":
            # Support single image (H, W, C) and batch input (list or (B, H, W, C) array).
            if isinstance(data, list):
                input_images = data
            elif isinstance(data, np.ndarray) and data.ndim == 4:
                input_images = [img for img in data]
            else:
                input_images = [data]

            letterbox = LetterBox(new_shape=(640, 640), stride=32, auto=False)
            processed_images = [letterbox(image=img) for img in input_images]
            batch_np = np.stack(
                [np.transpose(img.astype(np.float32) / 255.0, (2, 0, 1)) for img in processed_images],
                axis=0,
            ) # (B, C, H, W)
            img_tensor = torch.from_numpy(batch_np)
            img_tensor = img_tensor.to(next(self.model.model.parameters()).device)

            conf_thres = 0.25 # confidence threshold
            iou_threshold = 0.45 # IoU threshold for NMS
            _, _, in_h, in_w = img_tensor.shape
            norm_gain = torch.tensor([in_w, in_h, in_w, in_h], dtype=img_tensor.dtype)

            batch_predictions = []
            with torch.no_grad():
                results = self.model.model(img_tensor)  # true raw predictions
                raw_predictions = results[0] # (B, 84, N)

                for i in range(raw_predictions.shape[0]):
                    boxes = raw_predictions[i, :4, :] # (4, N) in cxcywh format
                    probs = raw_predictions[i, 4:, :] # class probabilities: (80, N)
                    conf = probs.max(dim=0).values # objectness confidence (N,)
                    cls = probs.max(dim=0).indices # predicted class (N,)
                    boxes = boxes.transpose(0, 1) # (N, 4) in cxcywh format
                    probs = probs.transpose(0, 1) # (N, 80)

                    # NMS
                    keep = conf > conf_thres
                    conf = conf[keep]
                    cls = cls[keep]
                    probs = probs[keep]
                    boxes = boxes[keep]

                    # Normalize cxcywh coordinates to [0, 1] using current model input size.
                    gain = norm_gain.to(device=boxes.device, dtype=boxes.dtype)
                    boxes = (boxes / gain).clamp(0.0, 1.0)

                    # NMS (requires xyxy boxes)
                    boxes_xyxy = self.cxcywh2xyxy(boxes)
                    nms_keep = torchvision.ops.nms(boxes_xyxy, conf, iou_threshold=iou_threshold)
                    boxes_cxcywh = self.xyxy2cxcywh(boxes_xyxy[nms_keep])

                    detection_rows = torch.cat(
                        [
                            cls[nms_keep].unsqueeze(1).float(),
                            conf[nms_keep].unsqueeze(1),
                            probs[nms_keep],
                            boxes_cxcywh,
                        ],
                        dim=1,
                    ).cpu().numpy()
                    # detection_rows (numpy: (N, 86)) format: [cls, conf, p(class0)...p(class79), cx, cy, w, h]
                    # where the coordinates are normalized
                    batch_predictions.append(detection_rows)

            prediction = batch_predictions[0] if len(batch_predictions) == 1 else batch_predictions
            clear_session()

        elif self.model_type == "yolov8": # TODO: incomplete

            results = self.model.predict(source=data, save=False, verbose=False, 
                                         conf=0.5, device=self.device)
            boxes = results[0].boxes
            cls = boxes.cls.cpu().numpy()         # shape: (N,)
            conf = boxes.conf.cpu().numpy()       # shape: (N,)
            ncxcywh = boxes.xywhn.cpu().numpy()     # shape: (N, 4)  # normalized cx cy w h
            prediction = np.concatenate([cls[:, None], conf[:, None], ncxcywh], axis=1)
            clear_session()

        elif self.model_type == "yolov5":
            # Support single image (H, W, C) and batch input (list or (B, H, W, C) array).
            if isinstance(data, list):
                input_images = data
            elif isinstance(data, np.ndarray) and data.ndim == 4:
                input_images = [img for img in data]
            else:
                input_images = [data]

            img_tensor = self.numpy_data_to_yolov5_input(input_images)

            results = self.model(img_tensor)
            gn = torch.tensor(img_tensor.shape)[[3, 2, 3, 2]]  # normalization gain whwh
            # Description: results = (cx, cy, w, h, conf, pred_cls)
            nms_results = self.non_max_suppression(results, conf_thres=0.25, iou_thres=0.45) #, conf_thres=0.1, iou_thres=0.3)
            batch_predictions = self.postprocess_yolov5_nms(nms_results, normalization_gain=gn)
            # prediction (numpy: (N, 86)) is in the format: [cls, conf, p(class1), p(class2), ..., x, y, w, h]
            # where the box coordinates are normalized cx, cy, w, h (normalized by the image width and height)
            prediction = batch_predictions[0] if len(batch_predictions) == 1 else batch_predictions
            clear_session()

        elif self.model_type == "detr":
            # Convert a single image or a batch of images to PIL images.
            if isinstance(data, list):
                input_images = data
            elif isinstance(data, np.ndarray) and data.ndim == 4:
                input_images = [img for img in data]
            else:
                input_images = [data]

            pil_images = [Image.fromarray(img.astype("uint8")) for img in input_images]
            # Initialize the inference transforms
            processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
            # Apply inference preprocessing transforms
            inputs = processor(images=pil_images, return_tensors="pt")
            inputs = {key: value.to(self.device) for key, value in inputs.items()} # GPU

            with torch.no_grad():
                outputs = self.model(**inputs)
                clear_session()
 
            target_sizes = torch.tensor(
                [[img.height, img.width] for img in pil_images],
                device=self.device,
            )
            threshold = 0.5

            detections = processor.post_process_object_detection(
                outputs,
                target_sizes=target_sizes,
                threshold=threshold,
            )

            # Keep full class probabilities (excluding no-object and N/A) for each image.
            probs_no_noobj = outputs.logits.softmax(-1)[..., 1:-1]
            batch_predictions = []

            # for img, detections in zip(pil_images, detections_batch):
            for batch_index, image_detections in enumerate(detections):
                image_scores, _ = probs_no_noobj[batch_index].max(-1)
                keep = image_scores > threshold
                image_detections["class_probs"] = probs_no_noobj[batch_index, keep].cpu()
                image_detections["labels"] = image_detections["labels"].cpu()
                image_detections["scores"] = image_detections["scores"].cpu()
                boxes = image_detections["boxes"].cpu()

                boxes_cxcywh = self.xyxy2cxcywh(boxes)
                # Normalize box coordinates to [0, 1] using original image size.
                img = pil_images[batch_index]
                norm_gain = torch.tensor(
                    [img.width, img.height, img.width, img.height],
                    device=boxes_cxcywh.device,
                    dtype=boxes_cxcywh.dtype,
                )
                boxes_cxcywh = (boxes_cxcywh / norm_gain).clamp(0.0, 1.0)

                labels_col = image_detections["labels"].unsqueeze(1).float()
                labels_col = labels_col - 1  # remap foreground labels from 1..90 to 0..89
                scores_col = image_detections["scores"].unsqueeze(1)
                detection_rows = torch.cat(
                    [labels_col, scores_col, image_detections["class_probs"], boxes_cxcywh],
                    dim=1,
                )
                detection_rows = detection_rows[detection_rows[:, 0] != -1] # excluding N/A detections (label 0-1 is N/A)
                batch_predictions.append(detection_rows.numpy())

            prediction = batch_predictions[0] if len(batch_predictions) == 1 else batch_predictions

            # prediction (numpy: (N, 96)) is in the format: [cls, conf, p(class1), p(class2), ..., cx, cy, w, h]
            # where the box coordinates are in normalized cxcywh format

        elif self.model_type == "qdc_detection":
            # Support single image (H, W, C) and batch input (list or (B, H, W, C) array).
            if isinstance(data, list):
                input_images = data
            elif isinstance(data, np.ndarray) and data.ndim == 4:
                input_images = [img for img in data]
            else:
                input_images = [data]


            letterbox = LetterBox(new_shape=(640, 640), stride=32, auto=False)
            processed_images = [letterbox(image=img) for img in input_images]
            batch_np = np.stack(
                [np.transpose(img.astype(np.float32) / 255.0, (2, 0, 1)) for img in processed_images],
                axis=0,
            ) # (B, C, H, W)
            img_tensor = torch.from_numpy(batch_np)
            img_tensor = img_tensor.to(next(self.model.model.parameters()).device)

            conf_thres = 0.25 # confidence threshold
            iou_threshold = 0.45 # IoU threshold for NMS
            _, _, in_h, in_w = img_tensor.shape
            norm_gain = torch.tensor([in_w, in_h, in_w, in_h], dtype=img_tensor.dtype)

            batch_predictions = []
            with torch.no_grad():
                results = self.model.model(img_tensor)  # true raw predictions

                # nms_results = self.non_max_suppression(results, conf_thres=conf_thres, iou_thres=iou_threshold) #, conf_thres=0.1, iou_thres=0.3)
                # batch_predictions = self.postprocess_yolov5_nms(nms_results, normalization_gain=norm_gain)
                # prediction (numpy: (N, 20)) is in the format: [cls, conf, p(class1), p(class2), ..., x, y, w, h]
                # where the box coordinates are normalized cx, cy, w, h (normalized by the image width and height)
                # prediction = batch_predictions[0] if len(batch_predictions) == 1 else batch_predictions
                # clear_session()

                
                raw_predictions = results[0] # (B, 18, N)

                for i in range(raw_predictions.shape[0]):
                    boxes = raw_predictions[i, :4, :] # (4, N) in cxcywh format
                    probs = raw_predictions[i, 4:, :] # class probabilities: (14, N)
                    conf = probs.max(dim=0).values # objectness confidence (N,)
                    cls = probs.max(dim=0).indices # predicted class (N,)
                    boxes = boxes.transpose(0, 1) # (N, 4) in cxcywh format
                    probs = probs.transpose(0, 1) # (N, 14)

                    # NMS
                    keep = conf > conf_thres
                    conf = conf[keep]
                    cls = cls[keep]
                    probs = probs[keep]
                    boxes = boxes[keep]

                    # Normalize cxcywh coordinates to [0, 1] using current model input size.
                    gain = norm_gain.to(device=boxes.device, dtype=boxes.dtype)
                    boxes = (boxes / gain).clamp(0.0, 1.0)


                    # NMS (requires xyxy boxes)
                    boxes_xyxy = self.cxcywh2xyxy(boxes)
                    nms_keep = torchvision.ops.nms(boxes_xyxy, conf, iou_threshold=iou_threshold)
                    boxes_cxcywh = self.xyxy2cxcywh(boxes_xyxy[nms_keep])

                    detection_rows = torch.cat(
                        [
                            cls[nms_keep].unsqueeze(1).float(),
                            conf[nms_keep].unsqueeze(1),
                            probs[nms_keep],
                            boxes_cxcywh,
                        ],
                        dim=1,
                    ).cpu().numpy()
                    # detection_rows (numpy: (N, 20)) format: [cls, conf, p(class0)...p(class13), cx, cy, w, h]
                    # where the coordinates are normalized
                    batch_predictions.append(detection_rows)

            prediction = batch_predictions[0] if len(batch_predictions) == 1 else batch_predictions
            clear_session()
            

        elif self.model_type == "qdc_detection_dronedata":
            # Support single image (H, W, C) and batch input (list or (B, H, W, C) array).
            if isinstance(data, list):
                input_images = data
            elif isinstance(data, np.ndarray) and data.ndim == 4:
                input_images = [img for img in data]
            else:
                input_images = [data]


            letterbox = LetterBox(new_shape=(640, 640), stride=32, auto=False)
            processed_images = [letterbox(image=img) for img in input_images]
            batch_np = np.stack(
                [np.transpose(img.astype(np.float32) / 255.0, (2, 0, 1)) for img in processed_images],
                axis=0,
            ) # (B, C, H, W)
            img_tensor = torch.from_numpy(batch_np)
            img_tensor = img_tensor.to(next(self.model.model.parameters()).device)

            conf_thres = 0.25 # confidence threshold
            iou_threshold = 0.45 # IoU threshold for NMS
            _, _, in_h, in_w = img_tensor.shape
            norm_gain = torch.tensor([in_w, in_h, in_w, in_h], dtype=img_tensor.dtype)

            batch_predictions = []
            with torch.no_grad():
                results = self.model.model(img_tensor)  # true raw predictions

                # nms_results = self.non_max_suppression(results, conf_thres=conf_thres, iou_thres=iou_threshold) #, conf_thres=0.1, iou_thres=0.3)
                # batch_predictions = self.postprocess_yolov5_nms(nms_results, normalization_gain=norm_gain)
                # prediction (numpy: (N, 7)) is in the format: [cls, conf, p(class1), p(class2), ..., x, y, w, h]
                # where the box coordinates are normalized cx, cy, w, h (normalized by the image width and height)
                # prediction = batch_predictions[0] if len(batch_predictions) == 1 else batch_predictions
                # clear_session()

                
                raw_predictions = results[0] # (B, 5, N)

                for i in range(raw_predictions.shape[0]):
                    boxes = raw_predictions[i, :4, :] # (4, N) in cxcywh format
                    probs = raw_predictions[i, 4:, :] # class probabilities: (1, N)
                    conf = probs.max(dim=0).values # objectness confidence (N,)
                    cls = probs.max(dim=0).indices # predicted class (N,)
                    boxes = boxes.transpose(0, 1) # (N, 4) in cxcywh format
                    probs = probs.transpose(0, 1) # (N, 1)

                    # NMS
                    keep = conf > conf_thres
                    conf = conf[keep]
                    cls = cls[keep]
                    probs = probs[keep]
                    boxes = boxes[keep]

                    # Normalize cxcywh coordinates to [0, 1] using current model input size.
                    gain = norm_gain.to(device=boxes.device, dtype=boxes.dtype)
                    boxes = (boxes / gain).clamp(0.0, 1.0)

                    # NMS (requires xyxy boxes)
                    boxes_xyxy = self.cxcywh2xyxy(boxes)
                    nms_keep = torchvision.ops.nms(boxes_xyxy, conf, iou_threshold=iou_threshold)
                    boxes_cxcywh = self.xyxy2cxcywh(boxes_xyxy[nms_keep])

                    detection_rows = torch.cat(
                        [
                            cls[nms_keep].unsqueeze(1).float(),
                            conf[nms_keep].unsqueeze(1),
                            probs[nms_keep],
                            boxes_cxcywh,
                        ],
                        dim=1,
                    ).cpu().numpy()
                    # detection_rows (numpy: (N, 7)) format: [cls, conf, p(class0), cx, cy, w, h]
                    # where the coordinates are normalized
                    batch_predictions.append(detection_rows)

            prediction = batch_predictions[0] if len(batch_predictions) == 1 else batch_predictions
            clear_session()
            

        elif self.model_type in ["onnx", "h5", "torch"]:
             raise ValueError("This model does not have a predict method.")
        elif self.model_type == "custom":
             # Add prediction function for custom model and return the 
             # predictions in numpy format (N, K), where N is the number o
             # f predicted samples and K is the dimension of each prediction
             # K: [cls, conf, p(class1), p(class2), ..., cx, cy, w, h]
             # the (cx, cy, w, h) are normalized values
             raise ValueError("Custom model does not have a prediciton function. Please complete in /mccp_lib/models/loader.py.")
        else: # cnn, mqnn
            if hasattr(self.model, 'predict'):
                prediction = self.model.predict(np.expand_dims(data, axis=0), 
                                                verbose=0)
                clear_session()
            else:
                raise ValueError("The model does not have a predict method.")
            
        return prediction


    def _fasterrcnn_forward_with_class_probs(self,
                                             images: List[torch.Tensor],
                                             original_image_sizes: List[Tuple[int, int]]) -> List[Dict[str, torch.Tensor]]:
        """Run Faster R-CNN internals and keep full class probabilities per kept detection."""
        with torch.no_grad():
            image_list, _ = self.model.transform(images, None)
            # # debug
            # print("Batch tensor shape:", image_list.tensors.shape)
            # print("Individual resized sizes:", image_list.image_sizes)
            features = self.model.backbone(image_list.tensors)
            if isinstance(features, torch.Tensor):
                features = {"0": features}

            proposals, _ = self.model.rpn(image_list, features, None)

            box_features = self.model.roi_heads.box_roi_pool(features, proposals, image_list.image_sizes)
            box_features = self.model.roi_heads.box_head(box_features)
            class_logits, box_regression = self.model.roi_heads.box_predictor(box_features)

            boxes, scores, labels, class_probs = self._fasterrcnn_postprocess_with_class_probs(
                class_logits=class_logits,
                box_regression=box_regression,
                proposals=proposals,
                image_shapes=image_list.image_sizes,
                score_thresh=self.model.roi_heads.score_thresh,
                nms_thresh=self.model.roi_heads.nms_thresh,
                detections_per_img=self.model.roi_heads.detections_per_img,
            )

            detections_batch = []
            for boxes_i, scores_i, labels_i, class_probs_i in zip(boxes, scores, labels, class_probs):
                detections_batch.append(
                    {
                        "boxes": boxes_i,
                        "scores": scores_i,
                        "labels": labels_i,
                        "class_probs": class_probs_i,
                    }
                )

            detections_batch = self.model.transform.postprocess(
                detections_batch, image_list.image_sizes, original_image_sizes
            )

            for detections in detections_batch:
                detections["boxes"] = detections["boxes"].cpu()
                detections["scores"] = detections["scores"].cpu()
                detections["labels"] = detections["labels"].cpu()
                detections["class_probs"] = detections["class_probs"].cpu()

            return detections_batch


    def _fasterrcnn_postprocess_with_class_probs(self,
                                                 class_logits: torch.Tensor,
                                                 box_regression: torch.Tensor,
                                                 proposals: List[torch.Tensor],
                                                 image_shapes: List[Tuple[int, int]],
                                                 score_thresh: float,
                                                 nms_thresh: float,
                                                 detections_per_img: int) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        """Mirror ROI postprocessing while retaining class-probability vectors for selected detections."""
        device = class_logits.device
        num_classes = class_logits.shape[-1]
        num_foreground_classes = num_classes - 1

        pred_boxes = self.model.roi_heads.box_coder.decode(box_regression, proposals)
        pred_scores = F.softmax(class_logits, -1)

        boxes_per_image = [boxes_in_image.shape[0] for boxes_in_image in proposals]
        pred_boxes_list = pred_boxes.split(boxes_per_image, 0)
        pred_scores_list = pred_scores.split(boxes_per_image, 0)

        all_boxes = []
        all_scores = []
        all_labels = []
        all_class_probs = []

        for boxes, scores, image_shape in zip(pred_boxes_list, pred_scores_list, image_shapes):
            boxes = box_ops.clip_boxes_to_image(boxes, image_shape)

            labels = torch.arange(num_classes, device=device)
            labels = labels.view(1, -1).expand_as(scores)

            # Remove background/no-object class (label 0) and keep only foreground probabilities.
            proposal_probs = scores[:, 1:]
            boxes = boxes[:, 1:]
            scores = scores[:, 1:]
            labels = labels[:, 1:]

            proposal_indices = torch.arange(scores.shape[0], device=device)
            proposal_indices = proposal_indices.view(-1, 1).expand_as(scores)

            boxes = boxes.reshape(-1, 4)
            scores = scores.reshape(-1)
            labels = labels.reshape(-1) - 1  # remap foreground labels from 1..90 to 0..89
            proposal_indices = proposal_indices.reshape(-1)

            widths = boxes[:, 2] - boxes[:, 0]
            heights = boxes[:, 3] - boxes[:, 1]
            # check score threshold and box size
            keep = (scores > score_thresh) & (widths >= 1e-2) & (heights >= 1e-2)
            boxes = boxes[keep]
            scores = scores[keep]
            labels = labels[keep]
            proposal_indices = proposal_indices[keep]

            keep = box_ops.batched_nms(boxes, scores, labels, nms_thresh)
            keep = keep[:detections_per_img]

            boxes = boxes[keep]
            scores = scores[keep]
            labels = labels[keep]
            proposal_indices = proposal_indices[keep]
            class_probs = proposal_probs[proposal_indices]

            all_boxes.append(boxes)
            all_scores.append(scores)
            all_labels.append(labels)
            all_class_probs.append(class_probs)

        if not all_boxes:
            empty_boxes = torch.zeros((0, 4), device=device)
            empty_scores = torch.zeros((0,), device=device)
            empty_labels = torch.zeros((0,), dtype=torch.int64, device=device)
            empty_probs = torch.zeros((0, num_foreground_classes), device=device)
            return [empty_boxes], [empty_scores], [empty_labels], [empty_probs]

        return all_boxes, all_scores, all_labels, all_class_probs
    

    def numpy_data_to_yolov5_input(self, numpy_data):
        """
        Convert NumPy array input (single image or list/batch of images) to YOLOv5 expected input format.
        """
        stride = 32 # YOLOv5 default stride (from yolov5/models/common/DetectMultiBackend)

        if isinstance(numpy_data, list):
            input_images = numpy_data
        elif isinstance(numpy_data, np.ndarray) and numpy_data.ndim == 4:
            input_images = [img for img in numpy_data]
        else:
            input_images = [numpy_data]

        imgsz = self.check_img_size(input_images[0].shape[:2], s=stride)  # check image size
        # auto=False forces every image to the same padded size so the batch can be stacked
        auto_pad = len(input_images) == 1
        processed_images = []
        for img in input_images:
            processed = LetterBox(new_shape=imgsz, stride=stride, auto=auto_pad)(image=img)
            processed = processed.astype(np.float32) / 255.0
            processed = np.transpose(processed, (2, 0, 1)) # Convert from HWC → CHW
            processed_images.append(processed)

        img_tensor = torch.from_numpy(np.stack(processed_images, axis=0))
        img_tensor = img_tensor.to(self.device)
        img_tensor = img_tensor.half() if getattr(self.model, "fp16", False) else img_tensor.float()  # uint8 to fp16/32

        return img_tensor
    

    # Overloaded from yolov5/utils/general.py
    def check_img_size(self, imgsz, s=32, floor=0):
        """Adjusts image size to be divisible by stride `s`, supports int or list/tuple input, returns adjusted size."""
        if isinstance(imgsz, int):  # integer i.e. img_size=640
            new_size = max(self.make_divisible(imgsz, int(s)), floor)
        else:  # list i.e. img_size=[640, 480]
            imgsz = list(imgsz)  # convert to list if tuple
            new_size = [max(self.make_divisible(x, int(s)), floor) for x in imgsz]
        return new_size
    

    # Overloaded from yolov5/utils/general.py
    def make_divisible(self, x, divisor):
        """Adjusts `x` to be divisible by `divisor`, returning the nearest greater or equal value."""
        if isinstance(divisor, torch.Tensor):
            divisor = int(divisor.max())  # to int
        return math.ceil(x / divisor) * divisor


    def enable_dropout(self):
        """Function to enable dropout layers during inference."""
        for m in self.model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.train()


    def save_model(self, path_to_dir, save_format="onnx"):

        if save_format in ['h5', 'tf']:
            # Saving model architecture to JSON file
            model_json = self.model.to_json()

            # Saving to local directory
            with open(path_to_dir + '.json','w') as json_file:
                json_file.write(model_json)
            # Saving weights of model
            if save_format in ['h5']:
                self.model.save_weights(path_to_dir + '.h5',save_format='h5') # h5 format
                print("Model saved in H5 format at:", path_to_dir + ".h5")
            if save_format in ['tf']:
                self.model.save_weights(path_to_dir + '.tf', save_format='tf') # tf format
                print("Model saved in TF format at:", path_to_dir + ".tf")

        if save_format in ['onnx']:
            # Convert to ONNX
            onnx_model, _ = tf2onnx.convert.from_keras(self.model)

            # Save to a file
            onnx.save_model(onnx_model, path_to_dir + ".onnx")
            print("Model saved in ONNX format at:", path_to_dir + ".onnx")


    # Overloaded yolov5/utils/general.py
    def non_max_suppression(self,
                               prediction, 
                               conf_thres=0.25, 
                               iou_thres=0.45, 
                               classes=None, 
                               agnostic=False, 
                               multi_label=False, 
                               labels=(), 
                               max_det=300, 
                               nm=0,  # number of masks
                               ):
        """
        Non-Maximum Suppression (NMS) on inference results to reject overlapping detections.

        Returns:
            # list of detections, on (n,6) tensor per image [xyxy, conf, cls]
            list of detections, one (n, 6 + num_classes) tensor per image 
            [xyxy, conf, cls, p(class1), p(class2), ...]
        """
        # Checks
        assert 0 <= conf_thres <= 1, f"Invalid Confidence threshold {conf_thres}, valid values are between 0.0 and 1.0"
        assert 0 <= iou_thres <= 1, f"Invalid IoU {iou_thres}, valid values are between 0.0 and 1.0"
        if isinstance(prediction, (list, tuple)):  # YOLOv5 model in validation model, output = (inference_out, loss_out)
            prediction = prediction[0]  # select only inference output

        device = prediction.device
        mps = "mps" in device.type  # Apple MPS
        if mps:  # MPS not fully supported yet, convert tensors to CPU before NMS
            prediction = prediction.cpu()
        bs = prediction.shape[0]  # batch size
        nc = prediction.shape[2] - nm - 5  # number of classes
        xc = prediction[..., 4] > conf_thres  # candidates

        # Settings
        # min_wh = 2  # (pixels) minimum box width and height
        max_wh = 7680  # (pixels) maximum box width and height
        max_nms = 30000  # maximum number of boxes into torchvision.ops.nms()
        # time_limit = 0.5 + 0.05 * bs  # seconds to quit after
        redundant = True  # require redundant detections
        multi_label &= nc > 1  # multiple labels per box (adds 0.5ms/img)
        merge = False  # use merge-NMS

        # t = time.time()
        mi = 5 + nc  # mask start index
        output = [torch.zeros((0, 6 + nm), device=prediction.device)] * bs
        for xi, x in enumerate(prediction):  # image index, image inference
            # Apply constraints
            # x[((x[..., 2:4] < min_wh) | (x[..., 2:4] > max_wh)).any(1), 4] = 0  # width-height
            x = x[xc[xi]]  # confidence

            # Cat apriori labels if autolabelling
            if labels and len(labels[xi]):
                lb = labels[xi]
                v = torch.zeros((len(lb), nc + nm + 5), device=x.device)
                v[:, :4] = lb[:, 1:5]  # box
                v[:, 4] = 1.0  # conf
                v[range(len(lb)), lb[:, 0].long() + 5] = 1.0  # cls
                x = torch.cat((x, v), 0)

            # If none remain process next image
            if not x.shape[0]:
                continue

            # me: added to keep the class probabilities
            raw_outputs = x[:, 5:mi]
            # class_probs = F.softmax(raw_outputs, dim=1)
            class_probs = raw_outputs * x[:, 4:5]  # obj_conf * cls_conf

            # Compute conf
            x[:, 5:] *= x[:, 4:5]  # conf = obj_conf * cls_conf

            # Box/Mask
            box = self.cxcywh2xyxy(x[:, :4])  # center_x, center_y, width, height) to (x1, y1, x2, y2)
            mask = x[:, mi:]  # zero columns if no masks

            # Detections matrix nx6 (xyxy, conf, cls)
            if multi_label:
                i, j = (x[:, 5:mi] > conf_thres).nonzero(as_tuple=False).T
                x = torch.cat((box[i], x[i, 5 + j, None], j[:, None].float(), mask[i]), 1)
            else:  # best class only
                conf, j = x[:, 5:mi].max(1, keepdim=True)
                # x = torch.cat((box, conf, j.float(), mask), 1)[conf.view(-1) > conf_thres] # me: commented out
                x = torch.cat((box, conf, j.float(), class_probs, mask), 1)[conf.view(-1) > conf_thres] # me: added this to keep the class probabilities in the output

            # Filter by class
            if classes is not None:
                x = x[(x[:, 5:6] == torch.tensor(classes, device=x.device)).any(1)]

            # Apply finite constraint
            # if not torch.isfinite(x).all():
            #     x = x[torch.isfinite(x).all(1)]

            # Check shape
            n = x.shape[0]  # number of boxes
            if not n:  # no boxes
                continue
            x = x[x[:, 4].argsort(descending=True)[:max_nms]]  # sort by confidence and remove excess boxes

            # Batched NMS
            c = x[:, 5:6] * (0 if agnostic else max_wh)  # classes
            boxes, scores = x[:, :4] + c, x[:, 4]  # boxes (offset by class), scores
            i = torchvision.ops.nms(boxes, scores, iou_thres)  # NMS
            i = i[:max_det]  # limit detections
            if merge and (1 < n < 3e3):  # Merge NMS (boxes merged using weighted mean)
                # update boxes as boxes(i,4) = weights(i,n) * boxes(n,4)
                iou = self.box_iou(boxes[i], boxes) > iou_thres  # iou matrix
                weights = iou * scores[None]  # box weights
                x[i, :4] = torch.mm(weights, x[:, :4]).float() / weights.sum(1, keepdim=True)  # merged boxes
                if redundant:
                    i = i[iou.sum(1) > 1]  # require redundancy

            output[xi] = x[i] # me: commented out
            # output[xi] = torch.cat((x[i], class_probs[i]), dim=1) # me: added this to keep the class probabilities in the output

            if mps:
                output[xi] = output[xi].to(device)
            # if (time.time() - t) > time_limit:
            #     LOGGER.warning(f"WARNING ⚠️ NMS time limit {time_limit:.3f}s exceeded")
            #     break  # time limit exceeded

        return output
    

    def postprocess_yolov5_nms(self, nms_results, normalization_gain=None):
        """
        Post-process YOLOv5 NMS results to convert to NumPy array format.

        Returns:
            list of NumPy arrays, one per image in the batch, each of shape
            (N, 6 + num_classes) in the format [cls, confidence, p0, p1, ..., pN, x, y, w, h]
        """
        normalization_gain = normalization_gain.to(nms_results[0].device)

        for det in nms_results:
            if len(det):
                # det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], im0.shape).round() # Rescale boxes from img_size to im0 size
                det[:, :4] = det[:, :4].round()
                det[:, 4] = det[:, 4].float() # confidence
                det[:, 5] = det[:, 5].int() # integer class
                det[:, 5:] = det[:, 5:].float()  # class probabilities

                # normalized cxcywh
                coords = self.xyxy2cxcywh(det[:, :4]) / normalization_gain  # shape: (num_detections, 4)

                # (4) Build reordered detections
                cls_col = det[:, 5].unsqueeze(1)       # (N, 1)
                conf_col = det[:, 4].unsqueeze(1)      # (N, 1)
                class_probs = det[:, 6:]               # (N, num_classes)
                # coords = det[:, :4]                        # (N, 4)

                # final shape: [cls, conf, class_probs..., coords]
                det_reordered = torch.cat([cls_col, conf_col, class_probs, coords], dim=1)

                # replace original det with reordered version
                det[:] = det_reordered

        # Convert each image's detections to NumPy, one array per image in the batch
        return [det.cpu().numpy() for det in nms_results]
    

    # Overloaded yolov5/utils/general.py
    def cxcywh2xyxy(self, x):
        """Convert nx4 boxes from [cx, cy, w, h] to [x1, y1, x2, y2] where xy1=top-left, xy2=bottom-right."""
        y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
        y[..., 0] = x[..., 0] - x[..., 2] / 2  # top left x
        y[..., 1] = x[..., 1] - x[..., 3] / 2  # top left y
        y[..., 2] = x[..., 0] + x[..., 2] / 2  # bottom right x
        y[..., 3] = x[..., 1] + x[..., 3] / 2  # bottom right y
        return y
    

    # Overloaded yolov5/utils/general.py
    def xyxy2cxcywh(self, x):
        """Convert nx4 boxes from [x1, y1, x2, y2] to [cx, cy, w, h] where xy1=top-left, xy2=bottom-right."""
        y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
        y[..., 0] = (x[..., 0] + x[..., 2]) / 2  # x center
        y[..., 1] = (x[..., 1] + x[..., 3]) / 2  # y center
        y[..., 2] = x[..., 2] - x[..., 0]  # width
        y[..., 3] = x[..., 3] - x[..., 1]  # height
        return y


    # Overloaded yolov5/utils/metrics.py
    def box_iou(self, box1, box2, eps=1e-7):
        # https://github.com/pytorch/vision/blob/master/torchvision/ops/boxes.py
        """
        Return intersection-over-union (Jaccard index) of boxes.

        Both sets of boxes are expected to be in (x1, y1, x2, y2) format.

        Arguments:
            box1 (Tensor[N, 4])
            box2 (Tensor[M, 4])

        Returns:
            iou (Tensor[N, M]): the NxM matrix containing the pairwise
                IoU values for every element in boxes1 and boxes2
        """
        # inter(N,M) = (rb(N,M,2) - lt(N,M,2)).clamp(0).prod(2)
        (a1, a2), (b1, b2) = box1.unsqueeze(1).chunk(2, 2), box2.unsqueeze(0).chunk(2, 2)
        inter = (torch.min(a2, b2) - torch.max(a1, b1)).clamp(0).prod(2)

        # IoU = inter / (area1 + area2 - inter)
        return inter / ((a2 - a1).prod(2) + (b2 - b1).prod(2) - inter + eps)
    