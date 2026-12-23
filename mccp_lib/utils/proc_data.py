import numpy as np
import torch
import re
import pandas as pd
from scipy.optimize import linear_sum_assignment
from typing import Union, List, Tuple, Optional, Any, Dict


def split_test_set(x_test: Union[np.ndarray, List[Any]], 
                   y_test: Union[np.ndarray, List[Any]], 
                   n: int = 2500, 
                   datapath_x: Optional[List[str]] = None, 
                   datapath_y: Optional[List[str]] = None,
                   widths: Optional[List[int]] = None,
                   heights: Optional[List[int]] = None) -> Tuple[Union[np.ndarray, List[Any]], Union[np.ndarray, List[Any]], Union[np.ndarray, List[Any]], Union[np.ndarray, List[Any]], Optional[List[str]], Optional[List[str]], Optional[List[str]], Optional[List[str]]]:
    datapath_x_cal, datapath_y_cal, datapath_x_val, datapath_y_val = None, None, None, None
    widths_cal, heights_cal, widths_val, heights_val = None, None, None, None

    # labels = np.array([np.argmax(y, axis=None, out=None) for y in y_test])
    total_samples = x_test.shape[0] if isinstance(x_test, np.ndarray) else len(x_test)
    idx = np.array([1] * n + [0] * (total_samples - n)) > 0
    np.random.shuffle(idx)

    if isinstance(x_test, np.ndarray):       
        x_cal, x_val = x_test[idx, :], x_test[~idx, :]
    else: # list format
        x_cal = [d for d, i in zip(x_test, idx) if i]
        x_val = [d for d, i in zip(x_test, idx) if not i]

    if isinstance(y_test, np.ndarray):
        y_cal, y_val = y_test[idx], y_test[~idx]
    else: # list format
        y_cal = [d for d, i in zip(y_test, idx) if i]
        y_val = [d for d, i in zip(y_test, idx) if not i]

    if datapath_x is not None and datapath_y is not None:
        datapath_x_cal = [d for d, i in zip(datapath_x, idx) if i]
        datapath_x_val = [d for d, i in zip(datapath_x, idx) if not i]
        datapath_y_cal = [d for d, i in zip(datapath_y, idx) if i]
        datapath_y_val = [d for d, i in zip(datapath_y, idx) if not i]
    if widths is not None and heights is not None:
        widths_cal = [d for d, i in zip(widths, idx) if i]
        widths_val = [d for d, i in zip(widths, idx) if not i]
        heights_cal = [d for d, i in zip(heights, idx) if i]
        heights_val = [d for d, i in zip(heights, idx) if not i]
    return x_cal, y_cal, x_val, y_val, \
        datapath_x_cal, datapath_y_cal, datapath_x_val, datapath_y_val, \
            widths_cal, heights_cal, widths_val, heights_val



def split_test_set_with_batching(x_test: List[Any], y_test: List[Any], 
                                 n: int = 100, widths: List[int] = None, 
                                 heights: List[int] = None) -> \
                                    Tuple[List[Any], List[Any], List[Any], List[Any]]:
    widths_cal, heights_cal, widths_val, heights_val = None, None, None, None
    # frames = np.unique(x_test[:, 0])
    # idx = np.array([1] * n + [0] * (len(frames) - n)) > 0
    idx = np.array([1] * n + [0] * (len(x_test) - n)) > 0
    np.random.shuffle(idx)

    x_cal = [d for d, i in zip(x_test, idx) if i]
    y_cal = [d for d, i in zip(y_test, idx) if i]
    x_val = [d for d, i in zip(x_test, idx) if not i]
    y_val = [d for d, i in zip(y_test, idx) if not i]
    if widths is not None and heights is not None:
        widths_cal = [d for d, i in zip(widths, idx) if i]
        widths_val = [d for d, i in zip(widths, idx) if not i]
        heights_cal = [d for d, i in zip(heights, idx) if i]
        heights_val = [d for d, i in zip(heights, idx) if not i]
    return x_cal, y_cal, x_val, y_val, \
        widths_cal, heights_cal, widths_val, heights_val


def train_test_split(data: np.ndarray, labels: np.ndarray, test_size: float = 0.2) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = int(data.shape[0] * test_size)
    idx = np.array([1] * n + [0] * (data.shape[0] - n)) > 0
    np.random.shuffle(idx)
    x_test, x_train = data[idx, :], data[~idx, :]
    y_test, y_train = labels[idx], labels[~idx]
    return x_train, x_test, y_train, y_test


def onehot2label(y_data: np.ndarray) -> np.ndarray:
    # check if y_data is one-hot encoded
    is_one_hot = np.all((y_data == 0) | (y_data == 1)) and (len(y_data.shape)> 1 and np.all(y_data.sum(axis=1) == 1))
    if is_one_hot:
        y_data_ = np.array([np.argmax(y, axis=None, out=None) for y in y_data])
    else:
        y_data_ = y_data
    return y_data_


def split_folds_loicv(x_data: np.ndarray, y_data: np.ndarray, n_folds: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """
    Split the data into n_folds for leave-one-in cross-validation.
    """
    n_samples = x_data.shape[0]
    fold_size = n_samples // n_folds
    
    idx = np.array([1] * fold_size + [0] * (x_data.shape[0] - fold_size)) > 0
    np.random.shuffle(idx)

    x_val = x_data[idx, :]
    y_val = y_data[idx]

    print(f"Split into {n_folds} folds for LOOCV. Validation set size: {x_val.shape}")
    print(f"Validation set labels: {y_val.shape}")

    return x_val, y_val


"""
Select the groundtruth label for a batch of data points.
"""
def groundtruth_selection(batch: Union[np.ndarray, List[Any]], selection_method: str = 'mean') -> Union[np.ndarray, Any]:
    if selection_method == 'mean':
        return np.asarray(batch).mean(axis=0)
    elif selection_method == 'spatial_median':
        return np.median(batch, axis=0)
    elif selection_method == 'temporal_median':
        tm_ = int(batch.shape[0] / 2)
        return batch[tm_]
    elif selection_method == 'last':
        return batch[-1]
    elif selection_method == 'first':
        return batch[0]
    

def _convert_tensor_to_numpy(data):
    """Convert torch tensor to numpy array safely."""
    if isinstance(data, torch.Tensor):
        return data.detach().cpu().numpy()
    return np.array(data)


def _process_dict_predictions(prediction_dict):
    """Process dictionary format predictions (boxes, labels, scores).
    
    Args:
        prediction_dict: Dict with keys 'boxes', 'labels', 'scores'
        
    Returns:
        np.ndarray: Formatted predictions [labels, scores, boxes]
    """
    required_keys = {'boxes', 'labels', 'scores'}
    if not required_keys.issubset(prediction_dict.keys()):
        missing_keys = required_keys - set(prediction_dict.keys())
        raise ValueError(f"Missing required keys: {missing_keys}")
    
    # Convert and reshape components
    boxes = _convert_tensor_to_numpy(prediction_dict['boxes'])
    labels = _convert_tensor_to_numpy(prediction_dict['labels']).reshape(-1, 1)
    scores = _convert_tensor_to_numpy(prediction_dict['scores']).reshape(-1, 1)
    
    # Validate shapes
    n_detections = len(boxes)
    if len(labels) != n_detections or len(scores) != n_detections:
        raise ValueError(f"Shape mismatch: boxes={len(boxes)}, labels={len(labels)}, scores={len(scores)}")
    
    return np.hstack((labels, scores, boxes))


def _extract_bbox_coordinates(predictions, bbox_slice=slice(2, 6)):
    """Extract bounding box coordinates from predictions.
    
    Args:
        predictions: List of prediction sequences or numpy array
        bbox_slice: Slice object for extracting bbox coordinates
        
    Returns:
        List or numpy array of bbox coordinates
    """
    if isinstance(predictions, list):
        if len(predictions) == 0:
            return []
        # Get the latest prediction for each track
        return [track[-1][bbox_slice] for track in predictions]
    else:
        return predictions[:, bbox_slice]


def process_model_prediction(new_data, prev_predictions, iou_threshold=0.3, data_format='cxcywh'):
    """
    Process and track model predictions across frames using IoU-based matching.
    
    Args:
        new_data: New predictions (torch.Tensor, np.ndarray, or dict)
        prev_predictions: List of previous prediction tracks
        iou_threshold: Minimum IoU for matching detections (default: 0.3)
        data_format: Bounding box format ('cxcywh', 'xywh', or 'xyxy')
        
    Returns:
        List: Updated prediction tracks
        
    Raises:
        ValueError: For invalid input formats or mismatched dimensions
        TypeError: For unsupported data types
    """
    # Input validation
    if iou_threshold < 0 or iou_threshold > 1:
        raise ValueError(f"IoU threshold must be between 0 and 1, got {iou_threshold}")
    
    if data_format not in ['cxcywh', 'xywh', 'xyxy']:
        raise ValueError(f"data_format must be 'cxcywh', 'xywh', or 'xyxy', got {data_format}")
    
    # Handle different input formats
    if isinstance(new_data, dict):
        new_data = _process_dict_predictions(new_data)
    elif isinstance(new_data, (torch.Tensor, list)):
        new_data = _convert_tensor_to_numpy(new_data)
    elif not isinstance(new_data, np.ndarray):
        raise TypeError(f"Unsupported data type: {type(new_data)}")
    
    # Ensure new_data is 2D
    if new_data.ndim == 1:
        new_data = new_data.reshape(1, -1)
    
    # Handle empty previous predictions
    if len(prev_predictions) == 0:
        return [[detection] for detection in new_data]
    
    # Extract bounding box coordinates for matching
    # bbox_slice = slice(2, 6)  # Standard bbox coordinates position
    bbox_slice = slice(82, 86)
    new_bbox = new_data[:, bbox_slice]
    stored_bbox = _extract_bbox_coordinates(prev_predictions, bbox_slice)
    
    # Match detections and update tracks
    updated_predictions = match_detections(
        new_data=new_data,
        stored_predictions=prev_predictions,
        new_bbox=new_bbox,
        stored_bbox=stored_bbox,
        iou_threshold=iou_threshold,
        data_format=data_format
    )
    
    return updated_predictions


def compute_iou(boxA: Union[List[float], Tuple[float, ...], np.ndarray], 
                boxB: Union[List[float], Tuple[float, ...], np.ndarray], 
                data_format: str = 'xyxy') -> float:
    """Compute IoU between two bounding boxes.
    
    Args:
        boxA: First bounding box coordinates
        boxB: Second bounding box coordinates  
        data_format: Format of bounding boxes ('cxcywh', 'xywh', or 'xyxy')
                    - 'cxcywh': (center_x, center_y, width, height)
                    - 'xywh': (x1, y1, width, height)
                    - 'xyxy': (x1, y1, x2, y2)
                    
    Returns:
        float: IoU score between 0 and 1
        
    Raises:
        ValueError: If data_format is not 'cxcywh', 'xywh', or 'xyxy'
    """
    if data_format not in ['cxcywh', 'xywh', 'xyxy']:
        raise ValueError(f"data_format must be 'cxcywh', 'xywh', or 'xyxy', got {data_format}")
    
    # Convert to xyxy format if needed
    if data_format == 'cxcywh':
        # Convert from (cx, cy, w, h) to (x1, y1, x2, y2)
        x1A, y1A = boxA[0] - boxA[2]/2, boxA[1] - boxA[3]/2
        x2A, y2A = boxA[0] + boxA[2]/2, boxA[1] + boxA[3]/2
        x1B, y1B = boxB[0] - boxB[2]/2, boxB[1] - boxB[3]/2
        x2B, y2B = boxB[0] + boxB[2]/2, boxB[1] + boxB[3]/2
    elif data_format == 'xywh':
        # Convert from (x1, y1, w, h) to (x1, y1, x2, y2)
        x1A, y1A = boxA[0], boxA[1]
        x2A, y2A = boxA[0] + boxA[2], boxA[1] + boxA[3]
        x1B, y1B = boxB[0], boxB[1]
        x2B, y2B = boxB[0] + boxB[2], boxB[1] + boxB[3]
    elif data_format == 'xyxy':
        # Already in xyxy format
        x1A, y1A, x2A, y2A = boxA
        x1B, y1B, x2B, y2B = boxB
    else:
        raise ValueError(f"Unsupported data_format: {data_format}")

    # Compute intersection
    inter_x1, inter_y1 = max(x1A, x1B), max(y1A, y1B)
    inter_x2, inter_y2 = min(x2A, x2B), min(y2A, y2B)

    inter_w, inter_h = max(0, inter_x2 - inter_x1), max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    
    # Compute union
    area_A = (x2A - x1A) * (y2A - y1A)
    area_B = (x2B - x1B) * (y2B - y1B)
    union = area_A + area_B - inter_area

    return inter_area / union if union > 0 else 0.0


# Backwards compatibility functions - deprecated
# def compute_iou_cxcywh(boxA: Union[List[float], Tuple[float, ...], np.ndarray], 
#                      boxB: Union[List[float], Tuple[float, ...], np.ndarray]) -> float:
#     """Deprecated: Use compute_iou(boxA, boxB, data_format='cxcywh') instead."""
#     return compute_iou(boxA, boxB, data_format='cxcywh')


# def compute_iou_xyxy(boxA: Union[List[float], Tuple[float, ...], np.ndarray], 
#                      boxB: Union[List[float], Tuple[float, ...], np.ndarray]) -> float:
#     """Deprecated: Use compute_iou(boxA, boxB, data_format='xyxy') instead."""
#     return compute_iou(boxA, boxB, data_format='xyxy')


def _compute_iou_matrix(bbox1_list: Union[List[Union[List[float], np.ndarray]], np.ndarray], 
                       bbox2_list: Union[List[Union[List[float], np.ndarray]], np.ndarray],
                       iou_function: Any) -> np.ndarray:
    """Compute IoU matrix between two lists of bounding boxes.
    
    Args:
        bbox1_list: List/array of bounding boxes (format 1)
        bbox2_list: List/array of bounding boxes (format 2) 
        iou_function: Function to compute IoU between two boxes
        
    Returns:
        np.ndarray: IoU matrix of shape (len(bbox1_list), len(bbox2_list))
    """
    if len(bbox1_list) == 0 or len(bbox2_list) == 0:
        return np.zeros((len(bbox1_list), len(bbox2_list)))
    
    iou_matrix = np.zeros((len(bbox1_list), len(bbox2_list)))
    for i, bbox1 in enumerate(bbox1_list):
        for j, bbox2 in enumerate(bbox2_list):
            try:
                iou_matrix[i, j] = iou_function(bbox1, bbox2)
            except (ValueError, IndexError) as e:
                # Handle malformed bounding boxes gracefully
                print(f"Warning: Failed to compute IoU for boxes {i},{j}: {e}")
                iou_matrix[i, j] = 0.0
    
    return iou_matrix


def match_detections(new_data: Union[List[Any], np.ndarray], 
                    stored_predictions: List[List[Any]], 
                    new_bbox: Union[List[Any], np.ndarray], 
                    stored_bbox: Union[List[Any], np.ndarray], 
                    iou_threshold: float = 0.3, 
                    data_format: str = 'cxcywh') -> List[List[Any]]:
    """
    Match new detections to existing prediction tracks using Hungarian algorithm.
    
    Args:
        new_data: New detection data (N x features)
        stored_predictions: List of existing prediction tracks
        new_bbox: Bounding boxes for new detections (N x 4)
        stored_bbox: Bounding boxes for stored predictions (M x 4)
        iou_threshold: Minimum IoU for successful matching
        data_format: Format of bounding boxes ('cxcywh', 'xywh', or 'xyxy')
        
    Returns:
        List: Updated prediction tracks with matched detections
        
    Raises:
        ValueError: For invalid parameters or data format issues
    """
    # Input validation
    if len(new_data) != len(new_bbox):
        raise ValueError(f"Mismatch between new_data ({len(new_data)}) and new_bbox ({len(new_bbox)})")
    
    if len(stored_predictions) != len(stored_bbox):
        raise ValueError(f"Mismatch between stored_predictions ({len(stored_predictions)}) and stored_bbox ({len(stored_bbox)})")
    
    # Handle empty cases
    if len(new_data) == 0:
        return stored_predictions
    
    if len(stored_predictions) == 0:
        return [[detection] for detection in new_data]
    
    # Select IoU function based on data format
    iou_function = lambda bbox1, bbox2: compute_iou(bbox1, bbox2, data_format)
    
    try:
        # Compute IoU matrix
        iou_matrix = _compute_iou_matrix(new_bbox, stored_bbox, iou_function)
        
        # Use Hungarian algorithm for optimal assignment
        cost_matrix = 1 - iou_matrix
        row_indices, col_indices = linear_sum_assignment(cost_matrix)
        
        # Track which detections and predictions were matched
        matched_detections = set()
        matched_predictions = set()
        
        # Process matches above threshold
        for det_idx, pred_idx in zip(row_indices, col_indices):
            iou_score = iou_matrix[det_idx, pred_idx]
            if iou_score >= iou_threshold:
                stored_predictions[pred_idx].append(new_data[det_idx])
                matched_detections.add(det_idx)
                matched_predictions.add(pred_idx)
        
        # Add unmatched new detections as new tracks
        unmatched_detections = set(range(len(new_data))) - matched_detections
        for det_idx in unmatched_detections:
            stored_predictions.append([new_data[det_idx]])
            
    except Exception as e:
        print(f"Error in detection matching: {e}")
        # Fallback: add all new detections as new tracks
        for detection in new_data:
            stored_predictions.append([detection])
    
    return stored_predictions


def _extract_bbox_from_data(data: Union[List[Any], np.ndarray], 
                           dataset_type: str = 'coco80') -> Union[np.ndarray, List[np.ndarray]]:
    """Extract bounding box coordinates based on dataset type.
    
    Args:
        data: Input data (numpy array or list)
        dataset_type: Type of dataset ('coco80', 'coco90', 'obp', 'eterry', 'cityscapes', 'bdd100k', 'qdc', 'qdc_drone', or 'custom')
        
    Returns:
        numpy array: Extracted bounding box coordinates
    """
    bbox_slice_map = {
        'coco80': slice(1, 5),  # COCO80 format: [cls, x, y, w, h]
        'coco90': slice(1, 5),  # COCO90 format: [cls, x, y, w, h]
        'obp': slice(2, 6),     # OBP format: [cls, conf, x, y, w, h]
        'bdd100k': slice(1, 5), # BDD100K format: [cls, conf, x, y, w, h]
        'cityscapes': slice(1, 5), # Cityscapes format: [cls, conf, x, y, w, h]
        'eterry': slice(2,6),   # Eterry format: [cls, conf, x, y, w, h]
        'qdc': slice(1, 5),      # QDC format: [cls, x, y, w, h]
        'qdc_drone': slice(1, 5),  # QDC drone format: [cls, x, y, w, h]
        # Add slice of data for any custom dataset format if needed
    }
    
    if dataset_type not in bbox_slice_map:
        raise ValueError(f"Unsupported dataset_type: {dataset_type}. Must be one of {list(bbox_slice_map.keys())} \n Please define the slice for your custom dataset format in mccp_lib/utils/proc_data.py/_extract_bbox_from_data().")
    
    bbox_slice = bbox_slice_map[dataset_type]
    
    if isinstance(data, list):
        return np.array([item[:, bbox_slice] for item in data])
    else:
        return data[:, bbox_slice]


def _prepare_bbox_coordinates(x: np.ndarray, 
                             y: Union[np.ndarray, List[Any]], 
                             dataset_type: str = 'coco80') -> Tuple[np.ndarray, Union[np.ndarray, List[np.ndarray]]]:
    """Prepare bounding box coordinates from input data.
    
    Args:
        x: Prediction data
        y: Ground truth data  
        dataset_type: Dataset format type
        
    Returns:
        tuple: (x_bbox, y_bbox) extracted coordinates
    """
    # Handle x (predictions) - use last 4 columns as bbox
    if x.ndim > 1:
        x_bbox = x[:, -4:]  # Take last 4 columns as bbox coordinates
    else:
        print('in here: TBChecked')
        # Single prediction case - extract bbox portion
        bbox_start = 2 if len(x) > 6 else 0
        x_bbox = np.expand_dims(x[bbox_start:bbox_start+4], axis=0)
    
    # Handle y (ground truth) based on dataset type
    try:
        y_bbox = _extract_bbox_from_data(y, dataset_type)
    except (IndexError, ValueError) as e:
        raise ValueError(f"Error extracting bounding boxes from ground truth data: {e}")
    
    return x_bbox, y_bbox


def align_x_y(x: np.ndarray, 
              y: Union[np.ndarray, List[Any]], 
              iou_threshold: float = 0.3, 
              data_format: str = 'cxcywh', 
              dataset_type: str = 'coco80') -> Tuple[np.ndarray, np.ndarray]:
    """
    Align predictions with ground truth using IoU-based matching.
    
    Args:
        x: Prediction data (numpy array)
        y: Ground truth data (numpy array or list)
        iou_threshold: Minimum IoU for successful alignment (default: 0.3)
        data_format: Bounding box format ('cxcywh', 'xywh', or 'xyxy')
        dataset_type: Dataset format ('coco80', 'coco90', 'obp', 'eterry', 'cityscapes', 'bdd100k', 'qdc', 'qdc_drone', or 'custom')
        
    Returns:
        tuple: (aligned_x, aligned_y, aligned_indices) - matched predictions, ground truth, and their indices
        
    Raises:
        ValueError: For invalid parameters, data format, or extraction errors
        TypeError: For unsupported data types
    """
    # Input validation
    if not isinstance(x, np.ndarray):
        raise TypeError(f"x must be a numpy array, got {type(x)}")
    
    if iou_threshold < 0 or iou_threshold > 1:
        raise ValueError(f"IoU threshold must be between 0 and 1, got {iou_threshold}")
    
    if data_format not in ['cxcywh', 'xywh', 'xyxy']:
        raise ValueError(f"data_format must be 'cxcywh', 'xywh', or 'xyxy', got {data_format}")
    
    if dataset_type not in ['coco80', 'coco90', 'obp', 'eterry', 'cityscapes', 'bdd100k', 'qdc', 'qdc_drone', 'custom']:
        raise ValueError(f"dataset_type must be 'coco80', 'coco90', 'obp', 'eterry', 'cityscapes', 'bdd100k', 'qdc', 'qdc_drone', or 'custom', got {dataset_type}")

    # If 'cityscapes' or 'bdd100k', ensure that x contains only the appropriate classes.
    if dataset_type in ['cityscapes', 'bdd100k']:
        # Keep only detections matching the classes shared between the two label sets
        valid_labels = [0, 1, 2, 3, 5, 6, 7, 9]
        x = x[np.isin(x[:, 0], valid_labels)]

    # Prepare bounding box coordinates
    try:
        x_bbox, y_bbox = _prepare_bbox_coordinates(x, y, dataset_type)
    except Exception as e:
        raise ValueError(f"Failed to prepare bounding box coordinates: {e}")
    
    # Select IoU computation function
    iou_function = lambda bbox1, bbox2: compute_iou(bbox1, bbox2, data_format)
    
    # Compute IoU matrix and find optimal alignment
    try:
        iou_matrix = _compute_iou_matrix(x_bbox, y_bbox, iou_function)
        
        if iou_matrix.size == 0:
            return np.array([]), np.array([]), np.array([])
        
        cost_matrix = 1 - iou_matrix
        row_indices, col_indices = linear_sum_assignment(cost_matrix)
        
        # Collect matches above threshold
        aligned_x, aligned_y = [], []
        aligned_indices = []
        for row_idx, col_idx in zip(row_indices, col_indices):
            if iou_matrix[row_idx, col_idx] >= iou_threshold:
                aligned_x.append(x[row_idx])
                aligned_y.append(y[col_idx])
                aligned_indices.append(row_idx)
        
        return np.array(aligned_x), np.array(aligned_y), np.array(aligned_indices)
        
    except Exception as e:
        raise ValueError(f"Error during alignment process: {e}")


def cxcywh_to_xyxy(data: np.ndarray) -> np.ndarray:
    """
    Convert YOLO format (cx, cy, w, h) to (x1, y1, x2, y2).
    """
    cx = data[:,0]
    cy = data[:,1]
    w = data[:,2]
    h = data[:,3]
    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2
    return np.column_stack((x1, y1, x2, y2))


def ncxcywh_to_axyxy(box: Union[List[float], Tuple[float, ...], np.ndarray], 
                     img_w: int, 
                     img_h: int, 
                     clip: bool = True) -> Tuple[int, int, int, int]:
    """
    box: [cx, cy, w, h] normalized
    returns: (x1, y1, x2, y2) in pixels
    """
    cx, cy, w, h = box

    x1 = (cx - w / 2) * img_w
    y1 = (cy - h / 2) * img_h
    x2 = (cx + w / 2) * img_w
    y2 = (cy + h / 2) * img_h

    if clip:
        x1 = np.clip(x1, 0, img_w - 1)
        y1 = np.clip(y1, 0, img_h - 1)
        x2 = np.clip(x2, 0, img_w - 1)
        y2 = np.clip(y2, 0, img_h - 1)

    return int(x1), int(y1), int(x2), int(y2)


def nxyxy_to_axyxy(box: Union[List[float], Tuple[float, ...], np.ndarray], 
                   img_w: int, 
                   img_h: int, 
                   clip: bool = True) -> Tuple[int, int, int, int]:
    """
    box: [x1, y1, x2, y2] normalized
    returns: (x1, y1, x2, y2) in pixels
    """
    x1, y1, x2, y2 = box

    x1 = x1 * img_w
    y1 = y1 * img_h
    x2 = x2 * img_w
    y2 = y2 * img_h

    if clip:
        x1 = np.clip(x1, 0, img_w - 1)
        y1 = np.clip(y1, 0, img_h - 1)
        x2 = np.clip(x2, 0, img_w - 1)
        y2 = np.clip(y2, 0, img_h - 1)

    return int(x1), int(y1), int(x2), int(y2)


def xywh_to_xyxy(data: np.ndarray) -> np.ndarray:
    """
    Convert format (x, y, w, h) to (x1, y1, x2, y2).
    """
    x = data[:,0]
    y = data[:,1]
    w = data[:,2]
    h = data[:,3]
    x1 = x
    y1 = y
    x2 = x + w
    y2 = y + h
    return np.column_stack((x1, y1, x2, y2))


def xywh_to_cxcywh(data: np.ndarray) -> np.ndarray:
    """
    Convert boxes from (x, y, w, h) with top-left origin to (cx, cy, w, h).
    """
    if data.size == 0:
        return np.empty((0, 4), dtype=float)

    x = data[:, 0]
    y = data[:, 1]
    w = data[:, 2]
    h = data[:, 3]
    cx = x + w / 2
    cy = y + h / 2
    return np.column_stack((cx, cy, w, h))


def axywh_to_ncxcywh(data: np.ndarray, img_width: int, img_height: int) -> np.ndarray:
    """
    Convert boxes from (x, y, w, h) in pixels to normalized (cx, cy, w, h).
    """
    if data.size == 0:
        return np.empty((0, 4), dtype=float)

    cxcywh = xywh_to_cxcywh(data)
    cxcywh[:, 0] /= img_width
    cxcywh[:, 1] /= img_height
    cxcywh[:, 2] /= img_width
    cxcywh[:, 3] /= img_height
    return cxcywh


def get_unique_frame_id(frame_name: str) -> int:
    """
    Extract a unique frame ID from the frame name string.
    """
    numbers_in_name = re.findall(r'\d+', frame_name)
    if len(numbers_in_name) < 2:
        return int(numbers_in_name[0]) # Fallback if not enough numbers
    else: # Concatenate first and the last numbers for unique ID
        return int(numbers_in_name[0] + numbers_in_name[-1])


def create_frame_id_to_name_mapping(image_names: List[str]) -> Dict[int, str]:
    """
    Create a mapping between unique frame IDs and their corresponding image names.
    
    Args:
        image_names: List of image filenames
        
    Returns:
        Dictionary mapping frame_id (int) -> image_name (str)
    """
    frame_mapping = {}
    for image_name in image_names:
        frame_id = get_unique_frame_id(image_name)
        if frame_id not in frame_mapping:
            frame_mapping[frame_id] = image_name
        # If frame_id already exists, keep the first occurrence
    return frame_mapping


def load_csv_with_frame_mapping(filename: str, image_column: str = "Image Name") -> Tuple[pd.DataFrame, List[str], Dict[int, str]]:
    """
    Load CSV file and create frame ID to name mapping.
    
    Args:
        filename: Path to the CSV file
        image_column: Name of the column containing image names
        
    Returns:
        tuple: (dataframe, list of filenames, frame_id mapping) where:
               - dataframe is the loaded pandas DataFrame
               - list contains all the image filenames
               - dict maps unique frame_id -> corresponding image_name
    """
    # Load CSV
    df = pd.read_csv(filename)
    
    # Preserve the original filenames before processing
    filenames = df[image_column].tolist()
    
    # Create frame ID to name mapping
    frame_mapping = create_frame_id_to_name_mapping(filenames)
    
    return filenames, frame_mapping


def align_obp_predicted_and_groundtruth_data(predictions: np.ndarray, 
                                             groundtruth: np.ndarray, 
                                             iou_threshold: float = 0.3) -> Tuple[np.ndarray, np.ndarray]:
    """
    Align prediction and groundtruth arrays per frame using Hungarian algorithm based on IoU.
    Returns:
      aligned_gt: np.ndarray of matched ground-truth boxes
      aligned_pred: np.ndarray of corresponding predicted boxes
    """

    aligned_gt = []
    aligned_pred = []

    all_frames = np.union1d(predictions[:, 0], groundtruth[:, 0])

    for frame_id in all_frames:
        preds = predictions[predictions[:, 0] == frame_id]
        gts = groundtruth[groundtruth[:, 0] == frame_id]

        if len(gts) == 0 and len(preds) == 0:
            continue

        # Compute IoU matrix
        iou_matrix = np.zeros((len(gts), len(preds)))
        for i, gt in enumerate(gts):
            for j, pred in enumerate(preds):
                iou_matrix[i, j] = compute_iou(gt[-4:], pred[-4:], data_format='xyxy')

        cost_matrix = 1 - iou_matrix
        gt_idx, pred_idx = linear_sum_assignment(cost_matrix)

        # Keep only matches above threshold
        for g, p in zip(gt_idx, pred_idx):
            if iou_matrix[g, p] >= iou_threshold:
                aligned_gt.append(gts[g])
                aligned_pred.append(preds[p])

    aligned_gt = np.array(aligned_gt)
    aligned_pred = np.array(aligned_pred)

    return aligned_pred, aligned_gt


def obp_yolo_file_predictions_to_numpy(filename: str) -> np.ndarray:
    """
    Convert YOLO CSV predictions to a NumPy array suitable for MCCP.
    
    Returns:
        tuple: (numpy array, list of filenames, frame_id mapping) where:
               - array contains the processed predictions
               - list contains all the image filenames
               - dict maps unique frame_id -> corresponding image_name
    """

    # Load CSV
    df = pd.read_csv(filename)

    # Extract frame number from Image Name and make it an integer column
    # df["Frame"] = df["Image Name"].str.extract(r'(\d{6})\.jpg').astype(int)
    df["Frame"] = df["Image Name"].apply(get_unique_frame_id)

    # Map Prediction text labels to numeric codes
    label_map = {"person": 0, "box": 1}
    df["Prediction"] = df["Prediction"].map(label_map)

    # Reorder columns: Frame, Prediction, Confidence, Class probabilities, Center X, Center Y, Width, Height
    # column_order = [
    #     "Frame", "Prediction", "Confidence", "Class 0 Probability", "Class 1 Probability",
    #     "Center X", "Center Y", "Width", "Height",
    # ]
    # Reorder columns: Frame, Prediction, Confidence, Class probabilities, X1, Y1, X2, Y2
    column_order = [
            "Frame", "Prediction", "Confidence", "Class 0 Probability", "Class 1 Probability",
            "X1", "Y1", "X2", "Y2",
        ]
    df = df[column_order]

    # Convert to NumPy array
    arr = df.to_numpy()

    # # convert bounding box coordinates from YOLO format to (x1, y1, x2, y2)
    # arr[:,-4:] = cxcywh_to_xyxy(arr[:,-4:])

    # convert coordinates from float to int
    arr[:,-4:] = arr[:,-4:].astype(int)

    return arr


def obp_yolo_file_labels_to_numpy(filename: str) -> np.ndarray:
    """
    Convert YOLO CSV labels to a NumPy array suitable for MCCP.
    """
    # Load CSV
    df = pd.read_csv(filename)
    # Convert to NumPy array
    arr = df.to_numpy()
    # convert bounding box coordinates from YOLO format to (x1, y1, x2, y2)
    # arr[:,-4:] = cxcywh_to_xyxy(arr[:,-4:])
    # convert coordinates from float to int
    arr[:,-4:] = arr[:,-4:].astype(int)
    return arr


def batch_obp_yolo_data(data_x: np.ndarray, 
                       data_y: Optional[np.ndarray], 
                       batch_size: int = 1) -> Tuple[List[np.ndarray], Optional[List[np.ndarray]]]:
    if data_y is None:
        combined_data = [np.tile(prediction, (batch_size, 1)) for prediction in data_x]
        return combined_data, None

    frames = np.unique(data_x[:,0])
    per_x = data_x[data_y[:,1]==0]
    per_y = data_y[data_y[:,1]==0]
    box_x = data_x[data_y[:,1]==1]
    box_y = data_y[data_y[:,1]==1]

    persons_data = {}
    persons_gt = {}
    boxes_data = {}
    boxes_gt = {}

    # object-focused alignment
    for fr in frames:
        if persons_data:
            new_data = per_x[per_x[:,0]==fr]
            last_data = np.asarray([persons_data[i][-1] for i in range(len(persons_data))])
            new_gt = per_y[per_y[:,0]==fr]
            # last_gt = np.asarray([persons_gt[i][-1] for i in range(len(persons_gt))])
            persons_data, persons_gt = match_detections_from_yolo_file(new_data, last_data, new_gt, persons_data, persons_gt)
        else:
            persons_data = [[d] for d in per_x[per_x[:,0]==fr] ]
            persons_gt = [[d] for d in per_y[per_y[:,0]==fr]]
        if boxes_data:
            new_data = box_x[box_x[:,0]==fr]
            last_data = np.asarray([boxes_data[i][-1] for i in range(len(boxes_data))])
            new_gt = box_y[box_y[:,0]==fr]
            # last_gt = np.asarray([boxes_gt[i][-1] for i in range(len(boxes_gt))])
            boxes_data, boxes_gt = match_detections_from_yolo_file(new_data, last_data, new_gt, boxes_data, boxes_gt)
        else:
            boxes_data = [[d] for d in box_x[box_x[:,0]==fr]]
            boxes_gt = [[d] for d in box_y[box_y[:,0]==fr]]


    # batching the data using batch_size
    per_data_batches, per_gt_batches = batching(persons_data, persons_gt, batch_size)
    box_data_batches, box_gt_batches = batching(boxes_data, boxes_gt, batch_size)

    # concatenate the data
    combined_data = per_data_batches + box_data_batches
    combined_gt = per_gt_batches + box_gt_batches

    return combined_data, combined_gt


def match_detections_from_yolo_file(predicted_data: np.ndarray, 
                                   stored_data: np.ndarray, 
                                   gt_data: np.ndarray, 
                                   data: List[List[Any]], 
                                   gt: List[List[Any]], 
                                   iou_threshold: float = 0.3,
                                   bbox_slice: slice = slice(2, 6)) -> Tuple[List[List[Any]], List[List[Any]]]:
    if len(predicted_data) == 0:
        return data, gt

    # Remove confidence score and keep only bounding box coordinates
    predicted_data_bbox = predicted_data[:, bbox_slice]
    stored_data_bbox = stored_data[:, bbox_slice]
    
    # Compute IoU matrix
    iou_matrix = np.zeros((len(predicted_data_bbox), len(stored_data_bbox)))
    for i, predicted_ in enumerate(predicted_data_bbox):
        for j, stored_ in enumerate(stored_data_bbox):
            iou_matrix[i, j] = compute_iou(predicted_, stored_, data_format='xyxy')

    cost_matrix = 1 - iou_matrix
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    for r, c in zip(row_ind, col_ind):
        iou = 1-cost_matrix[r, c]
        if iou > iou_threshold: # matched
            data[c].append(predicted_data[r])
            gt[c].append(gt_data[r])
        else: # not matched, new entry
            data.append([predicted_data[r]])
            gt.append([gt_data[r]])

    # if predictions are more than the stored data, add new entries
    if len(predicted_data) > len(stored_data):
        print("Adding new entries for unmatched predictions.")
        for r in list(set(range(len(predicted_data)))-set(row_ind)):
            data.append([predicted_data[r]])
            gt.append([gt_data[r]])
    return data, gt


def batching(data: List[List[Any]], 
             gt: List[List[Any]], 
             batch_size: int) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    data_batched, gt_batched = [], []

    for object, gt_object in zip(data,gt):
        for i in range(0, len(object), batch_size):
            batch = np.tile(object[i], (batch_size, 1))
            data_batched.append(batch)
            batch = np.tile(gt_object[i], (batch_size, 1))
            gt_batched.append(batch)
    return data_batched, gt_batched


def correct_small_large_boxes(s_box: Union[List[float], Tuple[float, ...]], 
                             l_box: Union[List[float], Tuple[float, ...]]) -> Tuple[List[float], List[float]]:
    sx1, sy1, sx2, sy2 = s_box
    lx1, ly1, lx2, ly2 = l_box
    order_x = sorted([sx1, lx1, sx2, lx2])
    order_y = sorted([sy1, ly1, sy2, ly2])
    new_s_box = [order_x[1], order_y[1], order_x[2], order_y[2]]
    new_l_box = [order_x[0], order_y[0], order_x[3], order_y[3]]
    return new_s_box, new_l_box
