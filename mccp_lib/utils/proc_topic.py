# Processing of Kafka topic messages for HMO/OBP

# from mccp_lib.utils.proc_data import save_data
import json
import numpy as np
from scipy.optimize import linear_sum_assignment
from typing import Union, List, Tuple, Optional, Any, Dict


def compute_iou(box1: List[float], box2: List[float]) -> float:
    """Compute IoU of two bounding boxes [x1, y1, x2, y2]."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter_area = inter_w * inter_h
    
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = area1 + area2 - inter_area
    
    return inter_area / union_area if union_area > 0 else 0


def create_cost_matrix(predicted_data: List[List[float]], stored_data: List[List[float]]) -> np.ndarray:
    cost_matrix = np.zeros((len(predicted_data), len(stored_data)))

    for i, predicted_ in enumerate(predicted_data):
        for j, stored_ in enumerate(stored_data):
            iou = compute_iou(predicted_, stored_)
            cost_matrix[i, j] = 1 - iou # convert IoU to cost

    return cost_matrix


def match_detections(predicted_data: List[List[float]], 
                    stored_data: List[List[float]], 
                    data: Dict[int, List[List[float]]], 
                    iou_threshold: float = 0.3) -> Dict[int, List[List[float]]]:
    # Remove confidence score and keep only bounding box coordinates
    pred_arr = np.array(predicted_data)
    stor_arr = np.array(stored_data)
    predicted_data_bbox = pred_arr[:,1:]
    stored_data_bbox = stor_arr[:,1:]
    # predicted_data_bbox = [bbox for _, bbox in predicted_data]
    # stored_data_bbox = [bbox for _, bbox in stored_data]

    cost_matrix = create_cost_matrix(predicted_data_bbox, stored_data_bbox)
    # print("Cost matrix:")
    # print(cost_matrix)
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    # print("Row indices:", row_ind)
    # print("Column indices:", col_ind)

    for r, c in zip(row_ind, col_ind):
        iou = 1-cost_matrix[r, c]
        if iou > iou_threshold: # matched
            data[c].append(predicted_data[r])
        else: # not matched, new entry
            new_id = len(data) + 1
            data[new_id] = [predicted_data[r]]

    # if predictions are more than the stored data, add new entries
    if len(predicted_data) > len(stored_data):
        print("Adding new entries for unmatched predictions.")
        for r in list(set(range(len(predicted_data)))-set(row_ind)):
            new_id = len(data) + 1
            data[new_id] = [predicted_data[r]]
    return data


def data_reset() -> Tuple[int, Dict[Any, Any], Dict[Any, Any]]:
    temp_nf = 0 # number of frames for each temporal segment
    persons_data = {}
    boxes_data = {}
    return temp_nf, persons_data, boxes_data


def process_msg(input_msg: Dict[str, Any], 
               iou_threshold: float = 0.3, 
               temp_nf: int = 0, 
               persons_data: Dict[int, List[List[float]]] = {}, 
               boxes_data: Dict[int, List[List[float]]] = {}) -> Tuple[int, Dict[int, List[List[float]]], Dict[int, List[List[float]]]]:
    # detections of persons and boxes
    num_persons = len(input_msg['persons'])
    # print(f"Number of persons detected: {num_persons}")
    num_boxes = len(input_msg['boxes'])
    # print(f"Number of boxes detected: {num_boxes}")

    if num_persons > 0:
        if persons_data:
            predicted_data = [[input_msg['persons'][i]['confidence']] + input_msg['persons'][i]['bbox'] for i in range(num_persons)]
            stored_data = [persons_data[i][-1] for i in range(len(persons_data))]
            persons_data = match_detections(predicted_data, stored_data, persons_data, iou_threshold)
        else: # no previous data, initialize
            for i in range(num_persons):
                persons_data[i] = [[input_msg['persons'][i]['confidence']] + input_msg['persons'][i]['bbox']]
    if num_boxes > 0:
        if boxes_data:
            predicted_data = [[input_msg['boxes'][i]['confidence']] + input_msg['boxes'][i]['bbox'] for i in range(num_boxes)]
            stored_data = [boxes_data[i][-1] for i in range(len(boxes_data))]
            boxes_data = match_detections(predicted_data, stored_data, boxes_data, iou_threshold)
        else: # no previous data, initialize
            for i in range(num_boxes):
                boxes_data[i] = [[input_msg['boxes'][i]['confidence']] + input_msg['boxes'][i]['bbox']]
    temp_nf += 1

    return temp_nf, persons_data, boxes_data


def concatenate_data(persons_data: Dict[int, List[List[float]]], 
                    boxes_data: Dict[int, List[List[float]]]) -> np.ndarray:
    for p in range(len(persons_data)):
        pd_array = np.array(persons_data[p])
        # save_data(pd_array, "array"+str(p)+".npy")

    for b in range(len(boxes_data)):
        bd_array = np.array(boxes_data[b])
        # save_data(bd_array, "array_box"+str(b)+".npy")

    try:
        # create a column of the label
        pd_label = np.full((pd_array.shape[0], 1), 0) # assuming class 0 for persons
        pd_ = np.hstack((pd_label, pd_array))
    except:
        print("No persons detected in this segment.")

    try:
        # create a column of the label
        bd_label = np.full((bd_array.shape[0], 1), 1) # assuming class 1 for boxes
        bd_ = np.hstack((bd_label, bd_array))
    except:
        print("No boxes detected in this segment.")

    try:
        # concatenate the data of persons and boxes
        pd_bd_array = np.vstack((pd_, bd_))
    except:
        try:
            pd_bd_array = pd_
        except:
            pd_bd_array = bd_
            
    return pd_bd_array


if __name__ == "__main__":

    fps = 30  # frames per second hyperparameter
    iou_threshold = 0.3 # IoU threshold for matching

    temp_nf, persons_data, boxes_data = data_reset()
    
    # Read kafka topic and accumulate 30 frames (30 FPS):
    with open('test.json', 'r') as file:
        data = json.load(file)

    for frame in data:
        # For each temporal segment we match the detections to detections from
        # previous frames, using the hungarian algorithm
        if temp_nf < fps:
            temp_nf, persons_data, boxes_data = process_msg(frame,
                                                            iou_threshold=iou_threshold,
                                                            temp_nf=temp_nf,
                                                            persons_data=persons_data,
                                                            boxes_data=boxes_data)
        else:
            print("End of temporal segment.")
            # Separate the detected objects and create numpy arrays of the data to 
            # be sent to MCCP.

            for p in range(len(persons_data)):
                pd_array = np.array(persons_data[p])
                # save_data(pd_array, "array"+str(p)+".npy")

            for b in range(len(boxes_data)):
                bd_array = np.array(boxes_data[b])
                # save_data(bd_array, "array_box"+str(b)+".npy")

            # Send the data to MCCP here
            # ...

            # Reset for next temporal segment
            temp_nf, persons_data, boxes_data = data_reset()
