import mccp_lib.utils.proc_data as proc_data
import mccp_lib.inference.tta as tta

import numpy as np
import tqdm
from typing import Union, List, Tuple, Optional, Any, Dict


def _check_convergence(predictions: List[List[np.ndarray]], 
                      prev_variance: List[np.ndarray], 
                      min_delta: float, 
                      patience: int, 
                      current_patience_count: int, 
                      max_mc: int) -> Tuple[bool, int, List[np.ndarray]]:
    """Check if predictions have converged based on variance criteria.
    
    Args:
        predictions: Current predictions
        prev_variance: Previous variance values
        min_delta: Minimum variance change threshold
        patience: Number of iterations to wait for convergence
        current_patience_count: Current patience counter
        max_mc: Maximum Monte Carlo iterations
        
    Returns:
        Tuple of (should_break, new_patience_count, new_variance)
    """
    try:
        variance = [np.std(p, axis=0) for p in predictions]
        variance = np.asarray(variance)
        
        if len(predictions) != 1 and prev_variance != []:
            var_diff = [abs(np.subtract(prev_variance[i], variance[i])) 
                       for i in range(len(prev_variance))]
            
            if all([np.all(var_diff[i] <= min_delta) for i in range(len(var_diff))]):
                current_patience_count += 1
            else:
                current_patience_count = 0
                
        should_break = (current_patience_count >= patience or 
                       all([len(predictions[i]) >= max_mc for i in range(len(predictions))]))
        
        return should_break, current_patience_count, variance
        
    except Exception:
        return True, current_patience_count, prev_variance
    

def mode_label_selection(predictions: List[List[np.ndarray]]) -> np.ndarray:
    """Apply mode label selection strategy to predictions.
    
    Args:
        predictions: List of prediction arrays
        
    Returns:
        Processed predictions according to mode selection
    """
    labels = [p[:, 0] for p in predictions]
    other_features = [p[:, 1:] for p in predictions]
    unique_l = [np.unique(p, return_counts=True) for p in labels]
    max_unique = [u[0][u[1].argmax()] for u in unique_l]
    new_predictions = [
        np.concatenate([np.full((arr.shape[0],1), lab), arr], axis=1) 
        for arr, lab in zip(other_features, max_unique)
        ]
    return new_predictions


def softmax_label_selection(predictions: List[List[np.ndarray]]) -> np.ndarray:
    """Apply softmax label selection strategy to predictions.
    
    Args:
        predictions: List of prediction arrays
        
    Returns:
        Processed predictions according to softmax selection
    """
    other_features = [p[:, 1:] for p in predictions]
    # other_features_mean = [f.mean(axis=0) for f in other_features]
    labels = [np.argmax(f[1:-4]) for f in other_features]
    new_predictions = [
        np.concatenate([np.full((arr.shape[0],1), lab), arr], axis=1) 
        for arr, lab in zip(other_features, labels)
        ]
    return new_predictions


def mean_softmax_label_selection(predictions: List[List[np.ndarray]]) -> np.ndarray:
    """Apply mean softmax label selection strategy to predictions.
    
    Args:
        predictions: List of prediction arrays
        
    Returns:
        Processed predictions according to softmax selection
    """
    other_features = [p[:, 1:] for p in predictions]
    other_features_mean = [f.mean(axis=0) for f in other_features]
    labels = [np.argmax(f[1:-4]) for f in other_features_mean]
    new_predictions = [
        np.concatenate([np.full((arr.shape[0],1), lab), arr], axis=1) 
        for arr, lab in zip(other_features, labels)
        ]
    return new_predictions


def _label_selection(predictions: List[List[np.ndarray]], 
                    label_selection: str) -> np.ndarray:
    """Apply label selection strategy to predictions.
    
    Args:
        predictions: List of prediction arrays
        label_selection: Strategy ('mode', 'softmax', 'classgroups')
        
    Returns:
        Processed predictions according to selection strategy
    """
    predictions = [np.asarray(pa) for pa in predictions]
    
    if label_selection == "mode":
        # Label prediction by majority voting
        # new_predictions = mode_label_selection(predictions)
        # pred_mean = [arr.mean(axis=0) for arr in new_predictions]

        lab = [p[:, 0] for p in predictions]
        other_features = [p[:, 1:] for p in predictions]
        unique_l = [np.unique(p, return_counts=True) for p in lab]
        max_unique = [u[0][u[1].argmax()] for u in unique_l]
        other_features_mean = [f.mean(axis=0) for f in other_features]
        pred_mean = np.column_stack([max_unique, other_features_mean])
        
    elif label_selection == "softmax":
        # Labels assigned by averaging softmax probabilities
        # new_predictions = softmax_label_selection(predictions)
        # pred_mean = [arr.mean(axis=0) for arr in new_predictions]

        other_features = [p[:, 1:] for p in predictions]
        other_features_mean = [f.mean(axis=0) for f in other_features]
        lab = [np.argmax(f[1:-4]) for f in other_features_mean]
        pred_mean = np.column_stack([lab, other_features_mean])

    elif label_selection == "mean_softmax":
        # Labels assigned by averaging softmax probabilities
        new_predictions = softmax_label_selection(predictions)
        pred_mean = [arr.mean(axis=0) for arr in new_predictions]
        
    elif label_selection == "classgroups":
        # Labels assigned based on class groups
        lab = [p[:, 0] for p in predictions]
        other_features = [p[:, 1:] for p in predictions]
        unique_l = [np.unique(p, return_counts=False) for p in lab]
        pred_mean = []
        
        for o in range(len(predictions)):
            cg_confidence = []
            cg_predictions = []
            for cg in range(len(unique_l[o])):
                mask = np.where(unique_l[o][cg] == predictions[o][:, 0], 1, 0)
                pred_ = predictions[o][mask == 1][:, 1:]
                pred_cg = pred_.mean(axis=0)
                cg_confidence.append(pred_cg[0])
                cg_predictions.append(pred_cg)
                
            max_confidence_idx = np.argmax(cg_confidence)
            pred_mean_object = np.concatenate([
                [unique_l[o][max_confidence_idx]], 
                cg_predictions[max_confidence_idx]
            ])
            pred_mean.append(pred_mean_object)
            
        pred_mean = np.stack(pred_mean)
    
    return pred_mean


def _align_and_store_results(pred_mean: np.ndarray, 
                             predictions: List[List[np.ndarray]], 
                             y_test: Optional[List[np.ndarray]], 
                             yi: int, 
                             montecarlo_predictions: List[np.ndarray], 
                             montecarlo_labels: Optional[List[np.ndarray]], 
                             montecarlo_data: Optional[List[Dict[str, Any]]], 
                             montecarlo_img_path: Optional[List[str]],
                             datapath_x: Optional[List[str]], 
                             data_format: str, 
                             dataset_type: str,
                             get_data: bool) -> Tuple[List[np.ndarray], Optional[List[np.ndarray]], Optional[List[Dict[str, Any]]]]:
    """Align predictions with ground truth and store results.
    
    Args:
        pred_mean: Mean predictions
        predictions: All predictions
        y_test: Ground truth labels
        yi: Current index
        montecarlo_predictions: List to store predictions
        montecarlo_labels: List to store labels
        montecarlo_data: List to store detailed data
        montecarlo_img_path: List to store image paths
        datapath_x: Data paths
        data_format: Data format
        dataset_type: Dataset type
        
    Returns:
        Updated storage lists
    """
    if y_test is not None:
        pred_, lab_, ind_ = proc_data.align_x_y(
            pred_mean, y_test[yi], 
            data_format=data_format, 
            iou_threshold = 0.3,
            dataset_type=dataset_type
        )
        
        if (pred_.size > 0) and (lab_.size > 0):
            montecarlo_predictions.append(pred_)
            if montecarlo_labels is None:
                montecarlo_labels = []
            montecarlo_labels.append(lab_)
            if datapath_x is not None:
                for _ in range(pred_.shape[0]):
                    if montecarlo_img_path is None:
                        montecarlo_img_path = []
                    montecarlo_img_path.append(datapath_x[yi])
            
            for idx_ in range(len(pred_)):
                for single_pred in predictions[ind_[idx_]]:
                    if montecarlo_data is None:
                        montecarlo_data = []
                    if get_data:
                        montecarlo_data.append({
                            'prediction': single_pred,
                            'pred_mean': pred_[idx_],
                            'groundtruth': lab_[idx_],
                            'datapath': datapath_x[yi] if datapath_x is not None else None
                        })

    else:
        montecarlo_predictions.append(pred_mean)
        # Store predictions without ground truth
        for pred_idx in range(len(predictions)):
            for single_pred in predictions[pred_idx]:
                if montecarlo_data is None:
                    montecarlo_data = []
                if get_data:
                    montecarlo_data.append({
                        'prediction': single_pred,
                        'pred_mean': pred_mean[pred_idx] if pred_idx < len(pred_mean) else None,
                        'groundtruth': None,
                        'datapath': datapath_x[yi] if datapath_x is not None else None
                    })
                
    return montecarlo_predictions, montecarlo_labels, montecarlo_img_path, montecarlo_data


def _process_detection_inference(data: np.ndarray, 
                                yi: int, 
                                model: Any, 
                                inference_mode: str, 
                                tta_config: Optional[Dict[str, Any]], 
                                max_mc: int, 
                                patience: int, 
                                min_delta: float, 
                                data_format: str, 
                                label_selection: str,
                                y_test: Optional[List[np.ndarray]], 
                                montecarlo_predictions: List[np.ndarray], 
                                montecarlo_labels: Optional[List[np.ndarray]], 
                                montecarlo_data: Optional[List[Dict[str, Any]]], 
                                montecarlo_img_path: Optional[List[str]],
                                datapath_x: Optional[List[str]], 
                                dataset_type: str,
                                get_data: bool = False) -> Tuple[List[np.ndarray], Optional[List[np.ndarray]], Optional[List[Dict[str, Any]]]]:
    """Process a single data point for detection tasks.
    
    Args:
        data: Input data point
        yi: Current index
        model: Model for inference
        inference_mode: Type of inference
        tta_config: TTA configuration
        max_mc: Maximum Monte Carlo iterations
        patience: Convergence patience
        min_delta: Convergence threshold
        data_format: Data format
        label_selection: Label selection strategy
        y_test: Ground truth
        montecarlo_predictions: Prediction storage
        montecarlo_labels: Label storage
        montecarlo_data: Detailed data storage
        montecarlo_img_path: Image path storage
        datapath_x: Data paths
        dataset_type: Dataset type
        
    Returns:
        Updated storage lists
    """
    current_patience_count = 0
    prev_variance = []
    predictions = []
    
    if inference_mode in ["mcdropout", "tta"]:
        # Iterative inference with convergence checking
        for mc in range(max_mc):
            if inference_mode == "mcdropout":
                prediction = model.prediction(data)
            elif inference_mode == "tta":
                if mc == 0:
                    prediction = model.prediction(data)
                else:
                    tta_data = tta.augmentation(data, tta_config)
                    prediction = model.prediction(tta_data)

            predictions = proc_data.process_model_prediction(
                prediction, predictions, iou_threshold=0.7, data_format=data_format
            )
            
            # Check convergence after processing predictions
            should_break, current_patience_count, prev_variance = _check_convergence(
                predictions, prev_variance, min_delta, patience, current_patience_count, max_mc
            )
            
            if should_break:
                break
                
    elif inference_mode == "inference":
        # Single inference run
        prediction = model.prediction(data)
        predictions = proc_data.process_model_prediction(
            prediction, predictions, iou_threshold=0.8, data_format=data_format
        )
    else:
        raise ValueError("Invalid inference mode. Choose from 'mcdropout', 'tta', or 'inference'.")
    
    # Skip if no predictions
    if not predictions:
        return montecarlo_predictions, montecarlo_labels, montecarlo_img_path, montecarlo_data
    
    # Apply label selection strategy
    pred_mean = _label_selection(predictions, label_selection)
    
    # Align and store results
    return _align_and_store_results(
        pred_mean, predictions, y_test, yi, montecarlo_predictions,
        montecarlo_labels, montecarlo_data, montecarlo_img_path, datapath_x, data_format, dataset_type,
        get_data = get_data
    )


def _process_regression_classification_inference(data: np.ndarray, 
                                               model: Any, 
                                               patience: int, 
                                               min_delta: float, 
                                               max_mc: int) -> np.ndarray:
    """Process data for regression or classification tasks.
    
    Args:
        data: Input data
        model: Model for prediction
        patience: Convergence patience
        min_delta: Convergence threshold
        max_mc: Maximum iterations
        
    Returns:
        Mean prediction
    """
    current_patience_count = 0
    prev_variance = None
    predictions = []
    
    while True:
        prediction = model.prediction(data)
        predictions.append(prediction)
        
        variance = np.asarray(predictions).std(axis=0)
        if len(predictions) != 1:
            var_diff = abs(np.subtract(prev_variance, variance))
            if np.all(var_diff <= min_delta):
                current_patience_count += 1
            else:
                current_patience_count = 0
                
        if current_patience_count >= patience or len(predictions) == max_mc:
            break
            
        prev_variance = variance
    
    # Average only the draw axis; retain even a single row or output column.
    return np.asarray(predictions).mean(axis=0)


def dynamic_inference_sampling(x_test: Union[List[np.ndarray], np.ndarray], 
                               patience: int, 
                               min_delta: float, 
                               max_mc: int, 
                               model: Optional[Any] = None, 
                               y_test: Optional[List[np.ndarray]] = None, 
                               detection_task: bool = True, 
                               tta_config: Optional[Dict[str, Any]] = None,
                               datapath_x: Optional[List[str]] = None, 
                               inference_mode: str = "mcdropout",
                               dataset_type: str = 'coco', 
                               data_format: str = 'cxcywh',
                               label_selection: str = "mode",
                               det_batch_size: int = 1,
                               get_data: bool = False) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[List[Dict[str, Any]]]]:
    """Dynamic inference sampling with convergence criteria.
    
    Args:
        x_test: Test data
        patience: How many iterations to wait for convergence
        min_delta: Minimum variance change threshold
        max_mc: Maximum Monte Carlo iterations
        model: Model for prediction
        y_test: Ground truth labels
        detection_task: Whether this is a detection task
        tta_config: TTA configuration file
        datapath_x: Data file paths
        inference_mode: Type of inference ('mcdropout', 'tta', 'inference')
        dataset_type: Dataset format type
        data_format: Data format ('cxcywh', 'xywh' or 'xyxy')
        label_selection: Label selection strategy
        det_batch_size: Batch size for detection inference when using Faster R-CNN in
                "inference" mode (default: 1)
        
    Returns:
        Tuple of (predictions, labels, detailed_data)
    """
    montecarlo_predictions = []
    montecarlo_labels = None
    montecarlo_data = None
    montecarlo_img_path = None
    yi = -1
    
    if detection_task:
        use_batched_fasterrcnn = (
            inference_mode == "inference"
            and det_batch_size > 1
            and model is not None
            and getattr(model, "model_type", None) == "fasterrcnn"
        )

        if use_batched_fasterrcnn:
            total_samples = len(x_test)
            for batch_start in tqdm.tqdm(range(0, total_samples, det_batch_size)):
                batch_data = x_test[batch_start: batch_start + det_batch_size]
                batch_predictions = model.prediction(batch_data)
                if not isinstance(batch_predictions, list):
                    batch_predictions = [batch_predictions]

                for batch_offset, prediction in enumerate(batch_predictions):
                    yi = batch_start + batch_offset
                    predictions = proc_data.process_model_prediction(
                        prediction, [], iou_threshold=0.8, data_format=data_format
                    )

                    if not predictions:
                        continue

                    pred_mean = _label_selection(predictions, label_selection)
                    montecarlo_predictions, montecarlo_labels, montecarlo_img_path, montecarlo_data = \
                        _align_and_store_results(
                            pred_mean, predictions, y_test, yi, montecarlo_predictions,
                            montecarlo_labels, montecarlo_data, montecarlo_img_path,
                            datapath_x, data_format, dataset_type, get_data=get_data
                        )   
        else:
            for data in tqdm.tqdm(x_test):
                yi += 1
                montecarlo_predictions, montecarlo_labels, montecarlo_img_path, montecarlo_data = \
                    _process_detection_inference(
                        data, yi, model, inference_mode, tta_config, max_mc,
                        patience, min_delta, data_format, label_selection,
                        y_test, montecarlo_predictions, montecarlo_labels,
                        montecarlo_data, montecarlo_img_path, datapath_x,
                        dataset_type, get_data=get_data)
    else:
        # Regression/classification models predict the whole feature matrix.
        montecarlo_predictions = _process_regression_classification_inference(
            x_test, model, patience, min_delta, max_mc)
    
    # Finalize results
    if detection_task:
        if y_test is not None:           
            montecarlo_predictions = np.concatenate(montecarlo_predictions, axis=0)
            montecarlo_labels = np.concatenate(montecarlo_labels, axis=0)
        else:
            montecarlo_predictions = np.concatenate(montecarlo_predictions, axis=0)
    else:
        montecarlo_predictions = np.asarray(montecarlo_predictions)

    return montecarlo_predictions, montecarlo_labels, montecarlo_img_path, montecarlo_data


"""
Dynamic MC implementation without a model (for already predicted data).
"""
def sampling(x_test: Union[List[np.ndarray], np.ndarray], 
            patience: int, 
            min_delta: float, 
            max_mc: int) -> np.ndarray:
    montecarlo_predictions = []
    var_diffs = []
    current_patience_count = 0
    prev_variance = []
    predictions = []
    for data in x_test:
        prediction = data
      
        predictions.append(prediction)
        variance = np.asarray(predictions).std(axis=0)
        if len(predictions) != 1:
            var_diff = abs(np.subtract(prev_variance, variance))
            var_diffs.append(var_diff)
            if np.all(var_diff <= min_delta) == True:
                current_patience_count +=1
            else:
                current_patience_count = 0
        if current_patience_count >= patience or len(predictions) > max_mc: ##
            break
        prev_variance = variance

    predictions = np.squeeze(predictions)
    if predictions.ndim != 1:
        montecarlo_predictions.append(np.asarray(predictions).mean(axis=0))
    else: # there is only one prediction
        montecarlo_predictions.append(np.asarray(predictions))

    montecarlo_predictions = np.asarray(montecarlo_predictions) ##
    return montecarlo_predictions
