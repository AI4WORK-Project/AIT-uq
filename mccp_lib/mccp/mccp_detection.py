# from sympy import intervals
from mccp_lib.conformal_prediction.classthr import classthr_calibration, classthr_cp
from mccp_lib.conformal_prediction.sc import sc_calibration_additive, sc_calibration_multiplicative, sc_cp
from mccp_lib.utils.proc_data import compute_iou, cxcywh_to_xyxy, xywh_to_xyxy
from mccp_lib.utils.output_data import draw_all_boxes, plot_save_confusion_matrix

import os
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error as mae
from typing import Union, List, Tuple, Optional, Any, Dict


class MCCPDetection():

    def __init__(self, mccp_instance: Any, 
                 inference_mode: str = "mcdropout", 
                 tta_config: Optional[Dict[str, Any]] = None,
                 conformal_prediction_cls: str = "classthr", 
                 conformal_prediction_bbox: str = "std",
                 conformal_prediction_condition: str = "class", 
                 label_selection: str = "mode") -> None:
        
        self.mccp = mccp_instance
        self.inference_mode = inference_mode
        self.tta_config = tta_config
        self.lambda_ = tta_config.get("lambda", 0.001) if tta_config is not None else 0.0
        self.dataset_type = self.mccp.data_loader.dataset_type
        self.pred_cls_idx = self.mccp.data_loader.pred_cls_idx
        self.pred_probs_start_idx = self.mccp.data_loader.pred_probs_start_idx
        self.gt_cls_idx = self.mccp.data_loader.gt_cls_idx
        self.conformal_prediction_cls = conformal_prediction_cls
        self.conformal_prediction_bbox = conformal_prediction_bbox
        self.conditioned_on = conformal_prediction_condition # None, "class", "boxsize", "boxbin"
        self.label_selection = label_selection # "mode" or "classgroups" or "softmax"
        # self.condition_thresholds = [0.01, 0.09] if self.conditioned_on == "boxsize" else [10]
        self.condition_thresholds = [1024, 9216] if self.conditioned_on == "boxsize" else [10]

        self.data_format = self.mccp.data_loader.data_format
        
        self.num_classes = self.mccp.data_loader.num_classes
        self.class_labels = list(range(self.num_classes))
        self.num_classes = len(self.class_labels)
        self.alpha_labels = [self.mccp.alpha[0] for i in range(self.num_classes)]
        self.alpha_coords = self.mccp.alpha[-1]
        self.alpha_coords = self.correction(self.alpha_coords, correction_method="bonferroni", m=4)
        return
    

    '''
    MCCP Calibration for detection.
    '''
    def calibration(self) -> None:
        inference_mode_cal = self.inference_mode
        if self.inference_mode == "inference_withnoise":
            inference_mode_cal = "inference"
        elif self.inference_mode == "tta_realtime":
            inference_mode_cal = "tta"

        montecarlo_predictions_cal, self.mccp.y_cal, _, montecarlo_data_cal = self.mccp.get_dynamic_predictions(
            x_data=self.mccp.x_cal, y_data=self.mccp.y_cal, 
            inference_mode=inference_mode_cal, tta_config=self.tta_config, 
            datapath_x=self.mccp.datapath_x_cal, label_selection=self.label_selection,
            widths=self.mccp.img_widths_cal, heights=self.mccp.img_heights_cal,
            get_data = True)
        
        # montecarlo_data_cal is a list of dictionaries containing the keys:
        # 'prediction': the predictions from the predictive model
        # 'pred_mean': processed mean of predictions
        # 'groundtruth': labels
        # 'datapath': path to the image file
        # There is one dictionary for each sample in the calibration set, and 
        # the list is of length equal to the number of samples in the calibration 
        # set.

        # montecarlo_predictions_cal_grouped = None
        # montecarlo_labels_cal_grouped = None
        # montecarlo_group_batch_idx = None
        if montecarlo_data_cal and self.conformal_prediction_cls in ["classthr_Entropy", "classthr_KLD", "classthr_newEntropy", "classthr_newKLD"]:
            # Group all Monte Carlo predictions by each unique pred_mean.
            pred_means = np.stack([sample['pred_mean'] for sample in montecarlo_data_cal])
            unique_pred_mean, first_idx, inverse_idx = np.unique(pred_means, axis=0, return_index=True, return_inverse=True)
            # unique_pred_mean[inverse_idx] = pred_means
            # pred_means[first_idx] = unique_pred_mean
            grouped_predictions_rows = []
            grouped_labels_rows = []
            grouped_batch_idx = []
            unique_groundtruth = []
            for group_idx in range(len(unique_pred_mean)):
                group_predictions = [
                    sample['prediction']
                    for sample, idx in zip(montecarlo_data_cal, inverse_idx)
                    if idx == group_idx
                ]
                group_labels = [
                    sample['groundtruth']
                    for sample, idx in zip(montecarlo_data_cal, inverse_idx)
                    if idx == group_idx
                ]
                if group_predictions:
                    grouped_predictions = np.stack(group_predictions, axis=0)
                    grouped_labels = np.stack(group_labels, axis=0)
                    grouped_predictions_rows.append(grouped_predictions)
                    grouped_labels_rows.append(grouped_labels)
                    grouped_batch_idx.append(np.full(grouped_predictions.shape[0], group_idx, dtype=int))
                    unique_groundtruth.append(group_labels[0])

            # These are the important variables:
            # montecarlo_predictions_cal_grouped:   stacked predictions; instead of montecarlo_predictions_cal
            # montecarlo_labels_cal_grouped:        stacked labels; instead of self.mccp.y_cal
            # montecarlo_group_batch_idx:           shows how to group the predictions and labels by the unique pred_mean; 
            #                                       each unique pred_mean has a unique index in this array.
            #                                       This is useful for mcdropout and tta.
            # first_idx:                            shows the first index of each unique pred_mean in the original 
            #                                       montecarlo_predictions_cal array; montecarlo_predictions_cal[first_idx]['pred_mean'] = unique_pred_mean
            #                                       This is useful for backtracking the data and for visualizations.
            if grouped_predictions_rows:
                montecarlo_predictions_cal_grouped = np.vstack(grouped_predictions_rows)
                montecarlo_labels_cal_grouped = np.vstack(grouped_labels_rows)
                montecarlo_group_batch_idx = np.concatenate(grouped_batch_idx)
                # montecarlo_grouped_pred_mean = unique_pred_mean[montecarlo_group_batch_idx]

                # Keep per-object means and aligned labels for calibration.
                montecarlo_predictions_cal = unique_pred_mean
                self.mccp.y_cal = np.stack(unique_groundtruth, axis=0)
                montecarlo_all_predictions_cal = montecarlo_predictions_cal_grouped
                montecarlo_all_labels_cal = montecarlo_labels_cal_grouped
                # mapping from each grouped Monte Carlo row to its unique pred_mean index.
                # montecarlo_grouped_pred_mean keeps the expanded pred_mean values aligned
                # with montecarlo_predictions_cal_grouped for debugging or export.
        
        if self.data_format == "cxcywh":
            # convert cxcywh to xyxy for the predictions and labels
            montecarlo_predictions_cal[:,-4:] = cxcywh_to_xyxy(montecarlo_predictions_cal[:,-4:])
            self.mccp.y_cal[:,-4:] = cxcywh_to_xyxy(self.mccp.y_cal[:,-4:])
            try:
                montecarlo_all_predictions_cal[:,-4:] = cxcywh_to_xyxy(montecarlo_all_predictions_cal[:,-4:])
                montecarlo_all_labels_cal[:,-4:] = cxcywh_to_xyxy(montecarlo_all_labels_cal[:,-4:])
            except NameError:
                pass
        elif self.data_format == "xywh":
            # convert xywh to xyxy for the predictions and labels
            montecarlo_predictions_cal[:,-4:] = xywh_to_xyxy(montecarlo_predictions_cal[:,-4:])
            self.mccp.y_cal[:,-4:] = xywh_to_xyxy(self.mccp.y_cal[:,-4:])
            try:
                montecarlo_all_predictions_cal[:,-4:] = xywh_to_xyxy(montecarlo_all_predictions_cal[:,-4:])
                montecarlo_all_labels_cal[:,-4:] = xywh_to_xyxy(montecarlo_all_labels_cal[:,-4:])
            except NameError:
                pass
        elif self.data_format == "xyxy":
            # Already converted cxcywh to xyxy from the data loading step
           pass

        x_cal_probs = montecarlo_predictions_cal[:,self.pred_probs_start_idx:-4]
        y_cal_labels = self.mccp.y_cal[:,self.gt_cls_idx]
        try:
            x_cal_probs_all = montecarlo_all_predictions_cal[:,self.pred_probs_start_idx:-4]
            y_cal_labels_all = montecarlo_all_labels_cal[:,self.gt_cls_idx]
        except NameError:
            pass
        

        # Run ClassThr and CQR calibration
        q_hat = []
        # label calibration
        if self.conformal_prediction_cls == "classthr":
            q_hat_labels = classthr_calibration(x_cal_probs, y_cal_labels, 
                                                alpha=self.alpha_labels, 
                                                class_labels=self.class_labels,
                                                score_fn="probability",
                                                )
        elif self.conformal_prediction_cls == "classthr_Entropy":
            q_hat_labels = classthr_calibration(x_cal_probs, y_cal_labels, 
                                                alpha=self.alpha_labels, 
                                                class_labels=self.class_labels,
                                                score_fn="entropy",
                                                montecarlo_grouped_batch_data = x_cal_probs_all,
                                                mapping_multiple_predictions_array=montecarlo_group_batch_idx,
                                                lambda_ = self.lambda_)
        elif self.conformal_prediction_cls == "classthr_KLD":
            q_hat_labels = classthr_calibration(x_cal_probs, y_cal_labels, 
                                                alpha=self.alpha_labels, 
                                                class_labels=self.class_labels,
                                                score_fn="kld",
                                                montecarlo_grouped_batch_data = x_cal_probs_all,
                                                mapping_multiple_predictions_array=montecarlo_group_batch_idx,
                                                lambda_ = self.lambda_)
        elif self.conformal_prediction_cls == "classthr_newEntropy":
            q_hat_labels = classthr_calibration(x_cal_probs, y_cal_labels, 
                                                alpha=self.alpha_labels, 
                                                class_labels=self.class_labels,
                                                score_fn="newentropy",
                                                montecarlo_grouped_batch_data = x_cal_probs_all,
                                                mapping_multiple_predictions_array=montecarlo_group_batch_idx,
                                                lambda_ = self.lambda_)
        elif self.conformal_prediction_cls == "classthr_newKLD":
            q_hat_labels = classthr_calibration(x_cal_probs, y_cal_labels, 
                                                alpha=self.alpha_labels, 
                                                class_labels=self.class_labels,
                                                score_fn="newkld",
                                                montecarlo_grouped_batch_data = x_cal_probs_all,
                                                mapping_multiple_predictions_array=montecarlo_group_batch_idx,
                                                lambda_ = self.lambda_)
        # elif self.conformal_prediction_cls == "raps":
        #     self.mccp.reg_vec = np.array(self.mccp.k_reg * [0,] + \
        #                                  (x_cal_probs.shape[1] - self.mccp.k_reg) * \
        #                                     [self.mccp.lam_reg,])[None,:]
        #     q_hat_labels = raps_calibration_classwise(x_cal_probs, y_cal_labels, 
        #                                               self.mccp.reg_vec, 
        #                                               alpha=self.alpha_labels)
        q_hat.append(q_hat_labels)

        # coordinates calibration
        q_hat_coords = {}
        if self.conditioned_on == "class":

            x_coords = []
            y_coords = []
            cls_coords = []
            for i in self.class_labels:
                x_ = montecarlo_predictions_cal[:,-4:][y_cal_labels==i]
                y_ = self.mccp.y_cal[:,-4:][y_cal_labels==i]
                if (x_.size>0) and (y_.size>0):
                    x_coords.append(x_)
                    y_coords.append(y_)
                    cls_coords.append(i)

            for i in range(len(x_coords)):
                q_hat_coord = sc_calibration_additive(x_coords[i], y_coords[i], 
                                                      n=len(x_coords[i]), 
                                                      alpha=self.alpha_coords
                                                      )
                q_hat_coords[cls_coords[i]] = q_hat_coord

        elif self.conditioned_on == "boxsize":
            # combined_x_coords = np.concatenate(x_coords, axis=0)
            # combined_y_coords = np.concatenate(y_coords, axis=0)
            x_coords = montecarlo_predictions_cal[:,-4:]
            y_coords = self.mccp.y_cal[:,-4:]
            # box_areas = np.prod(x_coords[:,2:4], axis=1) # box size as width*height
            # box_areas = np.prod(x_coords[:, 2:4] - x_coords[:, 0:2], axis=1) # box size as (x2-x1)*(y2-y1)
            prediction_widths = pred_means = np.stack([sample['widths'] for sample in montecarlo_data_cal])
            prediction_heights = pred_means = np.stack([sample['heights'] for sample in montecarlo_data_cal])
            box_areas = self.compute_boundingbox_areas(coordinates = x_coords, 
                                                       widths = prediction_widths, 
                                                       heights = prediction_heights)
            # Define thresholds (COCO-style, scaled for normalized coordinates)
            # Here assuming 1x1 image, so thresholds are:
            # small < 0.01, medium 0.01-0.09, large >= 0.09
            small_thr = self.condition_thresholds[0]
            medium_thr = self.condition_thresholds[1]
            small_mask = box_areas < small_thr
            medium_mask = (box_areas >= small_thr) & (box_areas < medium_thr)
            large_mask = box_areas >= medium_thr
            # Small boxes
            x_small = x_coords[small_mask]
            y_small = y_coords[small_mask]
            if x_small.size > 0 and y_small.size > 0:
                print(f"Calibrating small boxes: {x_small.shape[0]} samples")
                q_hat_small = sc_calibration_additive(x_small, y_small, n=len(x_small), 
                                                      alpha=self.alpha_coords)
                q_hat_coords['small'] = q_hat_small
            # Medium boxes
            x_medium = x_coords[medium_mask]
            y_medium = y_coords[medium_mask]
            if x_medium.size > 0 and y_medium.size > 0:
                print(f"Calibrating medium boxes: {x_medium.shape[0]} samples")
                q_hat_medium = sc_calibration_additive(x_medium, y_medium, 
                                                       n=len(x_medium), 
                                                       alpha=self.alpha_coords)
                q_hat_coords['medium'] = q_hat_medium
            # Large boxes
            x_large = x_coords[large_mask]
            y_large = y_coords[large_mask]
            if x_large.size > 0 and y_large.size > 0:
                print(f"Calibrating large boxes: {x_large.shape[0]} samples")
                q_hat_large = sc_calibration_additive(x_large, y_large, 
                                                      n=len(x_large), 
                                                      alpha=self.alpha_coords)
                q_hat_coords['large'] = q_hat_large

        elif self.conditioned_on == "boxbin":
            # combined_x_coords = np.concatenate(x_coords, axis=0)
            # combined_y_coords = np.concatenate(y_coords, axis=0)
            x_coords = montecarlo_predictions_cal[:,-4:]
            y_coords = self.mccp.y_cal[:,-4:]
            # box_area = np.prod(x_coords[:,2:4], axis=1) # box size as width*height
            box_areas = np.prod(x_coords[:, 2:4] - x_coords[:, 0:2], axis=1) # box size as (x2-x1)*(y2-y1)
            # gt_box_area = np.prod(y_coords[:,2:4], axis=1) # box size as width*height
            gt_box_areas = np.prod(y_coords[:,2:4] - y_coords[:,0:2], axis=1) # ground truth box size as (x2-x1)*(y2-y1)
            n_bin = self.condition_thresholds[0]
            n_samples_per_bin = len(x_coords) // n_bin
            sorted_box_areas = np.argsort(box_areas)
            for i in range(n_bin):
                bin_indices = sorted_box_areas[i*n_samples_per_bin:(i+1)*n_samples_per_bin]
                x_bin = x_coords[bin_indices]
                y_bin = y_coords[bin_indices]
                selected_areas = gt_box_areas[bin_indices]
                # selected_areas = box_areas[bin_indices]
                if x_bin.size > 0 and y_bin.size > 0:
                    print(f"Calibrating box bin {i+1}/{n_bin}: {x_bin.shape[0]} samples")
                    q_hat_bin = sc_calibration_additive(x_bin, y_bin, n=len(x_bin), 
                                                        alpha=self.alpha_coords)
                    min_box_area = float(np.min(selected_areas))
                    max_box_area = float(np.max(selected_areas))
                    # q_hat_coords[f'bin_{i}'] = q_hat_bin
                    q_hat_coords[(min_box_area, max_box_area)] = q_hat_bin

        elif self.conditioned_on == "multiclass":
            x_coords = []
            y_coords = []
            cls_coords = []
            for i in self.class_labels:
                x_ = montecarlo_predictions_cal[:,-4:][y_cal_labels==i]
                y_ = self.mccp.y_cal[:,-4:][y_cal_labels==i]
                if (x_.size>0) and (y_.size>0):
                    x_coords.append(x_)
                    y_coords.append(y_)
                    cls_coords.append(i)

            for i in range(len(x_coords)):
                q_hat_coord = sc_calibration_multiplicative(x_coords[i], y_coords[i], 
                                                      n=len(x_coords[i]), 
                                                      alpha=self.alpha_coords
                                                      )
            q_hat_coords[cls_coords[i]] = q_hat_coord

        elif self.conditioned_on is None:
            # combined_x_coords = np.concatenate(x_coords, axis=0)
            # combined_y_coords = np.concatenate(y_coords, axis=0)
            x_coords = montecarlo_predictions_cal[:,-4:]
            y_coords = self.mccp.y_cal[:,-4:]
            q_hat_coord = sc_calibration_additive(x_coords, y_coords, 
                                                  n=len(x_coords), 
                                                  alpha=self.alpha_coords)
            q_hat_coords['coords'] = q_hat_coord

        q_hat.append(q_hat_coords)

        print("Calibration done. Q_hat for labels and coordinates computed.")
        print("Q_hat labels:", q_hat_labels)
        print("Q_hat coordinates:", q_hat_coords)

        self.mccp.q_hat = q_hat
        return

    '''
    MCCP Prediction for detection.
    '''
    def prediction(self, save_images: bool = False, path_to_images: str = '/visualizations') -> Dict[str, Any]:
        inference_mode_val = self.inference_mode
        if self.inference_mode == "inference_withnoise":
            inference_mode_val = "tta"
        elif self.inference_mode == "tta_realtime":
            inference_mode_val = "inference"

        x_cls_all = None
        montecarlo_predictions, self.mccp.y_val, montecarlo_img_path, montecarlo_data = \
            self.mccp.get_dynamic_predictions(
                x_data=self.mccp.x_val, y_data=self.mccp.y_val, 
                inference_mode=inference_mode_val, tta_config=self.tta_config, 
                datapath_x=self.mccp.datapath_x_val, label_selection=self.label_selection,
                widths=self.mccp.img_widths_val, heights=self.mccp.img_heights_val,
                get_data = True)

        if montecarlo_data and self.conformal_prediction_cls in ["classthr_Entropy", "classthr_KLD", "classthr_newEntropy", "classthr_newKLD"]:
            pred_means = np.stack([sample['pred_mean'] for sample in montecarlo_data])
            unique_pred_mean, first_idx, inverse_idx = np.unique(pred_means, axis=0, return_index=True, return_inverse=True)
            # unique_pred_mean[inverse_idx] = pred_means
            # pred_means[first_idx] = unique_pred_mean

            grouped_predictions_rows = []
            grouped_batch_idx = []
            unique_groundtruth = []
            unique_img_paths = []
            for group_idx in range(len(unique_pred_mean)):
                group_predictions = [
                    sample['prediction']
                    for sample, idx in zip(montecarlo_data, inverse_idx)
                    if idx == group_idx
                ]
                # group_datapath = [
                #     sample['datapath']
                #     for sample, idx in (montecarlo_data, inverse_idx)
                #     if idx == group_idx
                # ]
                if group_predictions:
                    grouped_predictions = np.stack(group_predictions, axis=0)
                    grouped_predictions_rows.append(grouped_predictions)
                    grouped_batch_idx.append(np.full(grouped_predictions.shape[0], group_idx, dtype=int))
                    representative = montecarlo_data[first_idx[group_idx]]
                    unique_groundtruth.append(representative['groundtruth']) # this is done differently durng calibration
                    unique_img_paths.append(representative.get('datapath'))

            if grouped_predictions_rows:
                # cls_score_fn = "entropy" ##
                montecarlo_predictions = unique_pred_mean
                self.mccp.y_val = np.stack(unique_groundtruth, axis=0)
                if montecarlo_img_path is not None:
                    montecarlo_img_path = unique_img_paths
                # montecarlo_img_path = np.array(montecarlo_img_path)[first_idx].tolist()
                montecarlo_all_predictions = np.vstack(grouped_predictions_rows)
                montecarlo_group_batch_idx = np.concatenate(grouped_batch_idx)
        
        if self.data_format == "cxcywh":
            # convert cxcywh to xyxy for the predictions and labels
            montecarlo_predictions[:,-4:] = cxcywh_to_xyxy(montecarlo_predictions[:,-4:])
            if self.mccp.y_val is not None:
                self.mccp.y_val[:,-4:] = cxcywh_to_xyxy(self.mccp.y_val[:,-4:])
            try:
                montecarlo_all_predictions[:,-4:] = cxcywh_to_xyxy(montecarlo_all_predictions[:,-4:])
            except NameError:
                pass
        elif self.data_format == "xywh":
            # convert xywh to xyxy for the predictions and labels
            montecarlo_predictions[:,-4:] = xywh_to_xyxy(montecarlo_predictions[:,-4:])
            if self.mccp.y_val is not None:
                self.mccp.y_val[:,-4:] = xywh_to_xyxy(self.mccp.y_val[:,-4:])
            try:
                montecarlo_all_predictions[:,-4:] = xywh_to_xyxy(montecarlo_all_predictions[:,-4:])
            except NameError:
                pass
        elif self.data_format == "xyxy":
           pass           
        
        # # Process predictions and labels (consider only classes detected during calibration)
        # # if self.mccp.y_val is not None:
        # # Find the intersection of q_hat[0].keys() and q_hat[1].keys() to 
        # # get the classes detected during calibration only for class-
        # # conditioned, else use one the q_hat[0].keys().
        # if self.conditioned_on == "class":
        #     self.mccp.q_hat[0] = {k: v for k, v in self.mccp.q_hat[0].items() if v is not None}
        #     self.mccp.q_hat[1] = {k: v for k, v in self.mccp.q_hat[1].items() if v is not None}
        #     detected_groups = set(self.mccp.q_hat[0].keys()).intersection(set(self.mccp.q_hat[1].keys()))
        # elif self.conditioned_on == "boxsize":
        #     detected_groups = set(self.mccp.q_hat[0].keys())
        # elif self.conditioned_on == "boxbin":
        #     detected_classes = set(self.mccp.q_hat[0].keys())
        #     bin_keys = list(self.mccp.q_hat[1].keys())
        #     mins, maxs = zip(*bin_keys)
        #     detected_groups = list(detected_classes) + [min(mins), max(maxs)]
        # else:
        #     detected_groups = set(self.mccp.q_hat[0].keys())

        # # TODO: fix this function
        # montecarlo_predictions, self.mccp.y_val, img_datapath_x = \
        #     self.process_detected_calibration_classes(
        #         predictions = montecarlo_predictions, labels = self.mccp.y_val, 
        #         detected_groups = detected_groups, condition_on = self.conditioned_on, 
        #         datapath_x = montecarlo_img_path)
        img_datapath_x = montecarlo_img_path

        x_cls = np.concatenate([
            montecarlo_predictions[:, [self.pred_cls_idx]],   # class id
            montecarlo_predictions[:, self.pred_probs_start_idx:-4] # class probabilities
        ], axis=1) # predicted class and class probabilities
        prediction_coordinates = montecarlo_predictions[:,-4:] # predicted bounding box coordinates
        try:
            x_cls_all = montecarlo_all_predictions[:, self.pred_probs_start_idx:-4]
        except NameError:
            pass

        if self.conditioned_on in ["class", "multiclass", None]:
            x_coord_1 = montecarlo_predictions[:,[self.pred_cls_idx,-4]] # predicted class and coordinate
            x_coord_2 = montecarlo_predictions[:,[self.pred_cls_idx,-3]]
            x_coord_3 = montecarlo_predictions[:,[self.pred_cls_idx,-2]]
            x_coord_4 = montecarlo_predictions[:,[self.pred_cls_idx,-1]]
        elif self.conditioned_on == "boxsize":
            coords = montecarlo_predictions[:,-4:]
            # box_areas = np.prod(coords[:,2:4], axis=1) # box size as width*height
            # box_areas = np.prod(coords[:, 2:4] - coords[:, 0:2], axis=1) # box size as (x2-x1)*(y2-y1)
            prediction_widths = pred_means = np.stack([sample['widths'] for sample in montecarlo_data])
            prediction_heights = pred_means = np.stack([sample['heights'] for sample in montecarlo_data])
            box_areas = self.compute_boundingbox_areas(coordinates = coords, 
                                                       widths = prediction_widths, 
                                                       heights = prediction_heights)
            x_coord_1 = np.column_stack((box_areas, coords[:,0])) # box size and coordinate
            x_coord_2 = np.column_stack((box_areas, coords[:,1]))
            x_coord_3 = np.column_stack((box_areas, coords[:,2]))
            x_coord_4 = np.column_stack((box_areas, coords[:,3]))
        elif self.conditioned_on == "boxbin":
            coords = montecarlo_predictions[:,-4:]
            # box_areas = np.prod(coords[:,2:4], axis=1) # box size as width*height
            box_areas = np.prod(coords[:, 2:4] - coords[:, 0:2], axis=1) # box size as (x2-x1)*(y2-y1)
            # n_bin = self.condition_thresholds[0]
            # n_samples_per_bin = len(coords) // n_bin
            # sorted_indices = np.argsort(box_areas)
            x_coord_1 = np.column_stack((box_areas, coords[:,0])) # box size and coordinate
            x_coord_2 = np.column_stack((box_areas, coords[:,1]))
            x_coord_3 = np.column_stack((box_areas, coords[:,2]))
            x_coord_4 = np.column_stack((box_areas, coords[:,3]))

        y_true_boxes = None
        if self.mccp.y_val is not None:
            y_test_cls = self.mccp.y_val[:,self.gt_cls_idx]
            y_coord_1 = self.mccp.y_val[:,-4]
            y_coord_2 = self.mccp.y_val[:,-3]
            y_coord_3 = self.mccp.y_val[:,-2]
            y_coord_4 = self.mccp.y_val[:,-1]
            y_true_boxes = self.mccp.y_val[:,-4:]
        else:
            y_test_cls = None
            y_coord_1 = None
            y_coord_2 = None
            y_coord_3 = None
            y_coord_4 = None

        q_hat_labels = self.mccp.q_hat[0]
        q_hat_coords = self.mccp.q_hat[1]

        q_hat_by_coord = {}
        if self.conditioned_on in ["class", "multiclass"]:
            for cls, coords in q_hat_coords.items():
                for coord_name, q_value in zip(['c1', 'c2', 'c3', 'c4'], coords):
                    if coord_name not in q_hat_by_coord:
                        q_hat_by_coord[coord_name] = {}
                    q_hat_by_coord[coord_name][cls] = q_value
        elif self.conditioned_on == "boxsize":
            for size_category, coords in q_hat_coords.items():
                for coord_name, q_value in zip(['c1', 'c2', 'c3', 'c4'], coords):
                    if coord_name not in q_hat_by_coord:
                        q_hat_by_coord[coord_name] = {}
                    q_hat_by_coord[coord_name][size_category] = q_value
        elif self.conditioned_on == "boxbin":
            for (min_y, max_y), coords in q_hat_coords.items():
                for coord_name, q_value in zip(['c1', 'c2', 'c3', 'c4'], coords):
                    if coord_name not in q_hat_by_coord:
                        q_hat_by_coord[coord_name] = {}
                    q_hat_by_coord[coord_name][(min_y, max_y)] = q_value
        elif self.conditioned_on is None:
            for coord_name, q_value in zip(['c1', 'c2', 'c3', 'c4'], q_hat_coords['coords']):
                q_hat_by_coord[coord_name] = q_value

        if self.conformal_prediction_cls == "classthr":
            pred_set_cls, pred_labels_cls, pred_probs_cls = classthr_cp(q_hat_labels, x_cls,
                                                                        score_fn="probability")
        elif self.conformal_prediction_cls == "classthr_Entropy":
            pred_set_cls, pred_labels_cls, pred_probs_cls = classthr_cp(q_hat_labels, x_cls,
                                                                        score_fn="entropy",
                                                                        montecarlo_grouped_batch_data=x_cls_all,
                                                                        mapping_multiple_predictions_array=montecarlo_group_batch_idx,
                                                                        lambda_ = self.lambda_)
        elif self.conformal_prediction_cls == "classthr_KLD":
            pred_set_cls, pred_labels_cls, pred_probs_cls = classthr_cp(q_hat_labels, x_cls,
                                                                        score_fn="kld",
                                                                        montecarlo_grouped_batch_data=x_cls_all,
                                                                        mapping_multiple_predictions_array=montecarlo_group_batch_idx,
                                                                        lambda_ = self.lambda_)

        elif self.conformal_prediction_cls == "classthr_newEntropy":
            pred_set_cls, pred_labels_cls, pred_probs_cls = classthr_cp(q_hat_labels, x_cls,
                                                                        score_fn="newentropy",
                                                                        montecarlo_grouped_batch_data=x_cls_all,
                                                                        mapping_multiple_predictions_array=montecarlo_group_batch_idx,
                                                                        lambda_ = self.lambda_)
        elif self.conformal_prediction_cls == "classthr_newKLD":
            pred_set_cls, pred_labels_cls, pred_probs_cls = classthr_cp(q_hat_labels, x_cls,
                                                                        score_fn="newkld",
                                                                        montecarlo_grouped_batch_data=x_cls_all,
                                                                        mapping_multiple_predictions_array=montecarlo_group_batch_idx,
                                                                        lambda_ = self.lambda_)

        # for the bounding box coordinates
        pred_set_b1, upper_pred_b1, lower_pred_b1, intervals_b1 = sc_cp(x_coord_1, 
                                                                        q_hat_by_coord['c1'], 
                                                                        conditioned_on=self.conditioned_on,
                                                                        condition_thresholds=self.condition_thresholds)
        pred_set_b2, upper_pred_b2, lower_pred_b2, intervals_b2 = sc_cp(x_coord_2, 
                                                                        q_hat_by_coord['c2'], 
                                                                        conditioned_on=self.conditioned_on,
                                                                        condition_thresholds=self.condition_thresholds)
        pred_set_b3, upper_pred_b3, lower_pred_b3, intervals_b3 = sc_cp(x_coord_3, 
                                                                        q_hat_by_coord['c3'], 
                                                                        conditioned_on=self.conditioned_on,
                                                                        condition_thresholds=self.condition_thresholds)
        pred_set_b4, upper_pred_b4, lower_pred_b4, intervals_b4 = sc_cp(x_coord_4, 
                                                                        q_hat_by_coord['c4'], 
                                                                        conditioned_on=self.conditioned_on,
                                                                        condition_thresholds=self.condition_thresholds)
        
        # Coordinates of largest and smallest predicted bounding boxes
        l_bbox = np.column_stack((lower_pred_b1, lower_pred_b2, upper_pred_b3, upper_pred_b4))
        s_bbox = np.column_stack((upper_pred_b1, upper_pred_b2, lower_pred_b3, lower_pred_b4))
        # # correct small/large box coordinades if needed
        # corrected_boxes = np.array([correct_small_large_boxes(s_box, l_box) for s_box, l_box in zip(s_bbox, l_bbox)])
        # s_bbox = corrected_boxes[:, 0]
        # l_bbox = corrected_boxes[:, 1]

        # # update regression prediction based on the corrections
        # lower_pred_b1 = l_bbox[:,0]
        # lower_pred_b2 = l_bbox[:,1]
        # upper_pred_b3 = l_bbox[:,2]
        # upper_pred_b4 = l_bbox[:,3]
        # upper_pred_b1 = s_bbox[:,0]
        # upper_pred_b2 = s_bbox[:,1]
        # lower_pred_b3 = s_bbox[:,2]
        # lower_pred_b4 = s_bbox[:,3]
        # y_coord_1 = y_true_boxes[:,0]
        # y_coord_2 = y_true_boxes[:,1]
        # y_coord_3 = y_true_boxes[:,2]
        # y_coord_4 = y_true_boxes[:,3]
        
        # Evaluation
        # BBox Coverage
        empirical_coverage_b1 = self.compute_interval_coverage(lower_pred_b1, 
                                                               upper_pred_b1, 
                                                               y_coord_1)
        empirical_coverage_b2 = self.compute_interval_coverage(lower_pred_b2, 
                                                               upper_pred_b2, 
                                                               y_coord_2)
        empirical_coverage_b3 = self.compute_interval_coverage(lower_pred_b3, 
                                                               upper_pred_b3, 
                                                               y_coord_3)
        empirical_coverage_b4 = self.compute_interval_coverage(lower_pred_b4, 
                                                               upper_pred_b4, 
                                                               y_coord_4)
        # MAE
        upper_mae_b1 = self.compute_mae(y_coord_1, upper_pred_b1)
        lower_mae_b1 = self.compute_mae(y_coord_1, lower_pred_b1)
        full_mae_b1 = upper_mae_b1 + lower_mae_b1 if y_coord_1 is not None else None
        upper_mae_b2 = self.compute_mae(y_coord_2, upper_pred_b2)
        lower_mae_b2 = self.compute_mae(y_coord_2, lower_pred_b2)
        full_mae_b2 = upper_mae_b2 + lower_mae_b2 if y_coord_2 is not None else None
        upper_mae_b3 = self.compute_mae(y_coord_3, upper_pred_b3)
        lower_mae_b3 = self.compute_mae(y_coord_3, lower_pred_b3)
        full_mae_b3 = upper_mae_b3 + lower_mae_b3 if y_coord_3 is not None else None
        upper_mae_b4 = self.compute_mae(y_coord_4, upper_pred_b4)
        lower_mae_b4 = self.compute_mae(y_coord_4, lower_pred_b4)
        full_mae_b4 = upper_mae_b4 + lower_mae_b4 if y_coord_4 is not None else None
        # Label Coverage
        empirical_coverage_cls = self.compute_label_coverage(pred_set_cls, 
                                                             y_test_cls)
        # Top-1 Accuracy
        top1_acc_cls = self.compute_top1_accuracy(y_test_cls, pred_set_cls, 
                                                  y_pred_probs = pred_probs_cls)
        # Top-5 Accuracy
        top5_acc_cls = self.compute_top5_accuracy(y_test_cls, pred_set_cls, 
                                                  y_pred_probs = pred_probs_cls)
        # MSS
        mss = self.compute_mean_set_size(pred_set_cls)
        # MPIW
        mpiw = self.compute_mean_prediction_interval_width(intervals_b1, intervals_b2, 
                                                           intervals_b3, intervals_b4)
        # Coverage S, M, L
        # small_coverage_largebox = self.compute_small_coverage(self.mccp.y_val[:,1:5])
        # Comput IoU for largest and smallest predicted bounding boxes
        iou_l = self.compute_mean_iou(y_true_boxes=y_true_boxes, y_pred_boxes=l_bbox) if y_true_boxes is not None else None
        iou_s = self.compute_mean_iou(y_true_boxes=y_true_boxes, y_pred_boxes=s_bbox) if y_true_boxes is not None else None
        iou_p = self.compute_mean_iou(y_true_boxes=y_true_boxes, y_pred_boxes=prediction_coordinates) if y_true_boxes is not None else None
        # mAP@[.50:.95] for the largest, smallest and model-predicted bounding boxes (prediction data only)
        pred_cls = montecarlo_predictions[:,self.pred_cls_idx]
        pred_scores = np.max(montecarlo_predictions[:,self.pred_probs_start_idx:-4], axis=1)
        map_l = self.compute_map(y_true_boxes, l_bbox, self.mccp.y_val[:,self.gt_cls_idx], pred_cls, pred_scores) if y_true_boxes is not None else None
        map_s = self.compute_map(y_true_boxes, s_bbox, self.mccp.y_val[:,self.gt_cls_idx], pred_cls, pred_scores) if y_true_boxes is not None else None
        map_p = self.compute_map(y_true_boxes, prediction_coordinates, self.mccp.y_val[:,self.gt_cls_idx], pred_cls, pred_scores) if y_true_boxes is not None else None

        self.mccp.results =  {'cls_pred_set': pred_set_cls,
                              'top1_accuracy': top1_acc_cls,
                              'top5_accuracy': top5_acc_cls,
                              'cls_empirical_coverage': empirical_coverage_cls,
                              'mss': mss,
                              'mpiw': mpiw,
                              'iou_largest': iou_l,
                              'iou_smallest': iou_s,
                              'iou_predicted': iou_p,
                              'map_largest': map_l,
                              'map_smallest': map_s,
                              'map_predicted': map_p,
                              'bbox_largest': l_bbox, # largest boxes
                              'bbox_smallest': s_bbox, # smallest boxes
                              'bbox_predicted': prediction_coordinates, # predicted box coordinates
                              'bc1_pred_set': pred_set_b1,
                              'bc1_upper_pred': upper_pred_b1,
                              'bc1_lower_pred': lower_pred_b1,
                              'bc1_interval': intervals_b1,
                              'bc1_full_mae': full_mae_b1,
                              'bc1_cov': empirical_coverage_b1,
                              'bc2_pred_set': pred_set_b2,
                              'bc2_upper_pred': upper_pred_b2,
                              'bc2_lower_pred': lower_pred_b2,
                              'bc2_interval': intervals_b2,
                              'bc2_full_mae': full_mae_b2,
                              'bc2_cov': empirical_coverage_b2,
                              'bc3_pred_set': pred_set_b3,
                              'bc3_upper_pred': upper_pred_b3,
                              'bc3_lower_pred': lower_pred_b3,
                              'bc3_interval': intervals_b3,
                              'bc3_full_mae': full_mae_b3,
                              'bc3_cov': empirical_coverage_b3,
                              'bc4_pred_set': pred_set_b4,
                              'bc4_upper_pred': upper_pred_b4,
                              'bc4_lower_pred': lower_pred_b4,
                              'bc4_interval': intervals_b4,
                              'bc4_full_mae': full_mae_b4,
                              'bc4_cov': empirical_coverage_b4}
        
        if self.mccp.data_loader.dataset_type in ["obp"]:
            # Create image paths for each data point using image numbers and filename mapping
            if self.mccp.y_val is not None:
                image_numbers = self.mccp.y_val[:, 0]  # First column contains image numbers
                base_path = '/home/data/images/'
                img_datapath_x = [f"{base_path}{self.mccp.data_loader.filename_mapping[int(num)]}" 
                                  for num in image_numbers]
                y_val = self.mccp.y_val[:, 1:]
            else:
                y_val = None
        elif self.mccp.data_loader.dataset_type in ["coco80", "coco90", "cityscapes", "bdd100k"]:
            y_val = self.mccp.y_val
        else:
            raise ValueError("Dataset type need to define the index for the class label and the coordinates.")
        # detection_outputs_saved = self.save_detection_outputs(self.mccp.out_det_filename + ".csv", 
        #                                                       self.mccp.results, 
        #                                                       y_val, 
        #                                                       img_datapath=img_datapath_x, 
        #                                                       save_data=True)
        # self.save_montecarlo_predictions(montecarlo_data, self.mccp.out_det_filename \
        #                                  + "_montecarlo.csv")

        # Compute and save confusion matrix for classification
        if y_test_cls is not None:
            cm = self.confusion_matrix(y_test_cls, pred_set_cls)
            plot_save_confusion_matrix(cm, filename = self.mccp.out_det_filename + "_confusion_matrix.png")

        # # Visualize images with the predicted bounding boxes
        # if save_images:
        #     # Check if the output directory exists, if not create it
        #     if not os.path.exists(path_to_images):
        #         os.makedirs(path_to_images)

        #     # Sort the detection outputs by frame number extracted from the image path
        #     detection_outputs_saved["frame_num"] = (detection_outputs_saved["datapath_x"]
        #                                             .str.extract(r"current_frame_(\d+)\.png")
        #                                             .astype(int)
        #                                             )
        #     detection_outputs_saved = detection_outputs_saved.sort_values("frame_num")
            
        #     for img_path, group in detection_outputs_saved.groupby('datapath_x', sort=False):
        #         base_filename = os.path.basename(img_path)
        #         out_path = os.path.join(path_to_images, base_filename)
        #         draw_all_boxes(img_path, group, out_path=out_path,data_format='xyxy', ious = [[], [], []], show=True, print_values=True, save=True)

        return self.mccp.results
    

    def correction(self, alpha: float, correction_method: str = "bonferroni", m: int = 1) -> float:
        if correction_method == "bonferroni":
            corrected_alpha = alpha / m
        elif correction_method == "max-rank":
            corrected_alpha = alpha
        else:
            corrected_alpha = alpha
            # corrected_alpha = 1 - (1 - alpha) ** (1/m)
        return corrected_alpha


    def compute_boundingbox_areas(self, coordinates: np.ndarray, widths: Optional[np.ndarray] = None, heights: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Compute the areas of bounding boxes given their coordinates.
        If widths and heights are provided, they will be used to compute the areas.
        Otherwise, the areas will be computed from the coordinates.

        Args:
            coordinates (np.ndarray): Array of shape (N, 4) containing bounding box coordinates in the format [x1, y1, x2, y2].
            widths (Optional[np.ndarray]): Optional array of shape (N,) containing widths of bounding boxes.
            heights (Optional[np.ndarray]): Optional array of shape (N,) containing heights of bounding boxes.
        Returns:
            np.ndarray: Array of shape (N,) containing the areas of the bounding boxes.
        """
        if widths is not None and heights is not None:
            # unnormalize xyxy coordinates using image widths/heights before computing area
            x1 = coordinates[:, 0] * widths
            y1 = coordinates[:, 1] * heights
            x2 = coordinates[:, 2] * widths
            y2 = coordinates[:, 3] * heights
            areas = (x2 - x1) * (y2 - y1)
        else:
            areas = np.prod(coordinates[:, 2:4] - coordinates[:, 0:2], axis=1)  # (x2-x1)*(y2-y1)
        return areas
    

    def process_detected_calibration_classes(self, predictions: Optional[np.ndarray] = None, 
                                             labels: Optional[np.ndarray] = None, 
                                             detected_groups: Optional[Union[List[Any], Dict[Any, Any]]] = None, 
                                             condition_on: str = 'class', 
                                             datapath_x: Optional[List[str]] = None) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[List[str]]]:
        # Filter predictions and labels to consider only classes detected during calibration
        if condition_on in ['class', 'boxsize']:
            mask = np.isin(predictions[:,self.pred_cls_idx], list(detected_groups))
        elif condition_on == 'boxbin':
            # For boxbin, detected_groups contains both class labels and box area thresholds
            detected_classes = list(detected_groups[:-2])
            detected_bin_sizes = list(detected_groups[-2:])
            mask_class = np.isin(predictions[:,self.pred_cls_idx], detected_classes)
            box_areas = np.prod(predictions[:,-4:][:, 2:4] - predictions[:,-4:][:, 0:2], axis=1) # box size as (x2-x1)*(y2-y1)
            min_area, max_area = detected_bin_sizes
            mask_bin = (box_areas >= min_area) & (box_areas < max_area)
            mask = mask_class & mask_bin
        else:
            mask = np.ones(len(predictions), dtype=bool)  # keep all if no conditioning

        filtered_predictions = predictions[mask]
        try:
            filtered_labels = labels[mask]
        except IndexError:
            filtered_labels = None
        if datapath_x is not None:
            filtered_datapath_x = np.array(datapath_x)[mask].tolist()
        else:
            filtered_datapath_x = None
        return filtered_predictions, filtered_labels, filtered_datapath_x
    

    def save_detection_outputs(self, filename: str, 
                               results: Dict[str, Any], 
                               y_true: np.ndarray, 
                               img_datapath: Optional[List[str]] = None,
                               save_data: bool = False) -> None:
        """
        Create a per-sample table with metadata and predictions.

        Columns:
            - datapath_x
            - cls_pred_set
            - l_bbox
            - s_bbox
            - true_bbox
            - true_label
        """
        n_samples = len(results["bbox_largest"])
        df = pd.DataFrame({
            "datapath_x": img_datapath,
            "cls_pred_set": results["cls_pred_set"],
            "l_bbox": list(results["bbox_largest"]),
            "s_bbox": list(results["bbox_smallest"]),
            "true_bbox": list(y_true[:,-4:]) if y_true is not None else [None] * n_samples,
            "pred_bbox": list(results["bbox_predicted"]),
            "true_label": y_true[:,0] if y_true is not None else [None] * n_samples,
        })

        if save_data:
            df.to_csv(filename, index=False)

        return df
    

    def save_montecarlo_predictions(self, montecarlo_data: List[Dict[str, Any]], filename: str) -> None:
        # Implementation for saving Monte Carlo predictions
        # Extract only prediction, pred_mean, and groundtruth fields
        filtered_data = []
        for item in montecarlo_data:
            filtered_item = {
                'prediction': item.get('prediction'),
                'pred_mean': item.get('pred_mean'),
                'groundtruth': item.get('groundtruth')
            }
            filtered_data.append(filtered_item)
        
        df = pd.DataFrame(filtered_data)
        df.to_csv(filename, index=False)
        print(f"Saved Monte Carlo predictions with selected fields to: {filename}")


    # Evaluation metrics
    def compute_mae(self, y_true: Optional[np.ndarray], y_pred: np.ndarray) -> Optional[float]:
        if y_true is None:
            return None
        return mae(y_true, y_pred)
    

    def compute_interval_coverage(self, lower_preds: np.ndarray, upper_preds: np.ndarray, y_true: Optional[np.ndarray]) -> Optional[float]:
        if y_true is None:
            return None
        return ((y_true >= lower_preds) & (y_true <= upper_preds)).mean()
    
    
    def compute_label_coverage(self, pred_set: List[List[Any]], y_true: Optional[np.ndarray]) -> Optional[float]:
        if y_true is None:
            return None
        return np.mean([y in S for y, S in zip(y_true, pred_set)])
    
    
    def compute_mean_set_size(self, pred_set: List[List[Any]]) -> float:
        return np.mean([len(S) for S in pred_set])
    

    def compute_mean_prediction_interval_width(self, intervals_b1: np.ndarray, 
                                               intervals_b2: np.ndarray, 
                                               intervals_b3: np.ndarray, 
                                               intervals_b4: np.ndarray) -> float:
        all_intervals = np.concatenate([intervals_b1,
                                        intervals_b2,
                                        intervals_b3,
                                        intervals_b4])
        mean_all = np.mean(all_intervals)
        return mean_all
    

    def compute_mean_iou(self, y_true_boxes: Optional[np.ndarray] = None, y_pred_boxes: Optional[np.ndarray] = None) -> float:
        ious = []
        for true_box, pred_box in zip(y_true_boxes, y_pred_boxes):
            # iou = compute_iou(true_box, pred_box, data_format='cxcywh')
            iou = compute_iou(true_box, pred_box, data_format='xyxy')
            ious.append(iou)
        return np.mean(ious)
    

    def compute_top1_accuracy(self, y_true: np.ndarray, y_pred: List[List[Any]], y_pred_probs: Optional[np.ndarray] = None) -> float:
        if y_true is None:
            return None
        correct = 0
        for true, pred, prob in zip(y_true, y_pred, y_pred_probs):
            max_prob = np.max(prob)
            idx_max_prob = np.where(prob == max_prob)[0].tolist()
            find_pred = [pred[i] for i in idx_max_prob]
            if true in find_pred: # if true label is among the predicted labels with the highest probability
                 correct += 1
        return correct / len(y_true)
    

    def compute_top5_accuracy(self, y_true: np.ndarray, y_pred: List[List[Any]], y_pred_probs: Optional[np.ndarray] = None) -> float:
        if y_true is None:
            return None
        correct = 0
        for true, pred, prob in zip(y_true, y_pred, y_pred_probs):
            top5_preds = np.argsort(prob)[-5:]  # last 5 = top 5
            find_pred = [pred[i] for i in top5_preds]
            # if true in pred[:5]:
            if true in find_pred: # if true label is among the predicted labels with the top 5 probabilities
                correct += 1
        return correct / len(y_true)


    def confusion_matrix(self, y_true: np.ndarray, y_pred: List[List[Any]]) -> np.ndarray:
        num_classes = self.num_classes
        cm = np.zeros((num_classes, num_classes), dtype=int)

        for true_, pred_ in zip(y_true.astype(int), y_pred):
            for p in pred_:
                cm[true_, int(p)] += 1

        return cm


    def compute_map(self, y_true_boxes: np.ndarray, y_pred_boxes: np.ndarray, 
                    y_true_cls: np.ndarray, y_pred_cls: np.ndarray,
                    scores: np.ndarray, iou_thresholds: Optional[np.ndarray] = None) -> float:
        """Compute mAP averaged over IoU thresholds (default 0.50:0.05:0.95).

        Each sample is a prediction matched to one ground truth box (xyxy format).
        A prediction is a true positive at threshold t if the predicted class equals
        the ground truth class and IoU >= t. Predictions are ranked by score within
        each ground truth class, AP is the COCO 101-point interpolated area under the
        precision-recall curve, and the result is averaged over classes and thresholds.
        """
        if iou_thresholds is None:
            iou_thresholds = np.linspace(0.5, 0.95, 10)
        y_true_boxes = np.asarray(y_true_boxes, dtype=float)
        y_pred_boxes = np.asarray(y_pred_boxes, dtype=float)
        y_true_cls = np.asarray(y_true_cls)
        y_pred_cls = np.asarray(y_pred_cls)
        scores = np.asarray(scores, dtype=float)

        ious = np.array([compute_iou(t, p, data_format='xyxy')
                        for t, p in zip(y_true_boxes, y_pred_boxes)])
        cls_match = y_true_cls == y_pred_cls
        recall_grid = np.linspace(0, 1, 101)

        aps = []
        for cls in np.unique(y_true_cls):
            n_gt = int(np.sum(y_true_cls == cls))
            # predictions are ranked per predicted class, recall is relative to the ground truths of that class
            idx = np.where(y_pred_cls == cls)[0]
            idx = idx[np.argsort(-scores[idx], kind='stable')]
            for thr in iou_thresholds:
                tp = (cls_match[idx] & (ious[idx] >= thr)).astype(float)
                if len(idx) == 0:
                    aps.append(0.0)
                    continue
                tp_cum = np.cumsum(tp)
                fp_cum = np.cumsum(1 - tp)
                recall = tp_cum / n_gt
                precision = tp_cum / (tp_cum + fp_cum)
                precision = np.maximum.accumulate(precision[::-1])[::-1]
                inds = np.searchsorted(recall, recall_grid, side='left')
                interp = np.array([precision[i] if i < len(precision) else 0.0 for i in inds])
                aps.append(float(interp.mean()))
        return float(np.mean(aps)) if aps else 0.0
    

    # def compute_small_coverage(self, lower_preds, upper_preds, y_true):
    #     return np.mean((y_true < lower_preds) | (y_true > upper_preds))
    

    # def compute_coordinate_residuals(self, y_true, upper_preds, lower_preds):
    #     upper_residuals = np.abs(y_true - upper_preds)
    #     lower_residuals = np.abs(y_true - lower_preds)
    #     return upper_residuals, lower_residuals
    
