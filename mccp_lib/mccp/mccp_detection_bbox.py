from mccp_lib.conformal_prediction import sc_sigma
from mccp_lib.datasets.loader import DatasetLoader
from mccp_lib.conformal_prediction.sc import sc_calibration_additive, sc_calibration_additive_with_scores, sc_cp
from mccp_lib.utils.proc_data import compute_iou, cxcywh_to_xyxy, xywh_to_xyxy
from mccp_lib.utils.output_data import (
    draw_all_boxes, draw_all_boxes_with_pred, plot_save_bin_iou, plot_save_bin_areas,
    plot_save_bin_errors,
)

import os
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error as mae
from typing import List, Optional, Any, Dict


class MCCPDetectionBBox():

    def __init__(self, mccp_instance: Any, 
                 inference_mode: str = "mcdropout", 
                 tta_config: Optional[Dict[str, Any]] = None,
                 conformal_prediction_bbox: str = "std",
                 conformal_prediction_condition: str = "class", 
                 label_selection: str = "mode") -> None:
        
        self.mccp = mccp_instance
        self.inference_mode = inference_mode
        self.tta_config = tta_config
        self.dataset_type = self.mccp.data_loader.dataset_type
        self.pred_cls_idx = self.mccp.data_loader.pred_cls_idx
        self.pred_probs_start_idx = self.mccp.data_loader.pred_probs_start_idx
        self.gt_cls_idx = self.mccp.data_loader.gt_cls_idx
        self.conformal_prediction_bbox = conformal_prediction_bbox
        self.use_sigma = conformal_prediction_condition == "boxbin_sigma"
        self.conditioned_on = "boxbin" if self.use_sigma else conformal_prediction_condition
        self.label_selection = label_selection # "mode" or "classgroups" or "softmax"
        self.condition_thresholds = [0.01, 0.09] if self.conditioned_on == "boxsize" else [80]

        self.data_format = self.mccp.data_loader.data_format
        
        self.num_classes = self.mccp.data_loader.num_classes
        self.class_labels = list(range(self.num_classes))
        self.num_classes = len(self.class_labels)
        self.alpha_labels = [self.mccp.alpha[0] for i in range(self.num_classes)]
        self.alpha_coords = self.mccp.alpha[-1]
        self.alpha_coords = self.correction(self.alpha_coords, correction_method="bonferroni", m=4)
        return
    

    def _calibration_predictions(self, images, labels, paths):
        mode = {"inference_withnoise": "inference", "tta_realtime": "tta"}.get(
            self.inference_mode, self.inference_mode
        )
        predictions, matched, _, _ = self.mccp.get_dynamic_predictions(
            x_data=images, y_data=labels, inference_mode=mode, tta_config=self.tta_config,
            datapath_x=paths, label_selection=self.label_selection, get_data=True
        )
        convert = {"cxcywh": cxcywh_to_xyxy, "xywh": xywh_to_xyxy}.get(self.data_format)
        if convert is not None:
            predictions[:, -4:] = convert(predictions[:, -4:])
            matched[:, -4:] = convert(matched[:, -4:])
        return predictions, matched

    def _fit_training_sigma(self):
        # A separate loader keeps training paths and metadata out of the other splits.
        loader = DatasetLoader()
        images, labels = loader.load_data(self.dataset_type, *self.mccp.training_paths, qdc_limit=None)
        predictions, matched = self._calibration_predictions(images, labels, loader.datapath_x)
        return sc_sigma.fit_sigma(predictions[:, -4:], matched[:, -4:], self.alpha_coords)

    def calibration(self) -> None:
        if self.use_sigma:
            self.sigma = self._fit_training_sigma()
            print("Training sigma (x1, y1, x2, y2):", self.sigma)

        montecarlo_predictions_cal, self.mccp.y_cal = self._calibration_predictions(
            self.mccp.x_cal, self.mccp.y_cal, self.mccp.datapath_x_cal
        )
        y_cal_labels = self.mccp.y_cal[:,self.gt_cls_idx]

        # Run CQR calibration
        q_hat = []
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
            x_coords = montecarlo_predictions_cal[:,-4:]
            y_coords = self.mccp.y_cal[:,-4:]
            box_areas = np.prod(x_coords[:, 2:4] - x_coords[:, 0:2], axis=1) # box size as (x2-x1)*(y2-y1)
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
            x_coords = montecarlo_predictions_cal[:,-4:]
            y_coords = self.mccp.y_cal[:,-4:]
            box_areas = np.prod(x_coords[:, 2:4] - x_coords[:, 0:2], axis=1) # box size as (x2-x1)*(y2-y1)
            gt_box_areas = np.prod(y_coords[:,2:4] - y_coords[:,0:2], axis=1) # ground truth box size as (x2-x1)*(y2-y1)
            n_bin = self.condition_thresholds[0]
            if self.use_sigma:
                bins = sc_sigma.area_bins(gt_box_areas, n_bin)
            else:
                n = len(x_coords) // n_bin
                order = np.argsort(gt_box_areas)
                bins = ((order[i*n:(i+1)*n], None) for i in range(n_bin))
            cal_bin_rows = []
            cal_bin_areas = []
            cal_bin_errors = []
            for i, (bin_indices, bounds) in enumerate(bins):
                x_bin = x_coords[bin_indices]
                y_bin = y_coords[bin_indices]
                selected_areas = gt_box_areas[bin_indices]
                if x_bin.size > 0 and y_bin.size > 0:
                    print(f"Calibrating box bin {i+1}/{n_bin}: {x_bin.shape[0]} samples")
                    if self.use_sigma:
                        # The maximum already covers all four coordinates jointly.
                        q_hat_bin, cal_scores = sc_sigma.calibrate_bin(
                            x_bin, y_bin, self.sigma, alpha=self.mccp.alpha[-1]
                        )
                    else:
                        q_hat_bin, cal_scores = sc_calibration_additive_with_scores(
                            x_bin, y_bin, n=len(x_bin), alpha=self.alpha_coords
                        )
                    cal_bin_errors.append(cal_scores)
                    min_box_area = float(np.min(selected_areas))
                    max_box_area = float(np.max(selected_areas))
                    q_hat_coords[bounds or (min_box_area, max_box_area)] = q_hat_bin
                    cal_bin_areas.append(selected_areas)
                    # Largest/smallest boxes of the calibration samples of this bin (as in sc_cp)
                    q = q_hat_bin * self.sigma if self.use_sigma else q_hat_bin
                    l_bin = np.column_stack((x_bin[:,0]-q[0], x_bin[:,1]-q[1], x_bin[:,2]+q[2], x_bin[:,3]+q[3]))
                    s_bin = np.column_stack((x_bin[:,0]+q[0], x_bin[:,1]+q[1], x_bin[:,2]-q[2], x_bin[:,3]-q[3]))
                    cal_bin_rows.append({'bin': len(cal_bin_rows) + 1,
                                         'min_area': min_box_area,
                                         'max_area': max_box_area,
                                         'n_samples': int(len(x_bin)),
                                         'iou_largest': self.compute_mean_iou(y_bin, l_bin),
                                         'iou_smallest': self.compute_mean_iou(y_bin, s_bin),
                                         'iou_predicted': self.compute_mean_iou(y_bin, x_bin)})
            # Mean IoU and number of samples of every box-size bin at calibration time
            if cal_bin_rows:
                cal_bin_iou_name = f"{self.mccp.out_det_filename}_cal_bin_iou_{len(cal_bin_rows)}bins"
                pd.DataFrame(cal_bin_rows).to_csv(cal_bin_iou_name + ".csv", index=False)
                plot_save_bin_iou(pd.DataFrame(cal_bin_rows), filename=cal_bin_iou_name + ".png",
                                  title="Calibration data")
                plot_save_bin_areas(cal_bin_areas, filename=f"{self.mccp.out_det_filename}_cal_bin_areas_{len(cal_bin_rows)}bins.png",
                                    title="Calibration data")
                plot_save_bin_errors(
                    cal_bin_errors,
                    filename=f"{self.mccp.out_det_filename}_cal_bin_errors_{len(cal_bin_rows)}bins.png",
                )
        elif self.conditioned_on is None:
            x_coords = montecarlo_predictions_cal[:,-4:]
            y_coords = self.mccp.y_cal[:,-4:]
            q_hat_coord = sc_calibration_additive(x_coords, y_coords, 
                                                  n=len(x_coords), 
                                                  alpha=self.alpha_coords)
            q_hat_coords['coords'] = q_hat_coord
        q_hat.append(q_hat_coords)
        print("Calibration done. Q_hat for coordinates computed.")
        print("Q_hat coordinates:", q_hat_coords)
        self.mccp.q_hat = q_hat
        return


    '''
    MCCP Prediction for detection.
    '''
    def prediction(self, save_images: bool = False, 
                   path_to_images: str = '/visualizations') -> Dict[str, Any]:
        # Set to None some non-defined metrics.
        pred_set_cls = None
        top1_acc_cls = None
        top5_acc_cls = None
        empirical_coverage_cls = None
        mss = None
        
        inference_mode_val = self.inference_mode
        if self.inference_mode == "inference_withnoise":
            inference_mode_val = "tta"
        elif self.inference_mode == "tta_realtime":
            inference_mode_val = "inference"
        montecarlo_predictions, self.mccp.y_val, montecarlo_img_path, montecarlo_data = \
            self.mccp.get_dynamic_predictions(
                x_data=self.mccp.x_val, y_data=self.mccp.y_val, 
                inference_mode=inference_mode_val, tta_config=self.tta_config, 
                datapath_x=self.mccp.datapath_x_val, label_selection=self.label_selection,
                get_data = True)

        if self.data_format == "cxcywh":
            # convert cxcywh to xyxy for the predictions and labels
            montecarlo_predictions[:,-4:] = cxcywh_to_xyxy(montecarlo_predictions[:,-4:])
            if self.mccp.y_val is not None:
                self.mccp.y_val[:,-4:] = cxcywh_to_xyxy(self.mccp.y_val[:,-4:])
        elif self.data_format == "xywh":
            # convert xywh to xyxy for the predictions and labels
            montecarlo_predictions[:,-4:] = xywh_to_xyxy(montecarlo_predictions[:,-4:])
            if self.mccp.y_val is not None:
                self.mccp.y_val[:,-4:] = xywh_to_xyxy(self.mccp.y_val[:,-4:])
        elif self.data_format == "xyxy":
           pass           
        
        img_datapath_x = montecarlo_img_path
        prediction_coordinates = montecarlo_predictions[:,-4:] # predicted bounding box coordinates

        if self.conditioned_on in ["class", None]:
            x_coord_1 = montecarlo_predictions[:,[self.pred_cls_idx,-4]] # predicted class and coordinate
            x_coord_2 = montecarlo_predictions[:,[self.pred_cls_idx,-3]]
            x_coord_3 = montecarlo_predictions[:,[self.pred_cls_idx,-2]]
            x_coord_4 = montecarlo_predictions[:,[self.pred_cls_idx,-1]]
        elif self.conditioned_on == "boxsize":
            coords = montecarlo_predictions[:,-4:]
            box_areas = np.prod(coords[:, 2:4] - coords[:, 0:2], axis=1) # box size as (x2-x1)*(y2-y1)
            x_coord_1 = np.column_stack((box_areas, coords[:,0])) # box size and coordinate
            x_coord_2 = np.column_stack((box_areas, coords[:,1]))
            x_coord_3 = np.column_stack((box_areas, coords[:,2]))
            x_coord_4 = np.column_stack((box_areas, coords[:,3]))
        elif self.conditioned_on == "boxbin":
            coords = montecarlo_predictions[:,-4:]
            box_areas = np.prod(coords[:, 2:4] - coords[:, 0:2], axis=1) # box size as (x2-x1)*(y2-y1)
            x_coord_1 = np.column_stack((box_areas, coords[:,0])) # box size and coordinate
            x_coord_2 = np.column_stack((box_areas, coords[:,1]))
            x_coord_3 = np.column_stack((box_areas, coords[:,2]))
            x_coord_4 = np.column_stack((box_areas, coords[:,3]))
            
        y_true_boxes = None

        if self.mccp.y_val is not None:
            y_coord_1 = self.mccp.y_val[:,-4]
            y_coord_2 = self.mccp.y_val[:,-3]
            y_coord_3 = self.mccp.y_val[:,-2]
            y_coord_4 = self.mccp.y_val[:,-1]
            y_true_boxes = self.mccp.y_val[:,-4:]
        else:
            y_coord_1 = None
            y_coord_2 = None
            y_coord_3 = None
            y_coord_4 = None

        q_hat_coords = self.mccp.q_hat[0]

        q_hat_by_coord = {}
        if self.conditioned_on == "class":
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
            for (min_y, max_y), quantile in q_hat_coords.items():
                # sc_cp adds/subtracts these coordinate radii from the prediction.
                coords = quantile * self.sigma if self.use_sigma else quantile
                for coord_name, q_value in zip(['c1', 'c2', 'c3', 'c4'], coords):
                    if coord_name not in q_hat_by_coord:
                        q_hat_by_coord[coord_name] = {}
                    q_hat_by_coord[coord_name][(min_y, max_y)] = q_value
                    # q_hat_by_coord[coord_name][(min_y, max_y)] = 0.0001
        elif self.conditioned_on is None:
            for coord_name, q_value in zip(['c1', 'c2', 'c3', 'c4'], q_hat_coords['coords']):
                q_hat_by_coord[coord_name] = q_value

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
        # MPIW
        mpiw = self.compute_mean_prediction_interval_width(intervals_b1, intervals_b2, 
                                                           intervals_b3, intervals_b4)

        iou_l = self.compute_mean_iou(y_true_boxes=y_true_boxes, y_pred_boxes=l_bbox) if y_true_boxes is not None else None
        iou_s = self.compute_mean_iou(y_true_boxes=y_true_boxes, y_pred_boxes=s_bbox) if y_true_boxes is not None else None
        iou_p = self.compute_mean_iou(y_true_boxes=y_true_boxes, y_pred_boxes=prediction_coordinates) if y_true_boxes is not None else None

        # Mean IoU and number of samples for every box-size bin (same bin assignment as the prediction sets)
        if self.conditioned_on == "boxbin" and y_true_boxes is not None:
            bin_iou_df = self.compute_bin_iou(box_areas, q_hat_coords.keys(), y_true_boxes,
                                              {'iou_largest': l_bbox,
                                               'iou_smallest': s_bbox,
                                               'iou_predicted': prediction_coordinates})
            bin_iou_name = f"{self.mccp.out_det_filename}_bin_iou_{len(q_hat_coords)}bins"
            bin_iou_df.to_csv(bin_iou_name + ".csv", index=False)
            plot_save_bin_iou(bin_iou_df, filename=bin_iou_name + ".png", title="Prediction data")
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
                            #   'map_largest': map_l,
                            #   'map_smallest': map_s,
                            #   'map_predicted': map_p,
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
        
        if self.mccp.data_loader.dataset_type in ["obp", "autoload"]:
            # Create image paths for each data point using image numbers and filename mapping
            if self.mccp.y_val is not None:
                image_numbers = self.mccp.y_val[:, 0]  # First column contains image numbers
                base_path = '/home/data/images/'
                img_datapath_x = [f"{base_path}{self.mccp.data_loader.filename_mapping[int(num)]}" 
                                  for num in image_numbers]
                y_val = self.mccp.y_val[:, 1:]
            else:
                y_val = None
        elif self.mccp.data_loader.dataset_type in ["coco80", "coco90", "qdc", "qdc_drone"]:
            y_val = self.mccp.y_val
        else:
            raise ValueError("Dataset type need to define the index for the class label and the coordinates.")

        detection_outputs_saved = self.save_detection_outputs(self.mccp.out_det_filename + ".csv", 
                                                              self.mccp.results, 
                                                              y_val, 
                                                              img_datapath=img_datapath_x, 
                                                              save_data=True)

        # Visualize images with the predicted bounding boxes
        if save_images:
            path_to_images = '/home/alexiatoumpa/dev/Github/mccp_lib/visualizations/QDC_droneout_withpred' # Change this to your desired path
            # Check if the output directory exists, if not create it
            if not os.path.exists(path_to_images):
                os.makedirs(path_to_images)

            detection_outputs_saved["frame_num"] = (detection_outputs_saved["datapath_x"]
                                                    .str.extract(r"(?:_leaf_|DJI_)(\d+)_")
                                                    .fillna(0)
                                                    .astype(int)
                                                    )
            detection_outputs_saved = detection_outputs_saved.sort_values("frame_num")
            
            for img_path, group in detection_outputs_saved.groupby('datapath_x', sort=False):
                base_filename = os.path.basename(img_path)
                out_path = os.path.join(path_to_images, base_filename)
                draw_all_boxes_with_pred(img_path, group, out_path=out_path, data_format='xyxy', ious=[[], [], [], []], show=False, print_values=True, save=True)
                # draw_all_boxes(img_path, group, out_path=out_path,data_format='xyxy', ious = [[], [], []], show=False, print_values=True, save=True)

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


    # Evaluation metrics

    def compute_mae(self, y_true: Optional[np.ndarray], y_pred: np.ndarray) -> Optional[float]:
        if y_true is None:
            return None
        return mae(y_true, y_pred)
    

    def compute_interval_coverage(self, lower_preds: np.ndarray, upper_preds: np.ndarray, y_true: Optional[np.ndarray]) -> Optional[float]:
        if y_true is None:
            return None
        return ((y_true >= lower_preds) & (y_true <= upper_preds)).mean()
    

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
    

    def compute_ious(self, y_true_boxes: np.ndarray, y_pred_boxes: np.ndarray) -> np.ndarray:
        return np.array([compute_iou(true_box, pred_box, data_format='xyxy')
                         for true_box, pred_box in zip(y_true_boxes, y_pred_boxes)])


    def compute_mean_iou(self, y_true_boxes: Optional[np.ndarray] = None, y_pred_boxes: Optional[np.ndarray] = None) -> float:
        return np.mean(self.compute_ious(y_true_boxes, y_pred_boxes))


    def compute_bin_iou(self, box_areas: np.ndarray, bins: Any, y_true_boxes: np.ndarray,
                        pred_boxes: Dict[str, np.ndarray]) -> pd.DataFrame:
        """
        Mean IoU with the ground truth and number of samples per box-size bin.

        Samples are assigned to the first bin (min_area, max_area) containing their
        predicted box area, as in sc_cp. Samples falling in a gap between bins
        (no prediction set correction applied) are reported in a final 'unassigned' row.
        """
        bin_ious = {name: self.compute_ious(y_true_boxes, boxes) for name, boxes in pred_boxes.items()}
        assigned = np.full(len(box_areas), -1, dtype=int)
        sorted_bins = sorted(bins)
        for i, (min_area, max_area) in enumerate(sorted_bins):
            in_bin = (assigned == -1) & (box_areas >= min_area) & (box_areas <= max_area)
            assigned[in_bin] = i

        rows = []
        for i, bin_range in enumerate(sorted_bins + [None]):
            mask = assigned == i if bin_range is not None else assigned == -1
            row = {'bin': i + 1 if bin_range is not None else 'unassigned',
                   'min_area': bin_range[0] if bin_range is not None else None,
                   'max_area': bin_range[1] if bin_range is not None else None,
                   'n_samples': int(mask.sum())}
            for name, ious in bin_ious.items():
                row[name] = float(np.mean(ious[mask])) if mask.any() else None
            rows.append(row)
        return pd.DataFrame(rows)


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
