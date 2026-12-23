import mccp_lib.utils as utils

import numpy as np
import tqdm
from sklearn.metrics import accuracy_score, top_k_accuracy_score
from typing import Union, List, Tuple, Optional, Any, Dict


class Evaluation():
    """
    MCCP Evaluation class.
    """
    def __init__(self, mccp_instance: Any) -> None:
        self.mccp = mccp_instance
        self.x_data = None
        self.y_data = None
        self.model = None
        return

    
    def data_selection(self) -> None:
        """
        Data selection for evaluation.
        """
        if self.mccp.run_predictive_model_separately:
            # the data have been formed into batches
            batch_data= []
            for batch in self.mccp.x_val:
                data_ = utils.proc_data.groundtruth_selection(batch, selection_method=self.mccp.gt_selection_method)
                batch_data.append(data_)
            batch_data = np.asarray(batch_data)
            x_data = np.vstack(batch_data)
            self.x_data = x_data
        else:
            self.x_data = self.mccp.x_val
        self.y_data = self.mccp.y_val
        return
    
    def load_predictive_model(self) -> None:
        self.model = self.mccp.pred_model
        return
    

    def baseline_evaluation(self) -> Optional[Dict[str, float]]:
        "Perform evaluation of the baseline predictive model based on the selected task."
        self.load_predictive_model()
        if self.mccp.mode == "det":
            return self.baseline_detection_evaluation()
        elif self.mccp.mode == "reg":
            return self.baseline_regression_evaluation()
        elif self.mccp.mode == "class":
            return self.baseline_classification_evaluation()
        else:
            raise NotImplementedError("Baseline evaluation not implemented for this task.")
    

    def baseline_detection_evaluation(self) -> Optional[Dict[str, float]]:
        """
        Baseline detection evaluation without uncertainty estimation.
        """
        print("Running baseline detection evaluation...")
        self.data_selection()

        # Run predictive model on x_data.
        preds, labels = [], []
        yi = -1
        for data in tqdm.tqdm(self.x_data):
            yi += 1 # index for self.y_data
            predictions = self.model.prediction(data)
            # If no predictions go to next data point
            if predictions.size == 0:
                continue
            # if predictions == []:
            #     continue
            # predictions = [np.asarray(pa) for pa in predictions]
            # predictions = [np.expand_dims(p, axis=0) for p in predictions]
            pred_, lab_, ind_ = utils.proc_data.align_x_y(predictions, self.y_data[yi], 
                                                          data_format=self.mccp.data_loader.data_format, 
                                                          dataset_type=self.mccp.data_loader.dataset_type)
            if (pred_.size > 0) and (lab_.size > 0):
                preds.append(pred_)
                labels.append(lab_)
        preds = np.concatenate(preds, axis=0)
        labels = np.concatenate(labels, axis=0)

        # x_cls = self.x_data[:,1] # for the class labels
        # x_coord = self.x_data[:,2:6] # for the bounding box coordinates
        # y_cls = self.y_data[:,1]
        # y_coord = self.y_data[:,2:]
        x_cls = preds[:,0] # for the class labels
        x_softmax = preds[:,2:-4] # for the softmax scores
        x_coord = preds[:, -4:] # for the bounding box coordinates
        y_cls = labels[:,0]
        y_coord = labels[:, 1:5]

        acc_ = accuracy_score(y_cls, x_cls, normalize=True)
        top5_acc_ = top_k_accuracy_score(y_cls, x_softmax, k=5, labels=np.arange(np.max(y_cls)+1))
        iou_ = []
        iou_function = lambda pred, true: utils.proc_data.compute_iou(pred, true, self.mccp.data_loader.data_format)
        for pred_i, true_i in zip(x_coord, y_coord):
            iou_.append(iou_function(pred_i, true_i))
        iou_mean_ = np.mean(iou_)
        iou_std_ = np.std(iou_)
        results = {'cls_accuracy': acc_,
                   'top5_cls_accuracy': top5_acc_,
                   'bbox_iou_mean': iou_mean_,
                   'bbox_iou_std': iou_std_,
                   }
        print("Baseline detection evaluation results:")
        print(results)
        return results

        # x_cls = self.x_data[:,1] # for the class labels
        # x_coord = self.x_data[:,2:6] # for the bounding box coordinates
        # try:
        #     y_cls = self.y_data[:,1]
        #     y_coord = self.y_data[:,2:]
        #     acc_ = accuracy_score(y_cls, x_cls, normalize=True)
        #     iou_ = []
        #     for row_pred, row_true in zip(x_coord, y_coord):
        #         iou_.append(utils.proc_yolo_data.compute_iou(row_pred, row_true))
        #     iou_mean_ = np.mean(iou_)
        #     iou_std_ = np.std(iou_)
        #     results = {'cls_accuracy': acc_,
        #                'bbox_iou_mean': iou_mean_,
        #                'bbox_iou_std': iou_std_,
        #                }
        #     return results
        # except IndexError:
        #     return None


    def baseline_regression_evaluation(self) -> None:
        # TODO: implement regression baseline evaluation
        return
    
    
    def baseline_classification_evaluation(self) -> None:
        # TODO: implement classification baseline evaluation
        return
        

    """
    MCCP Evaluation for bounding box IoU. Considering the largest and smallest 
    predicted boxes.
    """
    def bbox_iou(self, mccp_results: Dict[str, Any]) -> Dict[str, float]:
        y_coord = self.y_data[:,2:]
        iou_big = []
        iou_small = []
        for i,bbox_true in enumerate(y_coord):
            bbox_largest = mccp_results['bbox_largest'][i]
            bbox_smallest = mccp_results['bbox_smallest'][i]
            # print(bbox_largest, bbox_smallest, bbox_true)
            iou_big.append(utils.proc_data.compute_iou(bbox_largest, bbox_true, data_format=self.mccp.data_loader.data_format))
            iou_small.append(utils.proc_data.compute_iou(bbox_smallest, bbox_true, data_format=self.mccp.data_loader.data_format))
            # print(iou_big[-1], iou_small[-1])
        iou_big_mean_ = np.mean(iou_big)
        iou_big_std_ = np.std(iou_big)
        iou_small_mean_ = np.mean(iou_small)
        iou_small_std_ = np.std(iou_small)

        return {'iou_big_mean': iou_big_mean_, 'iou_big_std': iou_big_std_,
                'iou_small_mean': iou_small_mean_, 'iou_small_std': iou_small_std_,
                }