from mccp_lib.conformal_prediction.raps import raps_calibration
from mccp_lib.conformal_prediction.raps import raps_cp

import numpy as np
from typing import Union, List, Tuple, Optional, Any, Dict


class MCCPClassification():

    def __init__(self, mccp_instance: Any) -> None:
        
        self.mccp = mccp_instance

    '''
    Calibration for classification (RAPS).
    ''' 
    def calibration(self) -> None:

        # montecarlo_predictions_cal = self.mccp.get_mc_predictions() # TODO: FIX

        montecarlo_predictions_cal, self.mccp.y_cal, _, _ = \
            self.mccp.get_dynamic_predictions(x_data=self.mccp.x_cal, 
                                              y_data=self.mccp.y_cal, 
                                              get_data = False)

        self.mccp.reg_vec = np.array(self.mccp.k_reg * [0,] + (montecarlo_predictions_cal.shape[1] - \
                                                               self.mccp.k_reg) * [self.mccp.lam_reg,])[None,:]
        # Run RAPS calibration
        self.mccp.q_hat = raps_calibration(montecarlo_predictions_cal, self.mccp.y_cal, self.mccp.reg_vec,
                                           n=self.mccp.n_samples, alpha=self.mccp.alpha)
        return
    

    '''
    MCCP Prediction for classification.
    '''
    def prediction(self) -> Dict[str, Any]:

        # montecarlo_predictions = self.mccp.get_mc_predictions() # TODO: FIX

        montecarlo_predictions, self.mccp.y_val, _, _ = \
                    self.mccp.get_dynamic_predictions(x_data=self.mccp.x_val, 
                                                      y_data=self.mccp.y_val, 
                                                      get_data = False)

        pred_set, label_set = raps_cp(self.mccp.q_hat, 
                                      montecarlo_predictions, 
                                      self.mccp.reg_vec,
                                      disallow_zero_sets=self.mccp.disallow_zero_sets,
                                      rand=self.mccp.rand, 
                                      y_test=self.mccp.y_val)

        # Label Coverage
        empirical_coverage_cls = self.compute_label_coverage(pred_set, self.mccp.y_val)
        # Top-1 Accuracy
        # top1_acc_cls = self.compute_top1_accuracy(self.mccp.y_val, pred_set, y_pred_probs = pred_probs_cls)
        # Top-5 Accuracy
        # top5_acc_cls = self.compute_top5_accuracy(self.mccp.y_val, pred_set, y_pred_probs = pred_probs_cls)
        # MSS
        mss = self.compute_mean_set_size(pred_set)
        
        self.mccp.results =  {'cls_pred_set': pred_set,
                            #   'top1_accuracy': top1_acc_cls,
                            #   'top5_accuracy': top5_acc_cls,
                              'cls_empirical_coverage': empirical_coverage_cls,
                              'mss': mss}
        return self.mccp.results


    def compute_label_coverage(self, pred_set: List[List[Any]], y_true: Optional[np.ndarray]) -> Optional[float]:
        if y_true is None:
            return None
        return np.mean([y in S for y, S in zip(y_true, pred_set)])
        
        
    def compute_mean_set_size(self, pred_set: List[List[Any]]) -> float:
        return np.mean([len(S) for S in pred_set])


    # def compute_top1_accuracy(self, y_true: np.ndarray, y_pred: List[List[Any]], y_pred_probs: Optional[np.ndarray] = None) -> float:
    #     if y_true is None:
    #         return None
    #     correct = 0
    #     for true, pred, prob in zip(y_true, y_pred, y_pred_probs):
    #         max_prob = np.max(prob)
    #         idx_max_prob = np.where(prob == max_prob)[0].tolist()
    #         find_pred = [pred[i] for i in idx_max_prob]
    #         if true in find_pred: # if true label is among the predicted labels with the highest probability
    #                 correct += 1
    #     return correct / len(y_true)
        
    
    # def compute_top5_accuracy(self, y_true: np.ndarray, y_pred: List[List[Any]], y_pred_probs: Optional[np.ndarray] = None) -> float:
    #     if y_true is None:
    #         return None
    #     correct = 0
    #     for true, pred, prob in zip(y_true, y_pred, y_pred_probs):
    #         top5_preds = np.argsort(prob)[-5:]  # last 5 = top 5
    #         find_pred = [pred[i] for i in top5_preds]
    #         # if true in pred[:5]:
    #         if true in find_pred: # if true label is among the predicted labels with the top 5 probabilities
    #             correct += 1
    #     return correct / len(y_true)