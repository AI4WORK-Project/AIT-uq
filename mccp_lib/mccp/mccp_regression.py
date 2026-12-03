from mccp_lib.conformal_prediction.cqr import cqr_calibration
from mccp_lib.conformal_prediction.cqr import cqr_cp

from typing import Any, Dict


class MCCPRegression():

    def __init__(self, mccp_instance: Any) -> None:
        
        self.mccp = mccp_instance


    '''
    MCCP Calibration for regression.
    '''
    def calibration(self) -> None:
        montecarlo_predictions_cal, _, _, _ = self.mccp.get_dynamic_predictions(
            self.mccp.x_cal, inference_mode=self.mccp.inference_mode)

        # define upper and lower bounds
        x_cal_upper = montecarlo_predictions_cal[:,1]
        x_cal_lower = montecarlo_predictions_cal[:,0]

        # Run CQR calibration
        self.mccp.q_hat = cqr_calibration(x_cal_upper, x_cal_lower, self.mccp.y_cal, 
                                          n=self.mccp.n_samples, alpha=self.mccp.alpha)
        return
    

    '''
    MCCP Prediction for regression.
    '''
    def prediction(self) -> Dict[str, Any]:

        montecarlo_predictions, _, _, _ = self.mccp.get_dynamic_predictions(
            self.mccp.x_val, inference_mode=self.mccp.inference_mode)

        x_upper = montecarlo_predictions[:,1]
        x_lower = montecarlo_predictions[:,0]
        
        pred_set, upper_pred, lower_pred, intervals, full_mae, \
            empirical_coverage_uncalibrated, empirical_coverage = cqr_cp(x_upper, 
                                                                         x_lower, 
                                                                         self.mccp.q_hat, 
                                                                         y_test=self.mccp.y_val,
                                                                         )
        
        self.mccp.results =  {'pred_set': pred_set, 
                              'upper_pred': upper_pred, 
                              'lower_pred':lower_pred, 
                              'intervals': intervals,
                              'full_mae': full_mae, 
                              'empirical_coverage_uncalibrated': empirical_coverage_uncalibrated,
                              'empirical_coverage': empirical_coverage,
                              }

        return self.mccp.results
