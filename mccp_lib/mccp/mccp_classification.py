from mccp_lib.conformal_prediction.raps import raps_calibration
from mccp_lib.conformal_prediction.raps import raps_cp

import numpy as np
from typing import Any, Dict


class MCCPClassification():

    def __init__(self, mccp_instance: Any) -> None:
        
        self.mccp = mccp_instance

    '''
    Calibration for classification (RAPS).
    ''' 
    def calibration(self) -> None:

        montecarlo_predictions_cal = self.mccp.get_mc_predictions() # TODO: FIX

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

        montecarlo_predictions = self.mccp.get_mc_predictions() # TODO: FIX

        pred_set, label_set, error = raps_cp(self.mccp.q_hat, montecarlo_predictions, self.mccp.reg_vec,
                                                disallow_zero_sets=self.mccp.disallow_zero_sets,
                                                rand=self.mccp.rand, y_test=self.mccp.y_val)

        self.mccp.results = {'pred_set': pred_set,
                             'label_set': label_set,
                             'error': error,
                             }
        return self.mccp.results