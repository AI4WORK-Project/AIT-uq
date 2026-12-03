import numpy as np
import tqdm
from typing import Union, List, Tuple, Optional, Any

# Standard Conformal
'''
SC calibration.
'''
def sc_calibration_additive(cal_data: np.ndarray, 
                           cal_labels: np.ndarray, 
                           n: int = 10, 
                           alpha: float = 0.1) -> Optional[np.ndarray]:
    cal_scores = np.abs(cal_data-cal_labels)

    q_level = np.ceil((n + 1) * (1 - alpha)) / n
    if q_level > 1.0: # if not enough samples in calibration
        # return None
        q_level = 1.0
    q_hat = np.quantile(cal_scores, q_level, method="higher", axis=0)

    return q_hat


'''
SC prediction.
'''
def sc_cp(x_test: np.ndarray, 
          q_hat: np.ndarray, 
          conditioned_on: Optional[str] = None, 
          condition_thresholds: List[float] = [0.01, 0.09]) -> Tuple[np.ndarray, np.ndarray]:
    predicted_cond = x_test[:,0]
    predicted_coord = x_test[:,1]
    # q_hat_selected = np.asarray(q_hat)[predicted_cond.astype(int)]

    if  conditioned_on == "class":
        q_hat_selected = []
        for c in predicted_cond.astype(int):
            try:
                q_hat_selected.append(q_hat[int(c)])
            except (IndexError, KeyError, TypeError):
                q_hat_selected.append(0.0)
        q_hat_selected = np.array(q_hat_selected)
    elif conditioned_on == "boxsize":
        small_thr = condition_thresholds[0]
        medium_thr = condition_thresholds[1]
        q_hat_selected = []
        for c in predicted_cond:
            if c < small_thr:
                q_hat_selected.append(q_hat['small'])
            elif c < medium_thr:
                q_hat_selected.append(q_hat['medium'])
            else:
                q_hat_selected.append(q_hat['large'])
        q_hat_selected = np.array(q_hat_selected)
    elif conditioned_on == "boxbin":
        q_hat_selected = []
        for c in predicted_cond:
            found_bin = False
            for (min_y, max_y), q_val in q_hat.items():
                if min_y <= c <= max_y:
                    q_hat_selected.append(q_val)
                    found_bin = True
                    break
            if not found_bin:
                # This may occur if the defined bins have arithmetic gaps between them.
                # raise ValueError(f"No bin found for value {c}")
                q_hat_selected.append(0.0)
        q_hat_selected = np.array(q_hat_selected)
    elif conditioned_on is None:
        q_hat_selected = q_hat
    
    prediction_sets = [predicted_coord - q_hat_selected, predicted_coord + q_hat_selected]

    lower_preds = []
    upper_preds = []
    # predictions
    for idx in tqdm.tqdm(range(len(x_test))):
        lower_pred = prediction_sets[0][idx]
        upper_pred = prediction_sets[1][idx]
        
        lower_preds.append(lower_pred)
        upper_preds.append(upper_pred)

    intervals = [x - y for x, y in zip(upper_preds, lower_preds)]

    return prediction_sets, upper_preds, lower_preds, intervals
