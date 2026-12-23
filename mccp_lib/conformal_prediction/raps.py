import numpy as np
from typing import Union, List, Tuple, Optional, Any, Dict


'''
RAPS calibration.
'''
def raps_calibration(cal_softmax: np.ndarray, 
                    cal_labels: np.ndarray, 
                    reg_vec: np.ndarray, 
                    n: int = 2500, 
                    alpha: float = 0.05) -> float:
    # convert calibration labels from softmax representation to the label
    # cal_labels = np.array([np.argmax(y, axis=None, out=None) for y in y_cal])
    # Sorting the values in cal_softmax from high to low and get the corresponding 
    # indices for each sample.
    cal_pi = cal_softmax.argsort(1)[:,::-1]
    # Get the sorted softmax values according to the sorted indices for each 
    # sample.
    cal_srt = np.take_along_axis(cal_softmax, cal_pi, axis=1)
    # Regularize the values by adding the RAPS penalty term in the lower ranked 
    # classes.
    cal_srt_reg = cal_srt + reg_vec
    # Find where each true label appears in the sorted index list -> finding the 
    # rank of the true label in the sorted list.
    cal_L = np.where(cal_pi == cal_labels[:, None])[1]
    # Get the calibrated scores of the correctly predicted -> extract cumulative 
    # sums of the regularized sorted softmax values at the rank of the true label 
    # for each sample, and subtract a random fraction of the regularized softmax 
    # value at that rank.
    cal_scores = cal_srt_reg.cumsum(axis=1)[np.arange(n), cal_L] - \
        np.random.rand(n) * cal_srt_reg[np.arange(n), cal_L]
    
    q_level = np.ceil((n + 1) * (1 - alpha)) / n
    q_hat = np.quantile(cal_scores, q_level, method="higher")

    return q_hat


# def raps_calibration_classwise(cal_softmax: np.ndarray, 
#                               cal_labels: np.ndarray, 
#                               reg_vec: np.ndarray, 
#                               alpha: List[float] = [0.05, 0.05]) -> Dict[int, Optional[float]]:
#     Q_hat = {}
#     unique_labels = np.unique(cal_labels)
#     cal_softmax_by_class = {
#         c: cal_softmax[cal_labels == c] 
#         for c in unique_labels
#         }
#     n_samples_by_class = {
#         c: len(cal_softmax_by_class[c]) 
#         for c in unique_labels
#         }
#     for c in unique_labels:
#         cal_softmax_classwise = cal_softmax_by_class[c]
#         n_samples = n_samples_by_class[c]
#         # Sorting the values in cal_softmax from high to low and get the corresponding 
#         # indices for each sample.
#         cal_pi = cal_softmax_classwise.argsort(1)[:,::-1]
#         # Get the sorted softmax values according to the sorted indices for each 
#         # sample.
#         cal_srt = np.take_along_axis(cal_softmax_classwise, cal_pi, axis=1)
#         # Regularize the values by adding the RAPS penalty term in the lower ranked 
#         # classes.
#         cal_srt_reg = cal_srt + reg_vec
#         # Find where each true label appears in the sorted index list -> finding the 
#         # rank of the true label in the sorted list.
#         cal_L = np.where(cal_pi == c)[1]
#         # Get the calibrated scores of the correctly predicted -> extract cumulative 
#         # sums of the regularized sorted softmax values at the rank of the true label 
#         # for each sample, and subtract a random fraction of the regularized softmax 
#         # value at that rank.
#         cal_scores = cal_srt_reg.cumsum(axis=1)[np.arange(n_samples), cal_L] - \
#             np.random.rand(n_samples) * cal_srt_reg[np.arange(n_samples), cal_L]
#         q_level = np.ceil((n_samples + 1) * (1 - alpha[int(c)])) / n_samples
#         if q_level > 1.0: # if not enough samples for this class in calibration
#             Q_hat[c] = None
#             continue
#         Q_hat[c] = np.quantile(cal_scores, q_level, method="higher")
#     return Q_hat


'''
RAPS prediction.
'''
# def raps_cp(q_hat, test_softmax, reg_vec, disallow_zero_sets=False, rand=False, 
#             y_test=None):
    
#     if y_test is not None:
#         acc = 0
    
#     pred_set = []
#     label_set = []

#     for idx in range(len(test_softmax)):
#         softmax = test_softmax[idx]
#         _pi = np.argsort(softmax)[::-1]
#         _srt = np.take_along_axis(softmax, _pi, axis=0)
#         _srt_reg = _srt + reg_vec.squeeze()
#         _srt_reg_cumsum = _srt_reg.cumsum()
#         _ind = (_srt_reg_cumsum - np.random.rand() * _srt_reg) <= q_hat if rand \
#           else _srt_reg_cumsum - _srt_reg <= q_hat
#         if disallow_zero_sets: _ind[0] = True
#         pred = np.take_along_axis(_ind, _pi.argsort(), axis=0)
#         label = np.where(pred)[0]
#         pred_set.append(pred) # TODO: optimize using numpy
#         label_set.append(label) # TODO: optimize using numpy
#         if y_test is not None:
#             # for one-hot encoded labels
#             # true_label = np.where(y_test[idx])[0]
#             # for integer labels
#             true_label = y_test[idx]

#             if true_label in label:
#                 acc += 1
#     if y_test is not None:
#         # accuracy = acc / len(x_test) # x_test=x_val+x_val
#         accuracy = acc / len(test_softmax)
#         error = 1 - accuracy
#         return pred_set, label_set, error
#     return pred_set, label_set, None

def raps_cp(q_hat: float, 
           test_softmax: np.ndarray, 
           reg_vec: np.ndarray, 
           disallow_zero_sets: bool = False, 
           rand: bool = False, 
           y_test: Optional[np.ndarray] = None) -> Tuple[List[List[int]], np.ndarray, List[List[float]]]:
    pred_set = []
    label_set = []

    for idx in range(len(test_softmax)):
        softmax = test_softmax[idx]
        _pi = np.argsort(softmax)[::-1]
        _srt = np.take_along_axis(softmax, _pi, axis=0)
        _srt_reg = _srt + reg_vec.squeeze()
        _srt_reg_cumsum = _srt_reg.cumsum()
        _ind = (_srt_reg_cumsum - np.random.rand() * _srt_reg) <= q_hat if rand \
          else _srt_reg_cumsum - _srt_reg <= q_hat
        if disallow_zero_sets: _ind[0] = True
        pred = np.take_along_axis(_ind, _pi.argsort(), axis=0)
        label = np.where(pred)[0]
        pred_set.append(pred) # TODO: optimize using numpy
        label_set.append(label) # TODO: optimize using numpy

    return pred_set, label_set


# def raps_cp_classwise(q_hat: Dict[int, Optional[float]], 
#                      test_softmax: np.ndarray, 
#                      reg_vec: np.ndarray, 
#                      disallow_zero_sets: bool = False, 
#                      rand: bool = False) -> Tuple[List[List[int]], np.ndarray]:
#     pred_set = []
#     label_set = []
#     for idx in range(len(test_softmax)):
#         softmax = test_softmax[idx]
#         _pi = np.argsort(softmax)[::-1]
#         _srt = np.take_along_axis(softmax, _pi, axis=0)
#         _srt_reg = _srt + reg_vec.squeeze()
#         _srt_reg_cumsum = _srt_reg.cumsum()
#         _ind = (_srt_reg_cumsum - np.random.rand() * _srt_reg) <= q_hat if rand \
#           else _srt_reg_cumsum - _srt_reg <= q_hat
#         if disallow_zero_sets: _ind[0] = True
#         pred = np.take_along_axis(_ind, _pi.argsort(), axis=0)
#         label = np.where(pred)[0]
#         pred_set.append(pred) # TODO: optimize using numpy
#         label_set.append(label) # TODO: optimize using numpy
#     return pred_set, label_set
    