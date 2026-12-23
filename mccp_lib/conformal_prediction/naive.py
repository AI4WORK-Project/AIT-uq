import numpy as np
from typing import Union, List, Tuple, Optional, Any

# TODO
def naive_cp(x_test: np.ndarray, 
            y_test: np.ndarray, 
            predictions: np.ndarray) -> float:

    # calibration
    n = 2500
    alpha = 0.05
    y_test_new = np.array([np.argmax(y, axis=None, out=None) for y in y_test])

    idx = np.array([1] * n + [0] * (predictions.shape[0] - n)) > 0
    np.random.shuffle(idx)
    cal_softmax, val_softmax = predictions[idx, :], predictions[~idx, :]
    cal_labels, val_labels = y_test_new[idx], y_test_new[~idx]

    cal_scores = 1 - cal_softmax[np.arange(n), cal_labels]

    q_level = np.ceil((n + 1) * (1 - alpha)) / n
    q_hat = np.quantile(cal_scores, q_level, method="higher")
    pred_sets = val_softmax >= (1 - q_hat)

    # predictions
    acc = 0
    for idx in range(len(val_softmax)):
      softmax = val_softmax[idx]
      preds = softmax > 1 - q_hat
      label_set = np.where(preds)[0]
      true_label = np.where(val_labels[idx])[0]

      if true_label in label_set:
        acc += 1

    test_accuracy = acc / len(x_test)
    test_error = 1 - test_accuracy
    # test_errors.append(test_error)
    # print("Test error: {:2f}, +/-{:2f}".format(np.mean(test_errors), 
    #                                            np.std(test_errors)))
    # return test_errors
    return test_error