import numpy as np
from typing import Union, List, Tuple, Optional, Any, Dict


def normalize_probabilities(probabilities: np.ndarray) -> np.ndarray:
    """
    Normalize the probabilities to ensure they sum to 1 for each sample.

    Parameters:
    probabilities (np.ndarray): An array of shape (n_samples, n_classes) containing the predicted probabilities.

    Returns:
    np.ndarray: Normalized probabilities of the same shape as the input.
    """
    if probabilities.ndim != 2:
        raise ValueError("Input probabilities must be a 2D array of shape (n_samples, n_classes).")

    row_sums = np.sum(probabilities, axis=1, keepdims=True)
    
    # Avoid division by zero
    row_sums[row_sums == 0] = 1.0

    normalized_probabilities = probabilities / row_sums
    return normalized_probabilities


def normalize_scores_to_unit_interval(scores: np.ndarray) -> np.ndarray:
    """
    Normalize scores to the [0, 1] range using row-wise min-max normalization.

    Constant rows (max == min) are mapped to 0.
    """
    if scores.ndim != 2:
        raise ValueError("scores must be a 2D array of shape (n_samples, n_classes).")

    min_vals = np.min(scores, axis=1, keepdims=True)
    max_vals = np.max(scores, axis=1, keepdims=True)
    denom = max_vals - min_vals

    return np.where(denom > 0, (scores - min_vals) / denom, 0.0)


# def compute_grouped_mean_probabilities(mean_probabilities: np.ndarray,
#                                        all_probabilities: np.ndarray,
#                                        mapping_array: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
#     """
#     Reconstruct batch-wise mean probabilities from expanded Monte Carlo rows.

#     Parameters:
#     mean_probabilities (np.ndarray): Mean probabilities of shape (n_batches, n_classes).
#     all_probabilities (np.ndarray): Expanded probabilities of shape (n_rows, n_classes).
#     mapping_array (np.ndarray): 1D batch index for each row in all_probabilities.

#     Returns:
#     Tuple[np.ndarray, np.ndarray]: The reconstructed batch-wise means and the per-batch counts.
#     """
#     mapping_array = np.asarray(mapping_array)
#     grouped_sum = np.zeros_like(mean_probabilities)
#     grouped_counts = np.zeros(mean_probabilities.shape[0], dtype=np.int64)

#     np.add.at(grouped_sum, mapping_array, all_probabilities)
#     np.add.at(grouped_counts, mapping_array, 1)

#     grouped_mean = np.zeros_like(mean_probabilities)
#     non_empty_batches = grouped_counts > 0
#     grouped_mean[non_empty_batches] = grouped_sum[non_empty_batches] / grouped_counts[non_empty_batches, None]

#     return grouped_mean, grouped_counts


# def validate_grouped_mean_probabilities(mean_probabilities: np.ndarray,
#                                         all_probabilities: np.ndarray,
#                                         mapping_array: np.ndarray,
#                                         atol: float = 1e-6) -> None:
#     """
#     Check whether the batch-wise mean of all_probabilities matches mean_probabilities.

#     Raises:
#         ValueError: If the reconstructed batch-wise means differ from mean_probabilities.
#     """
#     grouped_mean, grouped_counts = compute_grouped_mean_probabilities(
#         mean_probabilities,
#         all_probabilities,
#         mapping_array,
#     )

#     if np.any(grouped_counts == 0):
#         missing_batches = np.where(grouped_counts == 0)[0].tolist()
#         raise ValueError(f"mapping_array does not contain any rows for batches: {missing_batches}")

#     if not np.allclose(grouped_mean, mean_probabilities, atol=atol):
#         max_abs_diff = float(np.max(np.abs(grouped_mean - mean_probabilities)))
#         raise ValueError(
#             "Batch-wise mean of all_probabilities does not match mean_probabilities. "
#             f"Max absolute difference: {max_abs_diff:.6g}"
#         )


def compute_probability_scores(probabilities: np.ndarray) -> np.ndarray:
    row_sums = np.sum(probabilities, axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-6):
        # In this case, the input is not normalized probabilities.
        # raise ValueError("Each row must sum to 1.0 because the input is expected to be softmax probabilities.")
        probabilities = normalize_probabilities(probabilities)
    return 1 - probabilities


def compute_entropy_1_vs_all_scores(probabilities: np.ndarray) -> np.ndarray:
    """
    Compute a 1-vs-all information score for each class in each sample.

    Parameters:
    probabilities (np.ndarray): Softmax probabilities of shape
        (n_samples, n_classes).

    Returns:
    np.ndarray: An array with the same shape as the input where each
    probability p_c is replaced by the binary entropy of [p_c, sum(other
    classes)].
    """

    rest_probabilities = 1.0 - probabilities
    eps = np.finfo(probabilities.dtype if np.issubdtype(probabilities.dtype, np.floating) else np.float64).eps

    probs_clipped = np.clip(probabilities, eps, 1.0 - eps)
    rest_clipped = np.clip(rest_probabilities, eps, 1.0 - eps)

    entropy_scores = -(probs_clipped * np.log(probs_clipped) + \
                       rest_clipped * np.log(rest_clipped))
    
    return entropy_scores


def compute_kld_1_vs_all_scores(mean_probabilities: np.ndarray,
                                all_probabilities: np.ndarray,
                                mapping_array: np.ndarray) -> np.ndarray:
    """
    Compute a 1-vs-all information score for each class in each sample.

    Parameters:
    mean_probabilities (np.ndarray): Mean probabilities of shape (n_samples, n_classes).
    all_probabilities (np.ndarray): Softmax probabilities of shape (n_samples, n_classes).
    mapping_array (np.ndarray): 1D batch-index mapping from all_probabilities rows
        to mean_probabilities rows.

    Returns:
    np.ndarray: An array with the same shape as the input where each
    probability p_c is replaced by the binary Kullback-Leibler divergence of [p_c, sum(other
    classes)].
    """

    # Expand mean probabilities from (n_batches, n_classes) to
    # (n_samples, n_classes) so they align with all_probabilities.
    mapped_mean_probabilities = mean_probabilities[mapping_array]

    rest_probabilities = 1.0 - all_probabilities
    eps = np.finfo(all_probabilities.dtype if np.issubdtype(all_probabilities.dtype, np.floating) else np.float64).eps

    probs_clipped = np.clip(all_probabilities, eps, 1.0 - eps)
    rest_clipped = np.clip(rest_probabilities, eps, 1.0 - eps)

    rest_mapped_mean_probabilities = 1.0 - mapped_mean_probabilities
    eps = np.finfo(mapped_mean_probabilities.dtype if np.issubdtype(mapped_mean_probabilities.dtype, np.floating) else np.float64).eps

    mapped_mean_probabilities_clipped = np.clip(mapped_mean_probabilities, eps, 1.0 - eps)
    rest_mapped_mean_probabilities_clipped = np.clip(rest_mapped_mean_probabilities, eps, 1.0 - eps)

    kld_scores = probs_clipped * np.log(probs_clipped / mapped_mean_probabilities_clipped) + \
        rest_clipped * np.log(rest_clipped / rest_mapped_mean_probabilities_clipped)

    return kld_scores


def compute_scores(mean_probabilities: np.ndarray, all_probabilities: np.ndarray = None, 
                   mapping_array: np.ndarray = None, lambda_: float = 0.1, 
                   score_fn: str = "probability") -> np.ndarray:
    
    if mean_probabilities.ndim != 2:
        raise ValueError("Input probabilities must be a 2D array of shape (n_samples, n_classes).")

    if np.any(mean_probabilities < 0) or np.any(mean_probabilities > 1):
        # In this case, the input is logits/scores, not probabilities. Raise an error.
        raise ValueError("Input probabilities must contain values in [0, 1].")

    row_sums = np.sum(mean_probabilities, axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-6):
        # In this case, the input is not normalized probabilities.
        # raise ValueError("Each row must sum to 1.0 because the input is expected to be softmax probabilities.")
        mean_probabilities = normalize_probabilities(mean_probabilities)

    if all_probabilities is not None:
        if mean_probabilities.shape[1] != all_probabilities.shape[1]:
            raise ValueError("mean_probabilities and all_probabilities must have the same number of classes.")
    
        if all_probabilities.ndim != 2:
            raise ValueError("Input probabilities must be a 2D array of shape (n_samples, n_classes).")
        
        if np.any(all_probabilities < 0) or np.any(all_probabilities > 1):
            # In this case, the input is logits/scores, not probabilities. Raise an error.
            raise ValueError("Input probabilities must contain values in [0, 1].")

        row_sums = np.sum(all_probabilities, axis=1)
        if not np.allclose(row_sums, 1.0, atol=1e-6):
            # In this case, the input is not normalized probabilities.
            # raise ValueError("Each row must sum to 1.0 because the input is expected to be softmax probabilities.")
            all_probabilities = normalize_probabilities(all_probabilities)

    if mapping_array is not None:
        mapping_array = np.asarray(mapping_array)

        if mapping_array.ndim != 1:
            raise ValueError("mapping_array must be a 1D array of batch indices.")
        if all_probabilities is not None and all_probabilities.shape[0] != mapping_array.shape[0]:
            raise ValueError("mapping_array length must match number of rows in all_probabilities.")
        if np.any(mapping_array < 0):
            raise ValueError("mapping_array contains negative batch indices.")
        if all_probabilities is not None and all_probabilities.shape[0] != mapping_array.shape[0]:
            raise ValueError("mapping_array length must match number of rows in all_probabilities.")
        
        n_batches = mean_probabilities.shape[0]
        if mapping_array.size > 0 and np.max(mapping_array) >= n_batches:
            raise ValueError("mapping_array contains a batch index outside the range of mean probabilities.")

        # if all_probabilities is not None:
        #     validate_grouped_mean_probabilities(mean_probabilities, all_probabilities, mapping_array)


    if score_fn == "probability":
        return compute_probability_scores(mean_probabilities)
    
    if score_fn in ["entropy", "newentropy"]:
        if all_probabilities is None or mapping_array is None:
            raise ValueError("For score_fn='entropy', all_probabilities and mapping_array are required.")

        mean_entropy_scores = compute_entropy_1_vs_all_scores(mean_probabilities)
        
        all_entropy_scores = compute_entropy_1_vs_all_scores(all_probabilities)

        # Compute (1/T) * sum(entropy scores) per batch, then add to mean-value entropy scores.

        # Compute sum_t(H_t) and T for each sample.
        grouped_entropy_sum = np.zeros_like(mean_entropy_scores) # sum(entropy scores)
        grouped_counts = np.zeros(n_batches, dtype=np.int64) # T
        for row_idx, batch_idx in enumerate(mapping_array):
            grouped_entropy_sum[batch_idx] += all_entropy_scores[row_idx]
            grouped_counts[batch_idx] += 1

        # Compute E[H] = (1/T) * sum_t(H_t) per sample.
        grouped_entropy_mean = np.zeros_like(mean_entropy_scores)
        non_empty_batches = grouped_counts > 0
        grouped_entropy_mean[non_empty_batches] = (
            grouped_entropy_sum[non_empty_batches] / grouped_counts[non_empty_batches, None]
        )
        
        mi_scores = mean_entropy_scores - grouped_entropy_mean

        mi_scores = np.maximum(mi_scores, 0.0)

        prob_scores = compute_probability_scores(mean_probabilities)

        # Degenerate case: one sample per batch (T=1).
        # In this setup there is no uncertainty across multiple draws, so
        # the MI-based adjustment should not contribute to the final score.
        if (
            all_probabilities.shape[0] == mean_probabilities.shape[0]
            and np.all(grouped_counts == 1)
        ):
            final_scores = compute_probability_scores(mean_probabilities)
        else:
            if score_fn == "entropy":
                final_scores = prob_scores + lambda_ * mi_scores
            elif score_fn == "newentropy":
                final_scores = prob_scores * (1 + lambda_ * mi_scores)
        return np.clip(final_scores, 0.0, 1.0)
    
    if score_fn in ["kld", "newkld"]:
        if all_probabilities is None or mapping_array is None:
            raise ValueError("For score_fn='kld', all_probabilities and mapping_array are required.")
        
        kld_scores = compute_kld_1_vs_all_scores(
            mean_probabilities,
            all_probabilities,
            mapping_array,
        )

        # Compute sum_t(D_KL) and T for each sample.
        grouped_kld_sum = np.zeros_like(mean_probabilities)
        grouped_counts = np.zeros(n_batches, dtype=np.int64)
        for row_idx, batch_idx in enumerate(mapping_array):
            grouped_kld_sum[batch_idx] += kld_scores[row_idx]
            grouped_counts[batch_idx] += 1

        # Compute E[D_KL] = (1/T) * sum_t(D_KL) per sample.
        E_kld = np.zeros_like(mean_probabilities)
        non_empty_batches = grouped_counts > 0
        E_kld[non_empty_batches] = (
            grouped_kld_sum[non_empty_batches] / grouped_counts[non_empty_batches, None]
        )

        mi_scores = E_kld
        mi_scores = np.maximum(mi_scores, 0.0)
        prob_scores = compute_probability_scores(mean_probabilities)

        # Degenerate case: one sample per batch (T=1).
        # In this setup there is no uncertainty across multiple draws, so
        # the MI-based adjustment should not contribute to the final score.
        if (
            all_probabilities.shape[0] == mean_probabilities.shape[0]
            and np.all(grouped_counts == 1)
        ):
            final_scores = compute_probability_scores(mean_probabilities) 
        else:
            if score_fn == "kld":
                final_scores = prob_scores + lambda_ * mi_scores
            elif score_fn == "newkld":
                final_scores = prob_scores * (1 + lambda_ * mi_scores)
        return np.clip(final_scores, 0.0, 1.0)
    
    raise ValueError(f"Unknown score function: {score_fn}")


'''
ClassThr calibration.
'''
def classthr_calibration(cal_data: np.ndarray, 
                         cal_labels: np.ndarray, 
                         alpha: List[float] = [0.01, 0.01],
                         class_labels: List[int] = None,
                         score_fn: str = "probability",
                         montecarlo_grouped_batch_data: np.ndarray = None,
                         mapping_multiple_predictions_array: np.ndarray = None,
                         lambda_: float = 0.1
                         ) -> Dict[int, Optional[float]]:

    '''
    Input:

    cal_data:   (type: nd.array) array of shape (n_samples, cls_probs) with the predicted
                probabilities for each class.
    cal_labels: (type: nd.array) true labels
    alpha:      (type: list[float]) miscoverage rate for each class
    class_labels: (type: list[int]) list of class labels to consider for calibration. If None, all unique labels in cal_labels will be used.
    score_fn:   (type: str) score transform to apply to class probabilities.
    '''
    Q_hat = {}

    cal_scores = compute_scores(cal_data, 
                                all_probabilities = montecarlo_grouped_batch_data, 
                                mapping_array=mapping_multiple_predictions_array,
                                lambda_=lambda_, 
                                score_fn=score_fn)

    unique_labels = np.unique(cal_labels)

    cal_scores_by_class = {
        c: cal_scores[cal_labels == c] 
        for c in unique_labels
        }
    n_samples_by_class = {
        c: len(cal_scores_by_class[c]) 
        for c in unique_labels
        }
    
    if class_labels is None:
        class_labels = unique_labels

    for c in class_labels:
        try:
            scores_c = cal_scores_by_class[c]
            scores_c_cls = scores_c[:, int(c)]  # get scores for the correct class (estimated true class probability)
            n_samples = n_samples_by_class[c]

            q_level = np.ceil((n_samples + 1) * (1 - alpha[int(c)])) / n_samples
            if q_level > 1.0: # if not enough samples for this class in calibration
                Q_hat[c] = 0.0 #None
                continue
                # q_level = 1.0
            Q_hat[c] = np.quantile(scores_c_cls, q_level, method="higher")
        except KeyError: # if the class was not seen in calibration
            Q_hat[c] = 0.0

    return Q_hat


'''
C-OD prediction.
'''
def classthr_cp(Q_hat: Dict[int, Optional[float]], 
                x_test: np.ndarray,
                score_fn: str = "probability",
                montecarlo_grouped_batch_data: np.ndarray = None,
                mapping_multiple_predictions_array: np.ndarray = None,
                lambda_: float = 0.1
                ) -> Tuple[List[List[int]], np.ndarray, List[List[float]]]:

    '''
    Input:

    Q_hat:      (type: dict) quantiles one for each class
    x_test:     (type: nd.array) array of shape (n_samples, label+probabilities) where 
                the first column is the predicted label and the rest are the predicted 
                probabilities for each class
    score_fn:   (type: str) score transform to apply to class probabilities.
    montecarlo_grouped_batch_data: (type: nd.array) array of shape (n_samples, cls_probs) with the predicted
                probabilities for each class for all samples.
    mapping_multiple_predictions_array: (type: nd.array) array of shape (n_samples,)

    '''

    pred_set = []
    prob_set = []

    pred_labels = x_test[:,0].astype(int)
    probabilities = x_test[:,1:]

    score_fn = "probability"

    test_scores = compute_scores(probabilities,
                                 all_probabilities=montecarlo_grouped_batch_data,
                                 mapping_array=mapping_multiple_predictions_array,
                                 score_fn=score_fn,
                                 lambda_=lambda_
                                 )

    row_sums = np.sum(probabilities, axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-6):
        # In this case, the input is not normalized probabilities.
        # raise ValueError("Each row must sum to 1.0 because the input is expected to be softmax probabilities.")
        probabilities = normalize_probabilities(probabilities)

    for idx in range(len(probabilities)):
        probability = probabilities[idx]
        scores = test_scores[idx]
        pred = []
        prob = []

        for i, (p, s) in enumerate(zip(probability, scores)):
            q_hat = Q_hat.get(i, 0.0) # If no quantile is available for this class, set it to 0.0 (no thresholding)
            if s <= q_hat:
                pred.append(i)
                prob.append(p)

        if pred == []:
            # include the highest probability label
            pred.append(np.argmax(probability))
            prob.append(np.max(probability))

        pred_set.append(pred)
        prob_set.append(prob)

    return pred_set, pred_labels, prob_set

