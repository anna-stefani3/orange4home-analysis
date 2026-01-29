"""
Install required modules using command inside quotes

`pip install pandas numpy scikit-learn sklearn-crfsuite
imbalanced-learn hmmlearn`
"""

import multiprocessing as mp
# import queue

# import concurrent.futures
import pandas as pd
from common_variables import BASE_PATH
from experiments import (
    # apply_rule_based_system_to_classify_location_then_activity,
    apply_decision_tree_to_classify_location_then_activity,
    apply_random_forest_to_classify_location_then_activity,
    apply_svm_to_classify_location_then_activity,
    apply_hmm_to_classify_activity_directly,
    apply_decision_tree_to_classify_activity_directly,
    apply_random_forest_to_classify_activity_directly,
    apply_svm_to_classify_activity_directly,
    apply_hmm_to_classify_location_then_activity,
)

from preprocessing import get_balanced_training_dataset, apply_preprocessing


def _worker(func, args, kwargs, out_q):
    """worker"""
    try:
        out_q.put(func(*args, **kwargs))
    except Exception as e:
        out_q.put(e)


def run_with_timeout(func, *args, timeout=60, default=None, **kwargs):
    """
    Run func in a separate process.
    Hard-stops execution after `timeout` seconds.
    Returns `default` on timeout or exception.
    """
    try:
        out_q = mp.Queue()
        p = mp.Process(target=_worker, args=(func, args, kwargs, out_q))
        p.start()
        p.join(timeout)

        if p.is_alive():
            p.terminate()
            p.join()
            return default
        result = out_q.get_nowait()
    except Exception:
        return default

    if isinstance(result, Exception):
        return default

    return result


# def run_with_timeout(func, *args, timeout=60, default=None, **kwargs):
#     """
#     Run func with a timeout (seconds). Returns `default` on timeout.
#     """
#     with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
#         future = executor.submit(func, *args, **kwargs)
#         try:
#             return future.result(timeout=timeout)
#         except concurrent.futures.TimeoutError:
#             return default


def dataset_processor(
    is_balanced: bool = False,
    is_literature: bool = False,
    is_lagged_feature: bool = False,
    balancing_type: str = "SINGLE",
):
    """dataset_processor"""
    # get train, valid, test splitted data
    x_train, x_valid, x_test, y_train, y_valid, y_test = apply_preprocessing(
        filename=BASE_PATH,
        is_literature=is_literature,
        is_lagged_feature=is_lagged_feature,
    )
    if is_balanced:
        x_train, y_train = get_balanced_training_dataset(
            x_train, y_train, balancing_type=balancing_type
        )
    return x_train, x_valid, x_test, y_train, y_valid, y_test


def model_flow_processor(
    data_volume_type,
    prediction_type,
    feature_type,
    balancing_type: str = "SINGLE",
):
    """model_flow_processor"""
    is_balanced = data_volume_type == "BALANCED"
    is_literature = feature_type in ("LITERATURE", "LITERATURE + LAGGED")
    is_lagged_feature = feature_type in ("LAGGED", "LITERATURE + LAGGED")
    is_activity_direct = prediction_type == "DIRECT ACTIVITY"

    x_train, x_valid, _, y_train, y_valid, _ = dataset_processor(
        is_balanced=is_balanced,
        is_literature=is_literature,
        is_lagged_feature=is_lagged_feature,
        balancing_type=balancing_type,
    )
    if is_activity_direct:
        y_train = y_train[["activity"]]
    timeout_seconds = 3600
    default_averages = (0.0, 0.0, 0.0)

    if is_activity_direct:
        print("DECISION_TREE")
        dt_averages = run_with_timeout(
            apply_decision_tree_to_classify_activity_directly,
            x_train,
            x_valid,
            y_train,
            y_valid,
            timeout=timeout_seconds,
            default=default_averages,
        )
        print("RANDOM_FOREST")
        rf_averages = run_with_timeout(
            apply_random_forest_to_classify_activity_directly,
            x_train,
            x_valid,
            y_train,
            y_valid,
            timeout=timeout_seconds,
            default=default_averages,
        )
        print("SVM")
        svm_averages = run_with_timeout(
            apply_svm_to_classify_activity_directly,
            x_train,
            x_valid,
            y_train,
            y_valid,
            timeout=timeout_seconds,
            default=default_averages,
        )
        print("HMM")
        hmm_averages = run_with_timeout(
            apply_hmm_to_classify_activity_directly,
            x_train,
            x_valid,
            y_train,
            y_valid,
            timeout=timeout_seconds,
            default=default_averages,
        )
        print("-----COMPLETE-----")
    else:
        print("DECISION_TREE")
        dt_averages = run_with_timeout(
            apply_decision_tree_to_classify_location_then_activity,
            x_train,
            x_valid,
            y_train,
            y_valid,
            timeout=timeout_seconds,
            default=default_averages,
        )
        print("RANDOM_FOREST")
        rf_averages = run_with_timeout(
            apply_random_forest_to_classify_location_then_activity,
            x_train,
            x_valid,
            y_train,
            y_valid,
            timeout=timeout_seconds,
            default=default_averages,
        )
        print("SVM")
        svm_averages = run_with_timeout(
            apply_svm_to_classify_location_then_activity,
            x_train,
            x_valid,
            y_train,
            y_valid,
            timeout=timeout_seconds,
            default=default_averages,
        )
        print("HMM")
        hmm_averages = run_with_timeout(
            apply_hmm_to_classify_location_then_activity,
            x_train,
            x_valid,
            y_train,
            y_valid,
            timeout=timeout_seconds,
            default=default_averages,
        )
        print("-----COMPLETE-----")
    result_list = [
        (
            data_volume_type,
            prediction_type,
            feature_type,
            "DECISION TREE",
            dt_averages[0],
            dt_averages[1],
            dt_averages[2],
        ),
        (
            data_volume_type,
            prediction_type,
            feature_type,
            "RANDOM FOREST",
            rf_averages[0],
            rf_averages[1],
            rf_averages[2],
        ),
        (
            data_volume_type,
            prediction_type,
            feature_type,
            "SVM",
            svm_averages[0],
            svm_averages[1],
            svm_averages[2],
        ),
        (
            data_volume_type,
            prediction_type,
            feature_type,
            "HMM",
            hmm_averages[0],
            hmm_averages[1],
            hmm_averages[2],
        ),
    ]
    return result_list


def complete_experiment_flow():
    """complete_experiment_flow"""
    data_volume_types = [
        "BALANCED",
        "IMBALANCED",
    ]
    prediction_types = [
        "DIRECT ACTIVITY",
        "LOCATION THEN ACTIVITY",
    ]
    feature_types = [
        "UNCHANGED",
        "LITERATURE",
        "LAGGED",
        "LITERATURE + LAGGED",
    ]

    all_results = []

    for data_volume_type in data_volume_types:
        # if data_volume_type == "BALANCED":
        #     continue
        for prediction_type in prediction_types:
            for feature_type in feature_types:
                print(
                    "#########",
                    data_volume_type,
                    prediction_type,
                    feature_type,
                )
                is_balanced = data_volume_type == "BALANCED"
                if is_balanced and prediction_type == "LOCATION THEN ACTIVITY":
                    balancing_type = "MULTI"
                else:
                    balancing_type = "SINGLE"
                result = model_flow_processor(
                    data_volume_type,
                    prediction_type,
                    feature_type,
                    balancing_type=balancing_type,
                )
                all_results.extend(result)
    return all_results


if __name__ == "__main__":
    mp.freeze_support()

    results = complete_experiment_flow()

    # Convert list of tuples to DataFrame
    df = pd.DataFrame(
        results,
        columns=[
            "VOLUME_TYPE",
            "PREDICTION_TYPE",
            "FEATURE_TYPE",
            "MODEL",
            "F1_SCORE",
            "RECALL",
            "PRECISION",
        ],
    )

    # Save to experiments_result CSV
    df.to_csv("experiments_result.csv", index=False)
