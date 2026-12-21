from functools import partial

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, precision_score, recall_score
from sklearn.utils.validation import check_consistent_length
from catboost import CatBoostClassifier
from sklift.models import SoloModel, TwoModels
from sklift.metrics import uplift_at_k, qini_auc_score

from .model_training import get_model, get_predictions

def get_propensity_metrics(model, x_trn, x_val, x_tst, y_trn, y_val, y_tst):
    result = dict()

    trn_preds = model.predict_proba(x_trn)[:, 1]
    val_preds = model.predict_proba(x_val)[:, 1]
    tst_preds = model.predict_proba(x_tst)[:, 1]

    trn_auc = roc_auc_score(y_trn, trn_preds)
    val_auc = roc_auc_score(y_val, val_preds)
    tst_auc = roc_auc_score(y_tst, tst_preds)
    result['ROC-AUC'] = dict({'trn': trn_auc, 'val': val_auc, 'tst': tst_auc})

    q = np.quantile(trn_preds, q=1 - 0.05)

    trn_pr = precision_score(y_trn, trn_preds >= q)
    val_pr = precision_score(y_val, val_preds >= q)
    tst_pr = precision_score(y_tst, tst_preds >= q)
    result['precision'] = dict({'trn': trn_pr, 'val': val_pr, 'tst': tst_pr})

    trn_rc = recall_score(y_trn, trn_preds >= q)
    val_rc = recall_score(y_val, val_preds >= q)
    tst_rc = recall_score(y_tst, tst_preds >= q)
    result['recall'] = dict({'trn': trn_rc, 'val': val_rc, 'tst': tst_rc})

    return result

def print_propensity_metrics(result_metrics, digits = 3):
    roc_auc = result_metrics['ROC-AUC']
    roc_auc = [roc_auc['trn'], roc_auc['val'], roc_auc['tst']]
    
    precision = result_metrics['precision']
    precision = [precision['trn'], precision['val'], precision['tst']]

    recall = result_metrics['ROC-AUC']
    recall = [recall['trn'], recall['val'], recall['tst']]

    print('ROC-AUC   :', np.round(roc_auc, digits))
    print('precision :', np.round(precision, digits))
    print('recall    :', np.round(recall, digits))


def check_is_binary(array):
    """Checker if array consists of int or float binary values 0 (0.) and 1 (1.)

    Args:
        array (1d array-like): Array to check.
    """

    if not np.all(np.unique(array) == np.array([0, 1])):
        raise ValueError(f"Input array is not binary. "
                         f"Array should contain only int or float binary values 0 (or 0.) and 1 (or 1.). "
                         f"Got values {np.unique(array)}.")


def relative_uplift_at_k(y_true, uplift, treatment, k, strategy='overall'):
    tr_c = target_rate_at_k(y_true, uplift, treatment, k, group='control', strategy='overall')
    tr_t = target_rate_at_k(y_true, uplift, treatment, k, group='treatment', strategy='overall')
    return tr_t / tr_c - 1


def get_metrics_df(models, metrics, x_tst, y_tst, t_tst, sort_by=None):
    """
    Calculates and returns a DataFrame of specified metrics for a list of uplift models.

    Args:
        models (list): A list of trained uplift models (sklift SoloModel or TwoModels).
        metrics (list): A list of metrics with their names (e.g., [('Uplift@10%', uplift_at_k)]).
        x_tst (pd.DataFrame): Test features.
        y_tst (pd.Series): Test target.
        t_tst (pd.Series): Test treatment.
        sort_by (str, optional): Name of the metric to sort the results by in descending order.
                                 Defaults to None.

    Returns:
        pd.DataFrame: DataFrame with 'model', 'metric_name', and 'metric_value' columns.
    """
    results = []
    for model_name, model in models:
        uplift_preds_abs = get_predictions(x_tst, model, uplift_func=lambda x, y: x - y)
        uplift_preds_rel = get_predictions(x_tst, model, uplift_func=lambda x, y: x / y - 1)

        for metric_name, metric_func in metrics:
            if isinstance(model, (SoloModel, TwoModels)):
                metric_value_abs = metric_func(y_tst, uplift_preds_abs, t_tst)
                results.append({'model': model_name + ' (abs)', 'metric_name': metric_name, 'metric_value': metric_value_abs})

                metric_value_rel = metric_func(y_tst, uplift_preds_rel, t_tst)
                results.append({'model': model_name + ' (rel)', 'metric_name': metric_name, 'metric_value': metric_value_rel})

            elif isinstance(model, CatBoostClassifier):
                metric_value = metric_func(y_tst, uplift_preds_abs, t_tst)
                results.append({'model': model_name, 'metric_name': metric_name, 'metric_value': metric_value})

            else:
                raise TypeError("Unsupported model type.")

    metrics_df = pd.DataFrame(results)

    if sort_by and sort_by in metrics_df['metric_name'].unique():
        pivot_df = metrics_df.pivot(index='model', columns='metric_name', values='metric_value')
        sorted_pivot_df = pivot_df.sort_values(by=sort_by, ascending=False)
        metrics_df = sorted_pivot_df.reset_index().melt(id_vars='model', var_name='metric_name', value_name='metric_value')

    return metrics_df


def get_metrics_by_top(models_list, x_tst, y_tst, t_tst, k):
    k_int = int(k * 100)

    metrics_list = [
        ('qini', qini_auc_score),
        (f'uplift@{k_int}%', partial(uplift_at_k, strategy='overall', k=k)),
        (f'uplift_rel@{k_int}%', partial(relative_uplift_at_k, strategy='overall', k=k)),
        (f'ones_t@{k_int}%', partial(target_proportion_at_k, strategy='overall', k=k, group="treatment")),
        (f'ones_c@{k_int}%', partial(target_proportion_at_k, strategy='overall', k=k, group="control")),
        (f'tr_t@{k_int}%', partial(target_rate_at_k, strategy='overall', k=k, group="treatment")),
        (f'tr_c@{k_int}%', partial(target_rate_at_k, strategy='overall', k=k, group="control")),
    ]

    metrics_dataframe = get_metrics_df(models_list, metrics_list, x_tst, y_tst, t_tst, sort_by=None)
    metrics_dataframe = metrics_dataframe.pivot(index='model', columns='metric_name', values='metric_value')
    return metrics_dataframe


def get_main_metrics_by_tops(models_list, x_tst, y_tst, t_tst, ks):
    ks_int = [int(k * 100) for k in ks]

    metrics_list = [('qini', qini_auc_score)]
    for k, k_int in zip(ks, ks_int):
        metrics_list.append((f'uplift@{k_int}%', partial(uplift_at_k, strategy='overall', k=k)))
        metrics_list.append((f'uplift_rel@{k_int}%', partial(relative_uplift_at_k, strategy='overall', k=k)))

    metrics_dataframe = get_metrics_df(models_list, metrics_list, x_tst, y_tst, t_tst, sort_by=None)
    metrics_dataframe = metrics_dataframe.pivot(index='model', columns='metric_name', values='metric_value')
    return metrics_dataframe


def target_rate_at_k(y_true, uplift, treatment, k, group, strategy='overall'):
    """
    Calculates the conversion rate (proportion of target=1) in the top k%
    of a specific group (treatment or control) based on uplift score.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True labels (0 or 1).

    uplift : array-like of shape (n_samples,)
        Predicted uplift scores.

    treatment : array-like of shape (n_samples,)
        Treatment assignment (0 for control, 1 for treatment).

    k : float
        The proportion of the total number of samples to consider (e.g., 0.1 for top 10%).

    group : {'control', 'treatment'}
        The group for which to calculate the conversion rate.

    strategy : {'overall', 'by_group'}, default='overall'
        The strategy to use for selecting the top k% samples.
        - 'overall': Selects the top k% from the entire dataset based on uplift.
        - 'by_group': Selects the top k% from each group separately based on uplift.

    Returns
    -------
    conversion_rate : float
        The conversion rate in the top k% of the specified group.
        Returns 0.0 if there are no samples in the specified group within the top k%
        (for 'overall' strategy) or no samples in the group at all (for 'by_group' strategy).
    """
    if strategy not in ['overall', 'by_group']:
        raise ValueError("Strategy must be 'overall' or 'by_group'.")
    if group not in ['control', 'treatment']:
         raise ValueError("Group must be 'control' or 'treatment'.")

    df_metrics = pd.DataFrame({'y_true': y_true, 'uplift': uplift, 'treatment': treatment})

    if strategy == 'overall':
        # Sort by uplift score in descending order
        df_metrics = df_metrics.sort_values(by='uplift', ascending=False).reset_index(drop=True)
        # Select the top k% of the overall data
        n_top = int(np.ceil(k * len(df_metrics)))
        df_top_k = df_metrics.head(n_top)

        # Filter for the specified group within the top k%
        if group == 'control':
            df_group_top_k = df_top_k[df_top_k['treatment'] == 0].copy()
        else: # group == 'treatment'
            df_group_top_k = df_top_k[df_top_k['treatment'] == 1].copy()

        # Calculate the conversion rate
        if len(df_group_top_k) == 0:
            return 0.0
        conversion_rate = df_group_top_k['y_true'].mean()

    elif strategy == 'by_group':
        # Filter for the specified group
        if group == 'control':
            df_group_all = df_metrics[df_metrics['treatment'] == 0].copy().reset_index(drop=True)
        else: # group == 'treatment'
            df_group_all = df_metrics[df_metrics['treatment'] == 1].copy().reset_index(drop=True)

        if len(df_group_all) == 0:
             return 0.0

        # Sort by uplift score in descending order within the group
        df_group_all = df_group_all.sort_values(by='uplift', ascending=False).reset_index(drop=True)

        # Select the top k% of the group's data
        n_top_group = int(np.ceil(k * len(df_group_all)))
        df_group_top_k = df_group_all.head(n_top_group)

        # Calculate the conversion rate
        if len(df_group_top_k) == 0:
            return 0.0
        conversion_rate = df_group_top_k['y_true'].mean()


    return conversion_rate


def target_proportion_at_k(y_true, uplift, treatment, k, group, strategy='overall'):
    """
    Calculates the proportion of target=1 events in the top k% of a specific group
    relative to the total number of target=1 events in that group.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True labels (0 or 1).

    uplift : array-like of shape (n_samples,)
        Predicted uplift scores.

    treatment : array-like of shape (n_samples,)
        Treatment assignment (0 for control, 1 for treatment).

    k : float
        The proportion of the total number of samples to consider (e.g., 0.1 for top 10%).

    group : {'control', 'treatment'}
        The group for which to calculate the target proportion.

    strategy : {'overall', 'by_group'}, default='overall'
        The strategy to use for selecting the top k% samples.
        - 'overall': Selects the top k% from the entire dataset.
        - 'by_group': Selects the top k% from each group separately.

    Returns
    -------
    target_proportion : float
        The proportion of target=1 events in the top k% of the specified group
        relative to the total number of target=1 events in that group.
    """
    if strategy not in ['overall', 'by_group']:
        raise ValueError("Strategy must be 'overall' or 'by_group'.")
    if group not in ['control', 'treatment']:
         raise ValueError("Group must be 'control' or 'treatment'.")

    df_metrics = pd.DataFrame({'y_true': y_true, 'uplift': uplift, 'treatment': treatment})

    # Filter for the specified group
    if group == 'control':
        df_group_all = df_metrics[df_metrics['treatment'] == 0].copy().reset_index(drop=True)
    else: # group == 'treatment'
        df_group_all = df_metrics[df_metrics['treatment'] == 1].copy().reset_index(drop=True)

    total_targets_in_group = df_group_all['y_true'].sum()

    if total_targets_in_group == 0:
        return 0.0 # Avoid division by zero if there are no targets in the group

    if strategy == 'overall':
        # Sort by uplift score in descending order
        df_metrics = df_metrics.sort_values(by='uplift', ascending=False).reset_index(drop=True)
        # Select the top k% of the overall data
        n_top = int(np.ceil(k * len(df_metrics)))
        df_top_k = df_metrics.head(n_top)

        # Filter for the specified group within the top k%
        if group == 'control':
            df_group_top_k = df_top_k[df_top_k['treatment'] == 0]
        else: # group == 'treatment'
            df_group_top_k = df_top_k[df_top_k['treatment'] == 1]

        # Calculate the number of targets in the specified group in the top k%
        targets_in_group_top_k = df_group_top_k['y_true'].sum()

    elif strategy == 'by_group':
        # Sort by uplift score in descending order within the group
        df_group_all = df_group_all.sort_values(by='uplift', ascending=False).reset_index(drop=True)

        # Select the top k% of the group's data
        n_top_group = int(np.ceil(k * len(df_group_all)))
        df_group_top_k = df_group_all.head(n_top_group)

        # Calculate the number of targets in the specified group in the top k%
        targets_in_group_top_k = df_group_top_k['y_true'].sum()

    # Calculate the proportion of targets in the top k% relative to the total targets in the group
    target_proportion = targets_in_group_top_k / total_targets_in_group

    return target_proportion
