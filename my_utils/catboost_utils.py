import pickle

import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score, precision_score, recall_score


RANDOM_STATE = 42  # same as in experiments


def suggest_catboost_params(trial):
    """Suggests CatBoost hyperparameters for Optuna."""
    params = {
        'iterations': trial.suggest_int(f'iterations', 50, 2000, log=True),
        'learning_rate': trial.suggest_float(f'learning_rate', 0.005, 0.3, log=True),
        'depth': trial.suggest_int(f'depth', 2, 9),
        'l2_leaf_reg': trial.suggest_float(f'l2_leaf_reg', 1e-3, 1e3, log=True),
        'min_data_in_leaf': trial.suggest_int(f'min_data_in_leaf', 1e1, 1e3),
        'random_strength': trial.suggest_float('random_strength', 1e-5, 1e1, log=True),
        'bootstrap_type': trial.suggest_categorical(f'bootstrap_type', ['Bayesian', 'Bernoulli', 'MVS']),
        'grow_policy': trial.suggest_categorical('grow_policy', ['SymmetricTree', 'Depthwise']),
        'early_stopping_rounds': 50,
        'random_seed': RANDOM_STATE,
        'verbose': 0,
        'eval_metric': 'AUC',
    }
    if params['bootstrap_type'] == 'Bernoulli':
        params['subsample'] = trial.suggest_float(f'subsample', 0.5, 1.0)
    elif params['bootstrap_type'] == 'Bayesian':
        params['bagging_temperature'] = trial.suggest_float('bagging_temperature', 0.0, 10.0)
    return params


def suggest_catboost_params_exact(trial, center):
    """Suggests CatBoost hyperparameters for Optuna near certain parameters center."""
    params = {
        'iterations': trial.suggest_int(
            'iterations',
            int(center['iterations'] / 2),
            int(center['iterations'] * 1.5)
        ),
        'learning_rate': trial.suggest_float(
            'learning_rate',
            center['learning_rate'] / 2,
            center['learning_rate'] * 1.5
        ),
        'depth': trial.suggest_int(
            'depth',
            max(2, center['depth'] - 3),
            min(9, center['depth'] + 3)
        ),
        'l2_leaf_reg': trial.suggest_float(
            'l2_leaf_reg',
            center['l2_leaf_reg'] / 2,
            center['l2_leaf_reg'] * 1.5,
            log=True
        ),
        'min_data_in_leaf': trial.suggest_int(
            'min_data_in_leaf',
            int(center['min_data_in_leaf'] / 2),
            int(center['min_data_in_leaf'] * 1.5)
        ),
        'bootstrap_type': trial.suggest_categorical(
            'bootstrap_type',
            ['Bayesian', 'Bernoulli', 'MVS']
        ),
        'grow_policy': trial.suggest_categorical(
            'grow_policy',
            ['SymmetricTree', 'Depthwise']
        ),
        'random_strength': trial.suggest_float(
            'random_strength',
            center['random_strength'] / 2,
            center['random_strength'] * 1.5,
            log=True
        ),
        'early_stopping_rounds': 50,
        'random_seed': RANDOM_STATE,
        'verbose': 0,
        'eval_metric': 'AUC',
    }

    if params['bootstrap_type'] == 'Bernoulli':
        params['subsample'] = trial.suggest_float(
            'subsample',
            max(0.0, center.get('subsample', 0.5) / 2),
            min(1.0, center.get('subsample', 1.0) * 1.5)
        )

    elif params['bootstrap_type'] == 'Bayesian':
        params['bagging_temperature'] = trial.suggest_float(
            'bagging_temperature',
            max(0.0, center.get('bagging_temperature', 0.0) / 2),
            min(10.0, center.get('bagging_temperature', 10.0) * 1.5)
        )
    return params


def analyze_propensity_overfitness(study_path, x_trn, y_trn, x_val, y_val, x_tst, y_tst):
    with open(study_path, 'rb') as f:
        study = pickle.load(f)

    cat_features = [idx for idx, f in enumerate(x_trn.columns) if x_trn[f].dtype == 'object']

    params = study.best_params
    model = CatBoostClassifier(**params, random_state=RANDOM_STATE, verbose=0, cat_features=cat_features)
    model.fit(x_trn, y_trn)

    trn_preds = model.predict_proba(x_trn)[:, 1]
    val_preds = model.predict_proba(x_val)[:, 1]
    tst_preds = model.predict_proba(x_tst)[:, 1]

    result = pd.DataFrame(columns=[
        "sample", "ROC-AUC",
        "precision@10", "recall@10",
        "precision@20", "recall@20",
        "precision@30", "recall@30"
    ])

    sample_names = ["train", "val", "test"]
    preds = [trn_preds, val_preds, tst_preds]
    ys = [y_trn, y_val, y_tst]

    for sample_name, pred, y in zip(sample_names, preds, ys):
        auc = roc_auc_score(y, pred)

        q_10 = np.quantile(pred, q=1 - 0.10)
        pr_10 = precision_score(y, pred >= q_10)
        rc_10 = recall_score(y, pred >= q_10)

        q_20 = np.quantile(pred, q=1 - 0.20)
        pr_20 = precision_score(y, pred >= q_20)
        rc_20 = recall_score(y, pred >= q_20)

        q_30 = np.quantile(pred, q=1 - 0.30)
        pr_30 = precision_score(y, pred >= q_30)
        rc_30 = recall_score(y, pred >= q_30)

        result.loc[result.shape[0], :] = [sample_name] + list(
            np.round([auc, pr_10, rc_10, pr_20, rc_20, pr_30, rc_30], 3)
        )

    result = result.set_index("sample")
    return result.round(3)

