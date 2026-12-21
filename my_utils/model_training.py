import optuna
import pandas as pd
from catboost import CatBoostClassifier
from sklift.models import SoloModel, TwoModels
from functools import partial
from IPython.display import clear_output
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import roc_auc_score


def find_best_params_gridsearch(x, y, param_grid, random_state=42):
    cat_features = [idx for idx, f in enumerate(x.columns) if x[f].dtype == 'object']
    grid_search = GridSearchCV(
        estimator=CatBoostClassifier(random_state=RANDOM_STATE, verbose=0, cat_features=cat_features),
        param_grid=param_grid,
        scoring='roc_auc',
        cv=StratifiedKFold(n_splits=4, shuffle=True, random_state=random_state),
        n_jobs=-1,
        verbose=0
    )

    grid_search.fit(x, y)
    best_params = grid_search.best_params_
    return best_params


def save_trial_callback(study, trial, results_df):
    """
    Callback function to save trial parameters and metric value to a global DataFrame.
    """
    clear_output(True)
    print('Iteration:', results_df.shape[0])
    results_df.loc[results_df.shape[0], :] = [trial.params, trial.value]


def find_best_params(
    x_trn, x_val, y_trn, y_val,
    suggest_catboost_params,
    optuna_sampler,
    results_df=None, timeout=None, n_trials=None,
    track_overfit=None
):
    """
    Finds the best hyperparameters for a propensity model types using Optuna.

    Args:
        x_trn (pd.DataFrame): Training features.
        x_val (pd.DataFrame): Validation features.
        y_trn (pd.Series): Training target.
        y_val (pd.Series): Validation target.
        suggest_catboost_params (Callable): CatboostClassifiers parameters sampler.
        optuna_sampler (tp.Any): Hyperparameters sampler for Optuna.
        results_df (pd.DataFrame, optional): DataFrame to save trial results. Defaults to None.
        timeout (float, optional): Stop study after the given number of seconds. Defaults to None.
        n_trials (int, optional): The number of trials. Defaults to None.
        track_overfit (tp.Callable, optional): The function that measures overfittness as difference
            in metric values on training and validation datasets. Is subtracted from objective score.

    Returns:
        optuna.study.Study: The Optuna study object.
    """
    try:
        _ = track_overfit(0.5, 0.2)
    except:
        raise ValueError("track_overfit must be a function of two arguments")
    
    if results_df is None:
        results_df = pd.DataFrame(columns=['params', 'metric_value'])

    cat_features = [idx for idx, f in enumerate(x_trn.columns) if x_trn[f].dtype == 'object']

    def objective_propensity(trial):
        params = suggest_catboost_params(trial)
        params['cat_features'] = cat_features
        
        model = CatBoostClassifier(**params)
        model.fit(x_trn, y_trn, eval_set=[(x_val, y_val)])

        y_proba_val = model.predict_proba(x_val)[:, 1]
        metric_val = roc_auc_score(y_val, y_proba_val)
        score = metric_val

        if track_overfit:
            y_proba_trn = model.predict_proba(x_trn)[:, 1]
            metric_trn = roc_auc_score(y_trn, y_proba_trn)
            score = score - track_overfit(metric_trn, metric_val)

        return score

    study = optuna.create_study(
        direction='maximize',
        sampler=optuna_sampler
    )

    timeout = timeout if timeout else 2 * 60 # seconds
    timeout = None if n_trials else timeout

    study.optimize(
        objective_propensity, timeout=timeout, n_trials=n_trials,
        callbacks=[partial(save_trial_callback, results_df=results_df)]
    )

    return study, results_df


def find_best_params_combined(
    x_trn, x_val, y_trn, y_val, t_trn=None, t_val=None,
    model_type='propensity', metric_func=None, uplift_func=lambda x, y: x - y,
    results_df=None, timeout=None, n_trials=None
):
    """
    Finds the best hyperparameters for different model types using Optuna.

    Args:
        x_trn (pd.DataFrame): Training features.
        x_val (pd.DataFrame): Validation features.
        y_trn (pd.Series): Training target.
        y_val (pd.Series): Validation target.
        t_trn (pd.Series, optional): Training treatment. Required for uplift models. Defaults to None.
        t_val (pd.Series, optional): Validation treatment. Required for uplift models. Defaults to None.
        metric_func (callable): Metric function (e.g., sklearn.metrics.roc_auc_score for propensity,
                                sklift.metrics.uplift_at_k for uplift). Defaults to roc_auc_score.
        model_type (str): Type of model to optimize. 'propensity', 's_learner', or 't_learner'. Defaults to 'propensity'.
        uplift_func (callable, optional): Function to calculate uplift from treatment and control predictions.
                                         Only used if model_type is 's_learner' or 't_learner'. Defaults to lambda x, y: x - y.
        results_df (pd.DataFrame, optional): DataFrame to save trial results. Defaults to None.
        timeout (float, optional): Stop study after the given number of seconds. Defaults to None.
        n_trials (int, optional): The number of trials. Defaults to None.

    Returns:
        optuna.study.Study: The Optuna study object.
    """
    if results_df is None:
        results_df = pd.DataFrame(columns=['params', 'metric_value'])

    def _suggest_catboost_params(trial, suffix=''):
        """Suggests CatBoost hyperparameters for Optuna."""
        params = {
            'iterations': trial.suggest_int(f'iterations{suffix}', 50, 600, step=50),
            'learning_rate': trial.suggest_float(f'learning_rate{suffix}', 0.01, 0.15, step=0.01),
            'depth': trial.suggest_int(f'depth{suffix}', 3, 7),
            'l2_leaf_reg': trial.suggest_float(f'l2_leaf_reg{suffix}', 1e-3, 10.0, log=True),
            'min_data_in_leaf': trial.suggest_int(f'min_data_in_leaf{suffix}', 20, 200, step=20),
            'random_seed': 42,
            'verbose': 0,
            'early_stopping_rounds': 50,
        }
        return params

    def objective_propensity(trial):
        params = _suggest_catboost_params(trial)
        params['eval_metric'] = 'AUC'
        model = CatBoostClassifier(**params)
        model.fit(x_trn, y_trn, eval_set=[(x_val, y_val)])
        y_pred_proba = model.predict_proba(x_val)[:, 1]
        metric_value = metric_func(y_val, y_pred_proba)
        return metric_value

    def objective_s_learner(trial):
        if t_trn is None or t_val is None:
             raise ValueError("Treatment variables 't_trn' and 't_val' are required for S-learner.")

        params = _suggest_catboost_params(trial)
        estimator = CatBoostClassifier(**params)
        model = SoloModel(estimator)
        model.fit(x_trn, y_trn, t_trn)
        uplift = model.predict(x_val)

        metric_value = metric_func(y_val, uplift, t_val)
        return metric_value

    def objective_t_learner(trial):
        if t_trn is None or t_val is None:
             raise ValueError("Treatment variables 't_trn' and 't_val' are required for T-learner.")

        params_t = _suggest_catboost_params(trial, suffix='_t')
        params_c = _suggest_catboost_params(trial, suffix='_c')

        estimator_t = CatBoostClassifier(**params_t)
        estimator_c = CatBoostClassifier(**params_c)
        model = TwoModels(estimator_trmnt=estimator_t, estimator_ctrl=estimator_c, method='ddr_treatment')
        model.fit(x_trn, y_trn, t_trn)
        uplift = model.predict(x_val)

        metric_value = metric_func(y_val, uplift, t_val)
        return metric_value

    if model_type == 'propensity':
        objective = objective_propensity
    elif model_type == 's_learner':
        objective = objective_s_learner
    elif model_type == 't_learner':
        objective = objective_t_learner
    else:
        raise ValueError("model_type must be either 'propensity', 's_learner' or 't_learner'.")

    study = optuna.create_study(direction='maximize') # Assuming a metric where higher is better is better

    if timeout is not None:
        n_trials = None
    elif n_trials is None:
         # Default to 2 minutes if neither timeout nor n_trials is specified
        timeout = 2 * 60

    study.optimize(
        objective, timeout=timeout, n_trials=n_trials,
        callbacks=[partial(save_trial_callback, results_df=results_df)]
    )

    return study, results_df


def get_model(params, model_type, x_trn, y_trn, t_trn):
    """
    Returns an un-trained model object based on the provided parameters and model type.

    Args:
        params (dict): Dictionary of model parameters.
        model_type (str): Type of the uplift model ('propensity', 's_learner', 't_learner').
        x_trn (pd.DataFrame): Training features.
        y_trn (pd.Series): Training target.
        t_trn (pd.Series, optional): Training treatment. Required for uplift models. Defaults to None.

    Returns:
        object: An un-trained model object (CatBoostClassifier, SoloModel, or TwoModels).
    """

    base_params = {
        'random_seed': 42,
        'verbose': 0,
        'early_stopping_rounds': 50,
    }
    
    if model_type == 'propensity':
        model = CatBoostClassifier(**params, **base_params)
    elif model_type == 's_learner':
        model = SoloModel(CatBoostClassifier(**params, **base_params))
    elif model_type == 't_learner':
        params_t = {k[:-2]: v for k, v in params.items() if k.endswith('_t')}
        params_c = {k[:-2]: v for k, v in params.items() if k.endswith('_c')}
        model = TwoModels(CatBoostClassifier(**params_t, **base_params), CatBoostClassifier(**params_c, **base_params))
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    if model_type == 'propensity':
        model.fit(x_trn, y_trn)
    else:
        model.fit(x_trn, y_trn, t_trn)
    
    return model


def get_predictions(X, model, uplift_func=lambda x, y: x - y):
    """
    Makes predictions using model and uplift transformation.

    Args:
        X (pd.DataFrame): Features for prediction.
        model: Trained or untrained model (binary classification for propensity
                or sklift SoloModel/TwoModels for uplift).
        uplift_func (callable, optional): Function to calculate uplift from treatment and control predictions.
                                            Only used if model is an uplift model. Defaults to lambda x, y: x - y.

    Returns:
        pd.Series: Predicted uplift scores (for uplift models) or probabilities (for propensity models).
    """

    if isinstance(model, (SoloModel, TwoModels)):
        model.predict(X)
        preds = uplift_func(model.trmnt_preds_, model.ctrl_preds_)
    elif isinstance(model, CatBoostClassifier):
        preds = model.predict_proba(X)[:, 1]
    else:
        raise TypeError("Unsupported model type.")

    return pd.Series(preds, index=X.index)
