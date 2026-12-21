import typing as tp

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

def split_data(df: pd.DataFrame, random_state: int, use_val: bool = True, proportions: tp.Tuple[float] = [0.6, 0.2, 0.2]):
    if not use_val:
        assert len(proportions) == 2 and proportions[0] + proportions[1] == 1

    idxs = np.array(range(df.shape[0]))
    target_treatment_cols_idxs = [df.columns.get_loc('treatment'), df.columns.get_loc('target')]
    feature_cols_idxs = [df.columns.get_loc(col) for col in df.columns if col not in ['treatment', 'target']]

    idxs_trn, idxs_tst = train_test_split(
        idxs,
        test_size=1 - proportions[0],
        random_state=random_state,
        shuffle=True,
        stratify=df.iloc[:, target_treatment_cols_idxs]
    )
    
    df['segm'] = 'trn'
    df.iloc[idxs_tst, df.columns.get_loc('segm')] = 'tst'
    
    x_trn = df.iloc[idxs_trn, feature_cols_idxs]
    y_trn = df.iloc[idxs_trn, target_treatment_cols_idxs[1]]
    t_trn = df.iloc[idxs_trn, target_treatment_cols_idxs[0]]

    if use_val:
        idxs_val, idxs_tst = train_test_split(
            idxs_tst,
            test_size=proportions[2] / (proportions[1] + proportions[2]),
            random_state=random_state,
            shuffle=True,
            stratify=df.iloc[idxs_tst, [df.columns.get_loc('treatment'), df.columns.get_loc('target')]]
        )
        
        df.iloc[idxs_val, df.columns.get_loc('segm')] = 'val'
        
        x_val = df.iloc[idxs_val, feature_cols_idxs]
        y_val = df.iloc[idxs_val, target_treatment_cols_idxs[1]]
        t_val = df.iloc[idxs_val, target_treatment_cols_idxs[0]]
    
    x_tst = df.iloc[idxs_tst, feature_cols_idxs]
    y_tst = df.iloc[idxs_tst, target_treatment_cols_idxs[1]]
    t_tst = df.iloc[idxs_tst, target_treatment_cols_idxs[0]]

    assert len(np.unique(y_trn[t_trn == 1])) == 2
    assert len(np.unique(y_trn[t_trn == 0])) == 2

    assert len(np.unique(y_tst[t_tst == 1])) == 2
    assert len(np.unique(y_tst[t_tst == 0])) == 2

    y, t = df['target'], df['treatment']
    assert np.allclose([y_trn[t_trn == 0].mean(), y_tst[t_tst == 0].mean()], y[t == 0].mean(), atol=0.005), \
        f"{[y_trn[t_trn == 0].mean(), y_tst[t_tst == 0].mean(), y[t == 0].mean()]}"
    assert np.allclose([y_trn[t_trn == 1].mean(), y_tst[t_tst == 1].mean()], y[t == 1].mean(), atol=0.005), \
        f"{[y_trn[t_trn == 1].mean(), y_tst[t_tst == 1].mean(), y[t == 1].mean()]}"
    
    if use_val:
        assert np.allclose([y_trn[t_trn == 0].mean(), y_val[t_val == 0].mean(), y_tst[t_tst == 0].mean()], y[t == 0].mean(), atol=0.005), \
            f"{[y_trn[t_trn == 0].mean(), y_val[t_val == 0].mean(), y_tst[t_tst == 0].mean(), y[t == 0].mean()]}"
        assert np.allclose([y_trn[t_trn == 1].mean(), y_val[t_val == 1].mean(), y_tst[t_tst == 1].mean()], y[t == 1].mean(), atol=0.005), \
            f"{[y_trn[t_trn == 1].mean(), y_val[t_val == 1].mean(), y_tst[t_tst == 1].mean(), y[t == 1].mean()]}"

    if use_val:
        return x_trn, y_trn, t_trn, x_val, y_val, t_val, x_tst, y_tst, t_tst
    else:
        return x_trn, y_trn, t_trn, x_tst, y_tst, t_tst