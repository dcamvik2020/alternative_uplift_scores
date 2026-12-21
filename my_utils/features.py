import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def get_uplift_by_feature_bucket(data, feature_name, target_name, n_bins, use_relative_uplift=False):
    """
    Returns the uplift (difference or relative difference) in the target value
    between treatment and control groups for different buckets of a given feature.

    Args:
        data (pd.DataFrame): The input DataFrame containing 'treatment', 'target', and the feature.
        feature_name (str): The name of the feature column to bucket.
        target_name (str): The name of the target column.
        n_bins (int): The number of bins to create for the feature.
        use_relative_uplift (bool, optional): If True, plots relative uplift (Conversion_T / Conversion_C - 1).
                                             If False, plots absolute uplift (Conversion_T - Conversion_C).
                                             Defaults to False.
    """
    if feature_name not in data.columns:
        print(f"Error: Feature '{feature_name}' not found in the DataFrame.")
        return
    if target_name not in data.columns:
        print(f"Error: Target '{target_name}' not found in the DataFrame.")
        return
    if 'treatment' not in data.columns:
        print("Error: 'treatment' column not found in the DataFrame.")
        return

    # Create feature buckets
    try:
        data_with_bins = data[[feature_name, target_name, 'treatment']].copy()
        data_with_bins[f'{feature_name}_bin'] = pd.qcut(data_with_bins[feature_name], q=n_bins, duplicates='drop')

        # Calculate mean target per bin for treatment and control groups
        grouped = data_with_bins.groupby([f'{feature_name}_bin', 'treatment'])[target_name].mean().unstack()

        # Calculate uplift
        if use_relative_uplift:
            # Avoid division by zero in control group
            uplift_by_bin = grouped[1] / grouped[0].replace(0, np.nan) - 1
            uplift_by_bin = uplift_by_bin.fillna(0) # Fill NaN with 0 where control group had no conversions
        else:
            uplift_by_bin = grouped[1] - grouped[0]

        return uplift_by_bin

    except Exception as e:
        print(f"An error occurred while plotting: {e}")
