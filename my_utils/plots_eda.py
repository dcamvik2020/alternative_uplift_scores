import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def plot_target_by_feature_bucket(data, feature_name, target_name, n_bins, figsize=(10, 6), ax=None, label=None):
    """
    Plots the average target value for different buckets of a given feature.

    Args:
        data (pd.DataFrame): The input DataFrame.
        feature_name (str): The name of the feature column to bucket.
        target_name (str): The name of the target column.
        n_bins (int): The number of bins to create for the feature.
        figsize (tuple, optional): Figure size (width, height) in inches. Defaults to (10, 6).
        ax (matplotlib.axes.Axes, optional): Axes object to plot on. If None, a new figure and axes are created. Defaults to None.
        label (str, optional): Label for the plot. Defaults to None.
    """
    if feature_name not in data.columns:
        print(f"Error: Feature '{feature_name}' not found in the DataFrame.")
        return
    if target_name not in data.columns:
        print(f"Error: Target '{target_name}' not found in the DataFrame.")
        return

    # Create feature buckets
    try:
        data_with_bins = data[[feature_name, target_name]].copy()
        data_with_bins[f'{feature_name}_bin'] = pd.qcut(data_with_bins[feature_name], q=n_bins, duplicates='drop')

        # Calculate mean target per bin
        target_by_bin = data_with_bins.groupby(f'{feature_name}_bin')[target_name].mean()

        # Plot the results
        if ax is None:
            plt.figure(figsize=figsize)
            ax = plt.gca() # Get current axes

        target_by_bin.plot(kind='line', ax=ax, label=label)
        
        ax.set_xlabel(f'{feature_name} Bins')
        ax.set_ylabel(f'Average {target_name}')
        ax.set_title(f'Average {target_name} by {feature_name} Buckets')
        ax.tick_params(axis='x', rotation=45) #, ha='right')

        ax.axhline(
            y=data_with_bins[target_name].mean(),
            # xmin=data_with_bins[f'{feature_name}_bin'].min(),
            # xmax=data_with_bins[f'{feature_name}_bin'].max(),
            linestyle='--',
            color=ax.get_lines()[-1].get_color(),
            label=f'Target mean ({label if label else "-"})'
        )
        
        if label: # Add legend if a label is provided
            ax.legend()
        
        ax.grid()
        # plt.tight_layout() # Removed to allow plotting on shared axes
        # plt.show() # Removed to allow plotting on shared axes

    except Exception as e:
        print(f"An error occurred while plotting: {e}")


def plot_uplift_by_feature_bucket(data, feature_name, target_name, n_bins, use_relative_uplift=False, figsize=(10, 6), ax=None):
    """
    Plots the uplift (difference or relative difference) in the target value
    between treatment and control groups for different buckets of a given feature.

    Args:
        data (pd.DataFrame): The input DataFrame containing 'treatment', 'target', and the feature.
        feature_name (str): The name of the feature column to bucket.
        target_name (str): The name of the target column.
        n_bins (int): The number of bins to create for the feature.
        use_relative_uplift (bool, optional): If True, plots relative uplift (Conversion_T / Conversion_C - 1).
                                             If False, plots absolute uplift (Conversion_T - Conversion_C).
                                             Defaults to False.
        figsize (tuple, optional): Figure size (width, height) in inches. Defaults to (10, 6).
        ax (matplotlib.axes.Axes, optional): Axes object to plot on. If None, a new figure and axes are created. Defaults to None.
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
            ylabel = f'Relative Uplift ({target_name}_T / {target_name}_C - 1)'
            title = f'Relative Uplift by {feature_name} Buckets'
        else:
            uplift_by_bin = grouped[1] - grouped[0]
            ylabel = f'Absolute Uplift ({target_name}_T - {target_name}_C)'
            title = f'Absolute Uplift by {feature_name} Buckets'

        # Plot the results
        if ax is None:
            plt.figure(figsize=figsize)
            ax = plt.gca() # Get current axes

        uplift_by_bin.plot(kind='line', ax=ax) # Line plot is usually better for uplift trends
        
        ax.set_xlabel(f'{feature_name} Bins')
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.tick_params(axis='x', rotation=45) #, ha='right')

        trmnt_mean_target = data_with_bins.loc[data_with_bins.treatment == 1, target_name].mean()
        cntrl_mean_target = data_with_bins.loc[data_with_bins.treatment == 0, target_name].mean()
        mean_uplift = trmnt_mean_target - cntrl_mean_target
        if use_relative_uplift:
            mean_uplift = trmnt_mean_target / cntrl_mean_target - 1
        
        ax.axhline(
            y=mean_uplift,
            # xmin=data_with_bins[f'{feature_name}_bin'].min(),
            # xmax=data_with_bins[f'{feature_name}_bin'].max(),
            linestyle='--',
            color=ax.get_lines()[-1].get_color(),
            label=f'Mean target diff ({"rel" if use_relative_uplift else "abs"})'
        )
        
        ax.grid(True) # Add grid for better readability of uplift values
        ax.legend()
        # plt.tight_layout()
        # plt.show()

    except Exception as e:
        print(f"An error occurred while plotting: {e}")
