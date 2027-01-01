"""
helpers.py
----------
Contains helper functions for data preprocessing and evaluation.
"""

import pandas as pd
import numpy as np

def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize numerical columns to 0-1 range.

    Args:
        df (pd.DataFrame): Input DataFrame

    Returns:
        pd.DataFrame: Normalized DataFrame
    """
    return (df - df.min()) / (df.max() - df.min())

def accuracy_drop(original_acc: float, noisy_acc: float) -> float:
    """
    Calculate the accuracy drop percentage.

    Args:
        original_acc (float): Original accuracy without noise
        noisy_acc (float): Accuracy with noise

    Returns:
        float: Accuracy drop percentage
    """
    return max(0.0, original_acc - noisy_acc)
