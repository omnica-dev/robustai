"""
robustness.py
-------------
Functions to test AI model robustness under noise and extreme inputs.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

def add_noise(X: pd.DataFrame, noise_level: float = 0.1) -> pd.DataFrame:
    """
    Adds Gaussian noise to the input features.

    Args:
        X (pd.DataFrame): Input feature matrix.
        noise_level (float): Standard deviation of Gaussian noise.

    Returns:
        pd.DataFrame: Noisy input features.
    """
    noisy_X = X + np.random.normal(0, noise_level, X.shape)
    return pd.DataFrame(noisy_X, columns=X.columns)

def evaluate_model_robustness(model: BaseEstimator, X: pd.DataFrame, y: pd.Series, noise_levels: list = [0.1, 0.2, 0.3]) -> dict:
    """
    Evaluates model accuracy under different noise levels.

    Args:
        model (BaseEstimator): Trained ML model with .score() method.
        X (pd.DataFrame): Input feature matrix.
        y (pd.Series): Target labels.
        noise_levels (list): List of noise levels to test.

    Returns:
        dict: Mapping of noise_level -> accuracy.
    """
    results = {}
    for noise in noise_levels:
        X_noisy = add_noise(X, noise)
        accuracy = model.score(X_noisy, y)
        results[noise] = accuracy
    return results
