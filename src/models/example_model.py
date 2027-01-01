"""
example_model.py
----------------
Provides functions to train and load a simple example machine learning model.
Model: RandomForestClassifier
"""

from sklearn.ensemble import RandomForestClassifier
import joblib
import pandas as pd

def train_example_model(data_path: str = 'src/data/synthetic_data.csv', model_path: str = 'src/models/example_model.pkl') -> RandomForestClassifier:
    """
    Trains a RandomForestClassifier on synthetic data and saves it to disk.

    Args:
        data_path (str): Path to CSV data file.
        model_path (str): Path to save trained model.

    Returns:
        model (RandomForestClassifier): Trained RandomForestClassifier model.
    """
    # Load dataset
    data = pd.read_csv(data_path)
    X = data.drop(columns=['target'])
    y = data['target']

    # Train RandomForest model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)

    # Save trained model
    joblib.dump(model, model_path)

    return model

def load_model(model_path: str = 'src/models/example_model.pkl') -> RandomForestClassifier:
    """
    Loads a trained model from disk.

    Args:
        model_path (str): Path to the saved model file.

    Returns:
        RandomForestClassifier: Loaded model.
    """
    return joblib.load(model_path)
