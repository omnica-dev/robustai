"""
test_models.py
--------------
Tests for model loading and predictions.
"""

import pandas as pd
from src.models.example_model import train_example_model, load_model

def test_model_training_and_loading():
    """Check if model trains and loads successfully."""
    train_example_model()
    model = load_model()
    assert model is not None

def test_model_prediction_shape():
    """Check if predictions match input shape."""
    data = pd.read_csv('src/data/synthetic_data.csv')
    X = data.drop(columns=['target'])
    model = load_model()
    preds = model.predict(X)
    assert len(preds) == X.shape[0]
