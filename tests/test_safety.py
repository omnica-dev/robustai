"""
test_safety.py
--------------
Automated tests for RobustAI robustness functions.
"""

import pandas as pd
from src.models.example_model import train_example_model, load_model
from src.safety_tests.robustness import evaluate_model_robustness, add_noise

def test_add_noise_shape():
    """Ensure add_noise preserves input shape."""
    data = pd.DataFrame({'f1':[1,2], 'f2':[3,4]})
    noisy_data = add_noise(data, noise_level=0.1)
    assert noisy_data.shape == data.shape

def test_evaluate_model_robustness():
    """Check evaluate_model_robustness returns valid accuracy values."""
    # Prepare synthetic data
    data = pd.read_csv('src/data/synthetic_data.csv')
    X = data.drop(columns=['target'])
    y = data['target']

    # Train/load model
    train_example_model()
    model = load_model()

    results = evaluate_model_robustness(model, X, y, noise_levels=[0.1])
    for acc in results.values():
        assert 0 <= acc <= 1
