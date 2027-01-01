"""
test_adversarial.py
-------------------
Automated tests for adversarial robustness module in RobustAI.
"""

import pandas as pd
from src.safety_tests.adversarial import fgsm_attack, evaluate_adversarial_accuracy
from src.models.example_model import train_example_model, load_model

def test_fgsm_attack_shape():
    """
    Ensure FGSM attack outputs the same shape as input features.
    """
    train_example_model()
    model = load_model()
    data = pd.read_csv('src/data/synthetic_data.csv')
    X = data.drop(columns=['target'])
    y = data['target']

    X_adv = fgsm_attack(model, X, y, epsilon=0.1)
    assert X_adv.shape == X.shape, "Adversarial examples shape mismatch"

def test_evaluate_adversarial_accuracy_range():
    """
    Ensure adversarial accuracy is within valid range [0,1].
    """
    model = load_model()
    data = pd.read_csv('src/data/synthetic_data.csv')
    X = data.drop(columns=['target'])
    y = data['target']

    acc = evaluate_adversarial_accuracy(model, X, y, fgsm_attack, epsilon=0.1)
    assert 0 <= acc <= 1, "Accuracy out of valid range"
