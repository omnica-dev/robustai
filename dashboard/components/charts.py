"""
charts.py
---------
Reusable charting and visualization functions for the RobustAI dashboard.
Uses matplotlib or altair for plotting.
"""

import pandas as pd
import altair as alt

def plot_accuracy_vs_noise(noise_levels: list, accuracies: list) -> alt.Chart:
    """
    Generates an Altair line chart showing accuracy vs noise levels.

    Args:
        noise_levels (list): List of noise levels applied to the model inputs.
        accuracies (list): Corresponding accuracy results for each noise level.

    Returns:
        alt.Chart: Altair line chart object.
    """
    df = pd.DataFrame({'Noise Level': noise_levels, 'Accuracy': accuracies})
    chart = (
        alt.Chart(df)
        .mark_line(point=True, color='blue')
        .encode(
            x='Noise Level',
            y='Accuracy'
        )
        .properties(
            title='Model Accuracy vs Noise Level',
            width=600,
            height=400
        )
    )
    return chart

def plot_accuracy_bar(accuracies_dict: dict) -> alt.Chart:
    """
    Generates a bar chart from a dictionary mapping noise levels to accuracy.

    Args:
        accuracies_dict (dict): Mapping of noise_level -> accuracy.

    Returns:
        alt.Chart: Altair bar chart object.
    """
    df = pd.DataFrame(list(accuracies_dict.items()), columns=['Noise Level', 'Accuracy'])
    chart = (
        alt.Chart(df)
        .mark_bar(color='teal')
        .encode(
            x='Noise Level:N',
            y='Accuracy:Q'
        )
        .properties(
            title='Accuracy by Noise Level',
            width=600,
            height=400
        )
    )
    return chart
