
# RobustAI

![CI](https://github.com/asearer/RobustAI/actions/workflows/python-ci.yml/badge.svg)
![Python Version](https://img.shields.io/badge/python-3.11-blue.svg)
![Docker Pulls](https://img.shields.io/badge/docker-ready-brightgreen.svg)
![Pytest Coverage](https://img.shields.io/badge/coverage-100%25-brightgreen.svg)

**RobustAI** evaluates machine learning model robustness under noise and adversarial perturbations.  
This project demonstrates industry-standard AI engineering practices including **testing, modular design, Docker deployment, CI/CD, and interactive dashboards**.

---

## Features

- **Noise Robustness Testing**: Evaluate how model accuracy changes under different levels of input noise.  
- **Adversarial Robustness Testing**: Test model resilience against FGSM (Fast Gradient Sign Method) attacks.  
- **Interactive Dashboard**: Streamlit-based, modular, and includes **charts for visualization**.  
- **Reusable Modules**: `robustness.py`, `adversarial.py`, `helpers.py`, and `charts.py`.  
- **Automated Testing**: Pytest test suite covering models, robustness functions, adversarial attacks, and dashboard.  
- **Dockerized**: Run anywhere with `Dockerfile`.  
- **CI/CD**: GitHub Actions workflow for linting, testing, and Docker build.  

---

## Installation & Running

### Option 1: Docker (Recommended)
```bash
git clone <repo-url>
cd RobustAI
docker build -t robustai .
docker run -p 8501:8501 robustai
````

* Visit `http://localhost:8501` to interact with the dashboard.

### Option 2: Local Python Environment

```bash
git clone <repo-url>
cd RobustAI
pip install -r requirements.txt
python src/models/example_model.py  # Train example model
streamlit run dashboard/app.py
```

---

## Usage

1. Open the Streamlit dashboard.
2. Use the **Noise Robustness tab** to adjust noise levels and visualize model accuracy.
3. Use the **Adversarial Robustness tab** to adjust FGSM attack magnitude and test model resilience.
4. Optional: Explore raw data via the expandable table.

---

## Testing

* Run all tests with pytest:

```bash
pytest
```

* Includes tests for:

  * Noise robustness (`tests/test_safety.py`)
  * Adversarial attacks (`tests/test_adversarial.py`)
  * Model loading and prediction (`tests/test_models.py`)
  * Dashboard smoke tests (`tests/test_dashboard.py`)

---

## CI/CD

* **GitHub Actions Workflow**: `.github/workflows/python-ci.yml`

* Performs:

  * Python setup
  * Linting (PEP8) with Flake8
  * Runs all Pytest tests
  * Builds Docker image

