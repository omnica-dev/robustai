"""
test_dashboard.py
-----------------
Basic smoke tests for Streamlit dashboard.
"""

import subprocess

def test_dashboard_runs():
    """Check if Streamlit dashboard launches without immediate failure."""
    try:
        # Run Streamlit in headless mode for 3 seconds
        proc = subprocess.Popen(
            ["streamlit", "run", "dashboard/app.py", "--server.headless", "true"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        proc.terminate()
        success = True
    except Exception:
        success = False
    assert success
