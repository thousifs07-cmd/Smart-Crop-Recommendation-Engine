# Project Executable Files

To run this project locally, two main executable scripts are provided:

1. **`train.py`**:
   - **Command:** `python train.py`
   - **Function:** Reads the CSV, trains all ML models, generates evaluation graphs in `static/images/`, and saves the best model to `models/`.

2. **`app.py`**:
   - **Command:** `python app.py`
   - **Function:** Starts the Flask web server on `http://127.0.0.1:5000`, initializes the SQLite database, and serves the web application.
