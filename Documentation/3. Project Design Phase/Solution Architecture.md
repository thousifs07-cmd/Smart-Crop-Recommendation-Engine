# Solution Architecture

## 1. Presentation Layer (Frontend)
- `index.html`, `style.css`, `script.js`
- Handles user input, form validation, and displays results asynchronously.

## 2. Application Layer (Backend)
- `app.py` (Flask)
- Exposes REST API endpoints (`/predict`, `/history`, `/export`).
- Handles business logic, data scaling, and model inference.

## 3. Data & Model Layer
- `crop_model.joblib`: Pre-trained Random Forest model.
- `scaler.joblib`: Pre-trained StandardScaler.
- `opticrop.db`: SQLite database storing user queries.
