# Data Flow Diagram (DFD)

## Level 0 (Context Diagram)
- **User (Farmer)** -> Inputs Soil & Climate Data -> **OptiCrop System**
- **OptiCrop System** -> Outputs Recommended Crop & Tip -> **User (Farmer)**

## Level 1
1. **Input Collection:** User form captures N, P, K, Temp, Humidity, pH, Rainfall.
2. **Data Processing:** Flask Backend receives JSON data via AJAX.
3. **Scaling:** Data is passed through `StandardScaler`.
4. **Prediction:** Scaled data is fed into the `RandomForestClassifier`.
5. **Database Logging:** The inputs and predictions are logged to `opticrop.db`.
6. **Output:** Recommendation is sent back as a JSON response and displayed on the UI.
