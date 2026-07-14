# Coding & Solution

The core solution relies on the following key code blocks:

## Data Preprocessing
```python
features = df[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']]
labels = df['label']
scaler = StandardScaler()
X_scaled = scaler.fit_transform(features)
```

## Inference (Flask Backend)
```python
input_data = np.array([[n, p, k, temp, hum, ph, rain]])
input_scaled = scaler.transform(input_data)
pred = model.predict(input_scaled)[0]
```
The solution successfully integrates a trained Python ML model into a web environment using joblib and Flask.
