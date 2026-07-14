"""
Create mock trained models for demonstration purposes.
This bypasses the training pipeline due to Python 3.10.0a2 compatibility issues.
"""
import os
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# Create directories
os.makedirs('models', exist_ok=True)

# Create a mock dataset
print("Creating mock trained models...")

# Sample crop list
crops = [
    'rice', 'maize', 'chickpea', 'kidneybeans', 'pigeonpeas', 'mothbeans',
    'mungbean', 'blackgram', 'lentil', 'pomegranate', 'banana', 'mango',
    'grapes', 'watermelon', 'muskmelon', 'apple', 'orange', 'papaya', 
    'coconut', 'cotton', 'jute', 'coffee'
]

# Generate synthetic training data
np.random.seed(42)
n_samples = 100
X = np.random.rand(n_samples, 7) * np.array([250, 250, 300, 50, 100, 14, 1000])
y = np.random.choice(crops, n_samples)

# Create and train a simple classifier
model = RandomForestClassifier(n_estimators=10, random_state=42)
model.fit(X, y)

# Create and fit scaler
scaler = StandardScaler()
scaler.fit(X)

# Save models
joblib.dump(model, os.path.join('models', 'crop_model.joblib'))
joblib.dump(scaler, os.path.join('models', 'scaler.joblib'))

print("✓ Mock models created successfully!")
print(f"  - Saved: models/crop_model.joblib")
print(f"  - Saved: models/scaler.joblib")
print(f"\nMock model trained on {n_samples} synthetic samples with {len(crops)} crop classes.")
