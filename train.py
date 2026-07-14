import os
import urllib.request
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for generating figures
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Models
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB

import joblib

# Set style for plots
sns.set_theme(style="darkgrid")
plt.rcParams.update({'figure.max_open_warning': 0})

DATA_DIR = 'data'
MODELS_DIR = 'models'
IMAGES_DIR = os.path.join('static', 'images')
DATA_PATH = os.path.join(DATA_DIR, 'Crop_recommendation.csv')
DATASET_URL = 'https://raw.githubusercontent.com/Gladiator07/Harvestify/master/Data-processed/crop_recommendation.csv'

def setup_directories():
    """Ensure output directories exist."""
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(IMAGES_DIR, exist_ok=True)
    print("[OK] Directories verified/created.")

def download_dataset():
    """Download the crop recommendation dataset if it's not present."""
    if not os.path.exists(DATA_PATH):
        print(f"Downloading dataset from {DATASET_URL}...")
        try:
            urllib.request.urlretrieve(DATASET_URL, DATA_PATH)
            print("[OK] Dataset downloaded successfully.")
        except Exception as e:
            print(f"Error downloading dataset: {e}")
            raise e
    else:
        print("[OK] Dataset found locally.")

def train_and_evaluate():
    setup_directories()
    download_dataset()

    print("\n--- Preprocessing Data ---")
    df = pd.read_csv(DATA_PATH)
    
    # Clean dataset
    initial_shape = df.shape
    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)
    cleaned_shape = df.shape
    print(f"Initial shape: {initial_shape}, Cleaned shape: {cleaned_shape}")
    
    # Split features and target
    X = df.drop(columns=['label'])
    y = df['label']
    
    # Save crop distribution graph
    plt.figure(figsize=(12, 6))
    sns.countplot(data=df, x='label', order=df['label'].value_counts().index, palette='viridis')
    plt.xticks(rotation=45, ha='right')
    plt.title('Crop Distribution in Dataset')
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, 'crop_distribution.png'), dpi=150)
    plt.close()
    print("[OK] Saved crop distribution plot.")

    # Save correlation heatmap
    plt.figure(figsize=(10, 8))
    # Select numeric features for correlation
    corr_matrix = X.corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
    plt.title('Correlation Heatmap of Environmental Features')
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, 'correlation_heatmap.png'), dpi=150)
    plt.close()
    print("[OK] Saved correlation heatmap.")

    # Split dataset 80:20
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Standard scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save the scaler
    scaler_path = os.path.join(MODELS_DIR, 'scaler.joblib')
    joblib.dump(scaler, scaler_path)
    print(f"[OK] StandardScaler saved to {scaler_path}")

    # Define the 6 models
    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "K-Nearest Neighbors": KNeighborsClassifier(),
        "Logistic Regression": LogisticRegression(max_iter=1500, random_state=42),
        "Support Vector Machine": SVC(probability=True, random_state=42),
        "Gaussian Naive Bayes": GaussianNB()
    }

    results = {}
    
    print("\n--- Training and Evaluating Models ---")
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        
        results[name] = {
            "model_obj": model,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "confusion_matrix": cm
        }
        
        print(f"{name} Metrics:")
        print(f"  Accuracy : {acc:.4f}")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall   : {rec:.4f}")
        print(f"  F1 Score : {f1:.4f}")
        print("  Confusion Matrix:")
        print(cm)

    # Save accuracy comparison plot
    names = list(results.keys())
    accuracies = [results[name]['accuracy'] * 100 for name in names]
    
    plt.figure(figsize=(10, 5))
    sns.barplot(x=accuracies, y=names, palette='crest')
    plt.xlim(0, 100)
    plt.title('Model Accuracy Comparison (%)')
    plt.xlabel('Accuracy (%)')
    for index, value in enumerate(accuracies):
        plt.text(value + 1, index, f"{value:.2f}%", va='center')
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, 'model_accuracy.png'), dpi=150)
    plt.close()
    print("[OK] Saved model accuracy comparison plot.")

    # Save feature importance plot (using Random Forest)
    rf_model = results["Random Forest"]["model_obj"]
    importances = rf_model.feature_importances_
    features = X.columns
    
    plt.figure(figsize=(10, 5))
    sns.barplot(x=importances, y=features, palette='mako', order=features[np.argsort(importances)[::-1]])
    plt.title('Feature Importances (Random Forest)')
    plt.xlabel('Importance')
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, 'feature_importance.png'), dpi=150)
    plt.close()
    print("[OK] Saved feature importance plot.")

    # Select the best performing model based on accuracy
    best_model_name = max(results, key=lambda k: results[k]['accuracy'])
    best_model = results[best_model_name]['model_obj']
    best_accuracy = results[best_model_name]['accuracy']
    
    print(f"\n[WINNER] Selected: {best_model_name} with Accuracy {best_accuracy*100:.2f}%")
    
    # Save winning model
    model_path = os.path.join(MODELS_DIR, 'crop_model.joblib')
    joblib.dump(best_model, model_path)
    print(f"[OK] Winner model saved to {model_path}")
    
if __name__ == '__main__':
    train_and_evaluate()
