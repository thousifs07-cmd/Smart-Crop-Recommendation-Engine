import os
import sqlite3
from datetime import datetime
from flask import Flask, request, jsonify, render_template, Response
import joblib
import numpy as np

app = Flask(__name__)

# Constants
MODEL_PATH = os.path.join('models', 'crop_model.joblib')
SCALER_PATH = os.path.join('models', 'scaler.joblib')
DB_PATH = 'opticrop.db'

# Mapping of crops to professional agricultural farming tips
FARMING_TIPS = {
    "rice": "Rice requires continuous flooding (5-10 cm standing water) and clayey soil for maximum yields. Optimize nitrogen applications.",
    "maize": "Maize is a heavy feeder. Ensure well-drained loamy soil and apply organic manure during vegetative stages.",
    "chickpea": "Chickpea is a pulse crop. It requires light, well-aerated sandy loam soil. Avoid excessive nitrogen fertilizer.",
    "kidneybeans": "Kidney beans require mild temperatures and consistent but moderate watering. Keep soil loose and well-aerated.",
    "pigeonpeas": "Pigeonpea is highly drought-tolerant. Ensure good drainage as it is sensitive to waterlogging.",
    "mothbeans": "Moth beans grow best in dry, sandy soils. Extremely heat resistant, requiring minimal irrigation.",
    "mungbean": "Mungbeans are fast-maturing (60-70 days). Suitable as a rotation crop to restore soil nitrogen.",
    "blackgram": "Black gram thrives in hot, humid climates. Ensure heavy loam soils with moderate rainfall.",
    "lentil": "Lentil is a cool-season crop. Keep soil moisture low to moderate. Extremely sensitive to waterlogging.",
    "pomegranate": "Pomegranate requires hot, dry climates during fruit development. Ensure well-drained deep soil.",
    "banana": "Bananas are nutrient-hungry. Maintain high soil organic matter, warm temperature, and frequent watering.",
    "mango": "Mango trees require dry weather during flowering. Prune annually to encourage new shoots and fruit production.",
    "grapes": "Grapes require support structures (trellises) and regular pruning. Ensure dry climates during ripening.",
    "watermelon": "Watermelon thrives in warm sandy soils. Ensure rich organic compost and plenty of direct sunlight.",
    "muskmelon": "Muskmelon requires sandy loam soils and warm temperatures. Avoid overhead watering to prevent leaf diseases.",
    "apple": "Apples require cool winter temperatures (chill hours) and deep, fertile loam soils. Prune in dormancy.",
    "orange": "Oranges need full sun and well-drained soil. Apply nitrogen-rich citrus fertilizer regularly.",
    "papaya": "Papaya trees require rich, well-drained soil and warm conditions. Avoid water standing around the roots.",
    "coconut": "Coconut palms thrive in sandy, saline soils. Require high humidity, warm temperature, and abundant rainfall.",
    "cotton": "Cotton is a cash crop that requires high temperatures, moderate rainfall, and nutrient-rich deep soils.",
    "jute": "Jute requires standing water, warm humid climates, and fertile alluvial soil. Harvest at the flowering stage.",
    "coffee": "Coffee grows best under shade in cool highland regions. Ensure rich organic soils with regular rainfall."
}

def init_db():
    """Initialize SQLite database for tracking predictions."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            n REAL NOT NULL,
            p REAL NOT NULL,
            k REAL NOT NULL,
            temperature REAL NOT NULL,
            humidity REAL NOT NULL,
            ph REAL NOT NULL,
            rainfall REAL NOT NULL,
            crop TEXT NOT NULL,
            confidence REAL NOT NULL
        )
    ''')
    conn.commit()
    conn.close()

# Initialize DB on start
init_db()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Check if model and scaler exist
        if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
            return jsonify({
                "success": False,
                "error": "ML Model or Scaler not trained. Please run training script first."
            }), 500

        data = request.get_json()
        
        # Extracted variables and validation
        try:
            n = float(data.get('N'))
            p = float(data.get('P'))
            k = float(data.get('K'))
            temp = float(data.get('temperature'))
            hum = float(data.get('humidity'))
            ph = float(data.get('ph'))
            rain = float(data.get('rainfall'))
        except (TypeError, ValueError):
            return jsonify({"success": False, "error": "All inputs must be valid numeric values."}), 400

        # Boundary checks
        if not (0 <= n <= 250):
            return jsonify({'success': False, 'error': 'Nitrogen (N) must be between 0 and 250 mg/kg.'}), 400
        if not (0 <= p <= 250):
            return jsonify({'success': False, 'error': 'Phosphorus (P) must be between 0 and 250 mg/kg.'}), 400
        if not (0 <= k <= 300):
            return jsonify({'success': False, 'error': 'Potassium (K) must be between 0 and 300 mg/kg.'}), 400
        if not (-10 <= temp <= 60):
            return jsonify({'success': False, 'error': 'Temperature must be between -10°C and 60°C.'}), 400
        if not (0 <= hum <= 100):
            return jsonify({'success': False, 'error': 'Humidity must be between 0% and 100%.'}), 400
        if not (0 <= ph <= 14):
            return jsonify({'success': False, 'error': 'Soil pH must be between 0.0 and 14.0.'}), 400
        if not (0 <= rain <= 1000):
            return jsonify({'success': False, 'error': 'Rainfall must be between 0mm and 1000mm.'}), 400

        # Load models
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)

        # Scale features
        input_data = np.array([[n, p, k, temp, hum, ph, rain]])
        input_scaled = scaler.transform(input_data)

        # Run Prediction
        pred = model.predict(input_scaled)[0]
        crop_recommended = str(pred).lower()

        # Calculate Confidence Score
        confidence = 1.0
        if hasattr(model, 'predict_proba'):
            probs = model.predict_proba(input_scaled)[0]
            # Find class index
            class_idx = np.where(model.classes_ == pred)[0]
            if len(class_idx) > 0:
                confidence = float(probs[class_idx[0]])

        # Fetch matching tip
        farming_tip = FARMING_TIPS.get(crop_recommended, "Keep soil aerated, irrigate based on local moisture conditions, and test soil nutrients regularly.")

        # Log prediction to SQLite
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO predictions (timestamp, n, p, k, temperature, humidity, ph, rainfall, crop, confidence)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (timestamp, n, p, k, temp, hum, ph, rain, crop_recommended.capitalize(), confidence))
        conn.commit()
        conn.close()

        return jsonify({
            "success": True,
            "crop": crop_recommended.capitalize(),
            "confidence": round(confidence * 100, 2),
            "tip": farming_tip
        })

    except Exception as e:
        return jsonify({"success": False, "error": f"Prediction server error: {str(e)}"}), 500

@app.route('/history', methods=['GET'])
def get_history():
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM predictions ORDER BY id DESC LIMIT 20')
        rows = cursor.fetchall()
        
        history = []
        for r in rows:
            history.append({
                "id": r["id"],
                "timestamp": r["timestamp"],
                "N": r["n"],
                "P": r["p"],
                "K": r["k"],
                "temperature": r["temperature"],
                "humidity": r["humidity"],
                "ph": r["ph"],
                "rainfall": r["rainfall"],
                "crop": r["crop"],
                "confidence": round(r["confidence"] * 100, 1)
            })
        conn.close()
        return jsonify({"success": True, "history": history})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/export', methods=['GET'])
def export_csv():
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute('SELECT timestamp, n, p, k, temperature, humidity, ph, rainfall, crop, confidence FROM predictions ORDER BY id DESC')
        rows = cursor.fetchall()
        conn.close()

        csv_data = "Timestamp,Nitrogen,Phosphorus,Potassium,Temperature,Humidity,pH,Rainfall,Recommended Crop,Confidence(%)\n"
        for r in rows:
            csv_data += f"{r[0]},{r[1]},{r[2]},{r[3]},{r[4]},{r[5]},{r[6]},{r[7]},{r[8]},{round(r[9] * 100, 2)}\n"

        return Response(
            csv_data,
            mimetype="text/csv",
            headers={"Content-disposition": "attachment; filename=opticrop_predictions.csv"}
        )
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
