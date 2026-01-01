from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import os
from database import init_db, save_forecast, save_model_state, get_latest_forecast
from models import HybridModel
from utils import preprocess_data, generate_shap_explanation, detect_waste, get_recent_actuals, get_timeseries_full, get_usage_bar

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
hybrid_model, data_scaler, last_forecast = None, None, []

@app.route('/')
def index(): return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    global hybrid_model, data_scaler
    if 'file' not in request.files or not request.files['file'].filename.endswith('.csv'):
        return jsonify({'error': 'Invalid file'}), 400
    path = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(request.files['file'].filename))
    request.files['file'].save(path)
    try:
        df = preprocess_data(path)
        hybrid_model = HybridModel()
        data_scaler = hybrid_model.fit(df['consumption'].values)
        save_model_state(hybrid_model, 'models/hybrid_model.pkl')
        return jsonify({'message': 'Model trained',
                        'samples': len(df),
                        'date_range': f"{df['timestamp'].min()} to {df['timestamp'].max()}"})
    except Exception as e: return jsonify({'error': str(e)}), 500

@app.route('/forecast', methods=['POST'])
def forecast():
    global last_forecast
    if hybrid_model is None: return jsonify({'error': 'Model not trained'}), 400
    try:
        days = request.json.get('days', 7)
        pred = hybrid_model.predict(steps=days)
        save_forecast(pred, days)
        last_forecast = pred.tolist()
        return jsonify({'predictions': last_forecast,
                        'waste_alerts': detect_waste(pred),
                        'forecast_days': days})
    except Exception as e: return jsonify({'error': str(e)}), 500

@app.route('/explain', methods=['POST'])
def explain():
    try: return jsonify(generate_shap_explanation(hybrid_model))
    except: return jsonify({'features': [], 'importance': [], 'interpretation': ''})

@app.route('/tips', methods=['GET'])
def get_tips(): 
    return jsonify([
        {"title": "Peak Hours", "description": "Shift tasks to off-peak (after 10 PM)"},
        {"title": "HVAC", "description": "Optimize AC settings by 2°C"}, 
        {"title": "Equipment", "description": "Replace old appliances"}, 
        {"title": "Lighting", "description": "Switch to LED bulbs"}, 
        {"title": "Water Heating", "description": "Lower to 49°C"}, 
        {"title": "Standby Power", "description": "Use power strips"}
    ])

@app.route('/history', methods=['GET'])
def history():
    x, y = get_recent_actuals(30)
    return jsonify({'timestamps': x, 'consumption': y, 'forecast': last_forecast})

@app.route('/all_history', methods=['GET'])
def all_history():
    x, y = get_timeseries_full()
    return jsonify({'timestamps': x, 'consumption': y})

@app.route('/usage_bar', methods=['GET'])
def usage_bar():
    labels, vals = get_usage_bar()
    return jsonify({'labels': labels, 'vals': vals})

if __name__ == '__main__':
    init_db()
    app.run(debug=False, host='0.0.0.0', port=5000)
