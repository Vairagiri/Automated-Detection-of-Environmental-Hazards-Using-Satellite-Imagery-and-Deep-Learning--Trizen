"""
Integrated ML Platform
Combining Fire Detection, Illegal Mining Detection, and Plant Disease Detection
"""

from flask import Flask, render_template, request, jsonify, send_file
import os
import json
import numpy as np
import pandas as pd
from werkzeug.utils import secure_filename
import tempfile
from datetime import datetime

# Import all ML modules
from modules.fire_detection import FireDetector
from modules.mining_detection import MiningDetector
from modules.plant_disease import PlantDiseaseDetector

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Initialize detectors
fire_detector = FireDetector()
mining_detector = MiningDetector()
plant_detector = PlantDiseaseDetector()

@app.route('/')
def index():
    """Main dashboard page"""
    return render_template('index.html')

@app.route('/fire-detection')
def fire_detection_page():
    """Fire detection interface"""
    return render_template('fire_detection.html')

@app.route('/mining-detection')
def mining_detection_page():
    """Mining detection interface"""
    return render_template('mining_detection.html')

@app.route('/plant-disease')
def plant_disease_page():
    """Plant disease detection interface"""
    return render_template('plant_disease.html')

@app.route('/api/fire-predict', methods=['POST'])
def predict_fire():
    """API endpoint for fire prediction"""
    try:
        data = request.get_json()
        
        # Validate input data
        required_fields = ['temp', 'RH', 'wind', 'rain', 'month', 'day']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Make prediction
        prediction = fire_detector.predict(data)
        
        return jsonify({
            'prediction': prediction,
            'timestamp': datetime.now().isoformat(),
            'model_used': 'SVM (Best performing)'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/mining-detect', methods=['POST'])
def detect_mining():
    """API endpoint for illegal mining detection"""
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Save uploaded file temporarily
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Make detection
        result = mining_detector.detect(filepath)
        
        # Clean up temporary file
        os.remove(filepath)
        
        return jsonify({
            'result': result,
            'timestamp': datetime.now().isoformat(),
            'model_used': 'ResNet50 + XGBoost'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/plant-disease', methods=['POST'])
def detect_plant_disease():
    """API endpoint for plant disease detection"""
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Save uploaded file temporarily
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Make detection
        result = plant_detector.predict(filepath)
        
        # Clean up temporary file
        os.remove(filepath)
        
        return jsonify({
            'result': result,
            'timestamp': datetime.now().isoformat(),
            'model_used': 'TensorFlow Lite'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/dashboard-stats')
def dashboard_stats():
    """Get overall platform statistics"""
    return jsonify({
        'total_models': 3,
        'models': {
            'fire_detection': {
                'accuracy': '61.54%',
                'status': 'active'
            },
            'mining_detection': {
                'accuracy': '96%',
                'status': 'active'
            },
            'plant_disease': {
                'accuracy': '85%',
                'status': 'active'
            }
        },
        'last_updated': datetime.now().isoformat()
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
