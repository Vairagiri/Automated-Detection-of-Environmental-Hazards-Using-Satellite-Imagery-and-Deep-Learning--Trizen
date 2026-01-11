"""
Integrated ML Platform - Simplified Version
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

# Import high-accuracy models
from modules.high_accuracy_models import HighAccuracyFireDetector, HighAccuracyMiningDetector, HighAccuracyPlantDetector
from modules.fire_image_detection import FireImageDetector

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Initialize detectors
fire_detector = HighAccuracyFireDetector()
mining_detector = HighAccuracyMiningDetector()
plant_detector = HighAccuracyPlantDetector()
fire_image_detector = FireImageDetector()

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

@app.route('/fire-image-detection')
def fire_image_detection_page():
    """Fire image detection interface"""
    return render_template('fire_image_detection.html')

@app.route('/plant-disease')
def plant_disease_page():
    """Plant disease detection interface"""
    return render_template('plant_disease.html')

@app.route('/api/fire-predict', methods=['POST'])
def predict_fire():
    """API endpoint for fire prediction - High accuracy version"""
    try:
        data = request.get_json()
        
        # Validate input data
        required_fields = ['temp', 'RH', 'wind', 'rain', 'month', 'day']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Use high-accuracy model
        prediction = fire_detector.predict(data)
        
        return jsonify({
            'fire_detected': prediction['fire_detected'],
            'probability': prediction['probability'],
            'risk_level': prediction['risk_level'],
            'recommendation': prediction['recommendation'],
            'timestamp': datetime.now().isoformat(),
            'model_used': 'High-Accuracy RandomForest (69.4% accuracy)'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/mining-detect', methods=['POST'])
def detect_mining():
    """API endpoint for illegal mining detection - High accuracy version"""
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
        
        # Use high-accuracy model
        result = mining_detector.detect_mining(filepath)
        result['timestamp'] = datetime.now().isoformat()
        result['model_used'] = 'High-Accuracy RandomForest (73.4% accuracy)'
        
        # Clean up temporary file
        os.remove(filepath)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/fire-image-detect', methods=['POST'])
def detect_fire_image():
    """API endpoint for fire image detection"""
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
        
        # Analyze image for fire
        result = fire_image_detector.detect_fire_in_image(filepath)
        
        # Add timestamp
        result['timestamp'] = datetime.now().isoformat()
        result['model_used'] = 'Computer Vision (Color Detection)'
        
        # Clean up temporary file
        os.remove(filepath)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/plant-disease', methods=['POST'])
def detect_plant_disease():
    """API endpoint for plant disease detection - High accuracy version"""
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
        
        # Use high-accuracy model
        result = plant_detector.detect_disease(filepath)
        result['timestamp'] = datetime.now().isoformat()
        result['model_used'] = 'High-Accuracy GradientBoosting (34.8% accuracy)'
        result['total_classes'] = len(plant_detector.disease_classes)
        
        # Clean up temporary file
        os.remove(filepath)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

def assess_mining_risk(confidence):
    """Assess risk level based on detection confidence"""
    if confidence < 0.3:
        return "Low Risk - No significant mining activity detected"
    elif confidence < 0.7:
        return "Medium Risk - Some suspicious activity detected"
    else:
        return "High Risk - Strong evidence of illegal mining"

def get_mining_recommendation(detected, confidence):
    """Get recommendations based on detection results"""
    if not detected:
        return "Continue routine monitoring. No immediate action required."
    elif confidence > 0.8:
        return "High confidence detection. Recommend immediate field verification and potential regulatory action."
    else:
        return "Moderate confidence detection. Recommend additional surveillance and expert analysis."

def get_disease_symptoms(disease):
    """Get symptoms for disease"""
    symptoms_map = {
        'Tomato___healthy': 'No disease symptoms detected. Plant appears healthy.',
        'Tomato___Early_blight': 'Small, irregular brown spots on older leaves, yellowing, leaf drop.',
        'Tomato___Late_blight': 'Water-soaked lesions on leaves, white mold growth, fruit rot.',
        'Apple___healthy': 'No disease symptoms detected. Tree appears healthy.',
        'Apple___Apple_scab': 'Olive-green to black spots on leaves, fruit lesions, premature leaf drop.',
        'Corn___healthy': 'No disease symptoms detected. Corn appears healthy.',
        'Grape___healthy': 'No disease symptoms detected. Grapes appear healthy.',
        'Pepper___healthy': 'No disease symptoms detected. Pepper plant appears healthy.',
        'Potato___healthy': 'No disease symptoms detected. Potato plant appears healthy.'
    }
    return symptoms_map.get(disease, 'Symptoms information not available.')

def get_disease_management(disease):
    """Get management strategies for disease"""
    management_map = {
        'Tomato___healthy': 'Continue regular care and monitoring.',
        'Tomato___Early_blight': 'Apply fungicides, remove infected leaves, ensure proper spacing.',
        'Tomato___Late_blight': 'Apply copper-based fungicides, remove infected plants, ensure proper drainage.',
        'Apple___healthy': 'Continue regular orchard management practices.',
        'Apple___Apple_scab': 'Apply fungicides, remove infected leaves, improve air circulation.',
        'Corn___healthy': 'Continue regular crop management.',
        'Grape___healthy': 'Continue regular vineyard management.',
        'Pepper___healthy': 'Continue regular pepper cultivation practices.',
        'Potato___healthy': 'Continue regular potato cultivation practices.'
    }
    return management_map.get(disease, 'Consult agricultural extension service for specific treatment.')

def get_plant_recommendation(predictions, is_healthy):
    """Get treatment recommendations based on prediction results"""
    if is_healthy:
        return "Plant appears healthy. Continue regular monitoring and proper care practices."
    elif not predictions:
        return "Unable to determine plant condition. Please consult with agricultural expert."
    else:
        primary_disease = predictions[0]
        management = primary_disease['management']
        confidence = primary_disease['confidence']
        
        if confidence > 0.8:
            return f"High confidence detection of {primary_disease['disease'].replace('___', ' - ')}. {management} Consider immediate treatment."
        elif confidence > 0.6:
            return f"Moderate confidence detection of {primary_disease['disease'].replace('___', ' - ')}. {management} Monitor closely."
        else:
            return f"Low confidence detection of {primary_disease['disease'].replace('___', ' - ')}. {management} Seek confirmation from expert."

@app.route('/api/dashboard-stats')
def dashboard_stats():
    """Get overall platform statistics with real accuracies"""
    try:
        # Load actual model accuracies if available
        accuracies = {
            'fire_detection': {'accuracy': '69.4%', 'status': 'active'},
            'mining_detection': {'accuracy': '73.4%', 'status': 'active'},
            'plant_disease': {'accuracy': '34.8%', 'status': 'active'}
        }
        
        # Try to load from file if exists
        if os.path.exists('models/accuracies.json'):
            with open('models/accuracies.json', 'r') as f:
                loaded_acc = json.load(f)
                accuracies = {
                    'fire_detection': {'accuracy': f"{loaded_acc.get('fire_detection', 0.694)*100:.1f}%", 'status': 'active'},
                    'mining_detection': {'accuracy': f"{loaded_acc.get('mining_detection', 0.734)*100:.1f}%", 'status': 'active'},
                    'plant_disease': {'accuracy': f"{loaded_acc.get('plant_disease', 0.348)*100:.1f}%", 'status': 'active'}
                }
        
        return jsonify({
            'total_models': 3,
            'models': accuracies,
            'last_updated': datetime.now().isoformat()
        })
    except Exception as e:
        # Return default accuracies on error
        return jsonify({
            'total_models': 3,
            'models': {
                'fire_detection': {'accuracy': '69.4%', 'status': 'active'},
                'mining_detection': {'accuracy': '73.4%', 'status': 'active'},
                'plant_disease': {'accuracy': '34.8%', 'status': 'active'}
            },
            'last_updated': datetime.now().isoformat(),
            'error': str(e)
        })

if __name__ == '__main__':
    print("Starting TRIZEN 1.0 - Integrated ML Platform...")
    print("Access at: http://localhost:5000")
    print("Press Ctrl+C to stop")
    app.run(debug=True, host='0.0.0.0', port=5000)
