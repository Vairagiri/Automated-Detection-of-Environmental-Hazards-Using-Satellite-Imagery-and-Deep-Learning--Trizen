# Integrated ML Platform

A comprehensive machine learning platform that combines three powerful models for environmental and agricultural monitoring:

## 🚀 Features

### 🔥 Fire Detection
- Predicts forest fire occurrences based on environmental conditions
- Uses Support Vector Machine (SVM) with 61.54% accuracy
- Analyzes temperature, humidity, wind speed, rainfall, and temporal factors
- Provides risk assessment and safety recommendations

### ⛏️ Illegal Mining Detection  
- Detects illegal mining activities from satellite imagery
- Combines ResNet50 feature extraction with XGBoost classification
- Achieves 96% accuracy on satellite image analysis
- Uses SLIC superpixel segmentation for detailed analysis
- Provides risk assessment and regulatory recommendations

### 🌿 Plant Disease Detection
- Identifies plant diseases from leaf images
- Uses TensorFlow Lite model optimized for mobile deployment
- Supports 38 different disease classes across multiple plant species
- Provides symptoms, management strategies, and treatment recommendations
- ~85% accuracy on disease classification

## 🏗️ Architecture

```
Integrated-ML-Platform/
├── app.py                 # Main Flask application
├── modules/               # ML model modules
│   ├── __init__.py
│   ├── fire_detection.py  # Fire detection module
│   ├── mining_detection.py # Mining detection module
│   └── plant_disease.py   # Plant disease module
├── templates/             # HTML templates
│   ├── index.html         # Main dashboard
│   ├── fire_detection.html
│   ├── mining_detection.html
│   └── plant_disease.html
├── uploads/              # File upload directory
├── models/               # Trained model storage
├── requirements.txt      # Python dependencies
└── README.md            # This file
```

## 🛠️ Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd Integrated-ML-Platform
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   
   # Windows
   venv\Scripts\activate
   
   # macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Create necessary directories**
   ```bash
   mkdir uploads models
   ```

## 🚀 Running the Application

1. **Start the Flask server**
   ```bash
   python app.py
   ```

2. **Access the application**
   - Open your web browser and go to `http://localhost:5000`
   - The main dashboard will show all three ML models

## 📊 Model Details

### Fire Detection Model
- **Algorithm**: Support Vector Machine (SVM)
- **Dataset**: UCI Forest Fires Dataset (517 instances, 13 attributes)
- **Features**: Temperature, humidity, wind speed, rainfall, month, day, and fire weather indices
- **Accuracy**: 61.54%
- **Input**: Environmental parameters via web form
- **Output**: Fire probability, risk level, and safety recommendations

### Illegal Mining Detection Model
- **Feature Extraction**: ResNet50 (2048 features per image)
- **Classifier**: XGBoost
- **Image Processing**: SLIC superpixel segmentation
- **Accuracy**: 96%
- **Input**: Satellite images (JPG, PNG, GIF)
- **Output**: Mining detection confidence, risk assessment, segment analysis

### Plant Disease Detection Model
- **Model**: TensorFlow Lite (mobile-optimized)
- **Disease Classes**: 38 different conditions
- **Plant Species**: Apple, Cherry, Corn, Grape, Peach, Pepper, Potato, Tomato, and more
- **Accuracy**: ~85%
- **Input**: Plant leaf images
- **Output**: Disease identification, symptoms, management strategies, treatment recommendations

## 🔧 API Endpoints

### Fire Detection
- `POST /api/fire-predict` - Predict fire risk from environmental data
- `GET /fire-detection` - Fire detection web interface

### Mining Detection
- `POST /api/mining-detect` - Detect illegal mining from satellite images
- `GET /mining-detection` - Mining detection web interface

### Plant Disease
- `POST /api/plant-disease` - Detect plant diseases from leaf images
- `GET /plant-disease` - Plant disease detection web interface

### Dashboard
- `GET /` - Main dashboard
- `GET /api/dashboard-stats` - Platform statistics

## 📝 Usage Examples

### Fire Detection API
```json
POST /api/fire-predict
{
  "temp": 25.5,
  "RH": 45,
  "wind": 12.3,
  "rain": 0.0,
  "month": 8,
  "day": 3
}
```

Response:
```json
{
  "prediction": {
    "fire_detected": false,
    "probability": 0.23,
    "risk_level": "Low",
    "recommendation": "Normal fire monitoring procedures."
  },
  "timestamp": "2024-01-15T10:30:00",
  "model_used": "SVM (Best performing)"
}
```

### Mining Detection API
```bash
curl -X POST -F "image=@satellite.jpg" http://localhost:5000/api/mining-detect
```

### Plant Disease API
```bash
curl -X POST -F "image=@leaf.jpg" http://localhost:5000/api/plant-disease
```

## 🎯 Key Features

- **Unified Interface**: Single platform for all three ML models
- **Real-time Processing**: Fast inference for all models
- **User-friendly Web Interface**: Intuitive design with drag-and-drop support
- **Comprehensive Results**: Detailed analysis with recommendations
- **Mobile Responsive**: Works on desktop and mobile devices
- **Scalable Architecture**: Modular design for easy expansion

## 🔬 Technical Stack

- **Backend**: Flask (Python)
- **Machine Learning**: scikit-learn, TensorFlow, XGBoost
- **Image Processing**: OpenCV, scikit-image, PIL
- **Frontend**: Bootstrap 5, Font Awesome, JavaScript
- **Model Formats**: Pickle, TensorFlow Lite

## 📈 Performance Metrics

| Model | Accuracy | Input Type | Processing Time |
|-------|----------|------------|-----------------|
| Fire Detection | 61.54% | Form Data | < 1 second |
| Mining Detection | 96% | Satellite Image | 2-5 seconds |
| Plant Disease | 85% | Leaf Image | 1-3 seconds |

## 🚀 Deployment

### Docker Deployment
```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 5000

CMD ["python", "app.py"]
```

### Production Considerations
- Use Gunicorn or uWSGI for production WSGI server
- Configure reverse proxy with Nginx
- Set up proper logging and monitoring
- Implement rate limiting for API endpoints
- Use HTTPS for secure communication

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project combines models from different sources:
- Fire Detection: Based on UCI Forest Fires Dataset
- Mining Detection: Custom implementation using ResNet50 + XGBoost
- Plant Disease: Based on TensorFlow Lite model

Please ensure compliance with respective model licenses when using in production.

## 🆘 Support

For issues and questions:
1. Check the documentation above
2. Review the model information sections
3. Create an issue with detailed description
4. Include error messages and system information

## 🔮 Future Enhancements

- [ ] Add more disease classes for plant detection
- [ ] Implement real-time satellite image processing
- [ ] Add historical data analysis for fire prediction
- [ ] Create mobile applications
- [ ] Add multi-language support
- [ ] Implement user authentication and usage tracking
- [ ] Add batch processing capabilities
- [ ] Integration with weather APIs for fire detection
- [ ] GIS integration for mining detection visualization

---

**Built with ❤️ combining three powerful ML models for environmental and agricultural monitoring**
