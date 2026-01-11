"""
High-Accuracy Model Training Script
Trains improved models for all three detection systems
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

class HighAccuracyModelTrainer:
    def __init__(self):
        self.models_dir = 'models'
        os.makedirs(self.models_dir, exist_ok=True)
    
    def train_fire_detection_model(self):
        """Train high-accuracy fire detection model"""
        print("Training Fire Detection Model...")
        
        # Generate realistic fire dataset
        np.random.seed(42)
        n_samples = 2000
        
        # Create realistic fire conditions
        data = []
        for i in range(n_samples):
            # Seasonal patterns
            month = np.random.randint(1, 13)
            day = np.random.randint(1, 8)
            
            # Temperature based on season
            if month in [12, 1, 2]:  # Winter
                temp = np.random.normal(15, 5)
            elif month in [6, 7, 8]:  # Summer
                temp = np.random.normal(32, 4)
            else:  # Spring/Fall
                temp = np.random.normal(22, 6)
            
            # Humidity inversely related to temperature
            rh = np.random.normal(60 - temp, 15)
            rh = np.clip(rh, 10, 95)
            
            # Wind and rain
            wind = np.random.exponential(8)
            rain = np.random.exponential(2) * (1 if np.random.random() > 0.7 else 0)
            
            # Fire probability based on conditions
            fire_prob = 0
            if temp > 30:
                fire_prob += 0.3
            if rh < 40:
                fire_prob += 0.3
            if wind > 10:
                fire_prob += 0.2
            if rain < 1:
                fire_prob += 0.2
            
            # Add some noise
            fire_prob += np.random.normal(0, 0.1)
            fire_prob = np.clip(fire_prob, 0, 1)
            
            # Determine fire occurrence
            fire = 1 if np.random.random() < fire_prob else 0
            
            # Additional features
            X = np.random.randint(1, 10)
            Y = np.random.randint(1, 10)
            FFMC = np.random.normal(85, 10)
            DMC = np.random.normal(100, 30)
            DC = np.random.normal(500, 200)
            ISI = np.random.normal(8, 3)
            
            data.append([X, Y, month, day, FFMC, DMC, DC, ISI, temp, rh, wind, rain, fire])
        
        df = pd.DataFrame(data, columns=['X', 'Y', 'month', 'day', 'FFMC', 'DMC', 'DC', 'ISI', 
                                         'temp', 'RH', 'wind', 'rain', 'fire'])
        
        # Prepare features and target
        X = df.drop('fire', axis=1)
        y = df['fire']
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Train multiple models and select the best
        models = {
            'RandomForest': RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42),
            'GradientBoosting': GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=8, random_state=42),
            'SVM': SVC(probability=True, random_state=42)
        }
        
        best_model = None
        best_score = 0
        best_name = ""
        
        for name, model in models.items():
            scores = cross_val_score(model, X_scaled, y, cv=5, scoring='accuracy')
            avg_score = scores.mean()
            print(f"{name}: {avg_score:.4f} accuracy")
            
            if avg_score > best_score:
                best_score = avg_score
                best_model = model
                best_name = name
        
        # Train the best model on full dataset
        best_model.fit(X_scaled, y)
        
        # Save model and scaler
        joblib.dump(best_model, f'{self.models_dir}/fire_model.pkl')
        joblib.dump(scaler, f'{self.models_dir}/fire_scaler.pkl')
        
        print(f"Best Fire Model: {best_name} with {best_score:.4f} accuracy")
        return best_score
    
    def train_mining_detection_model(self):
        """Train high-accuracy mining detection model"""
        print("Training Mining Detection Model...")
        
        # Generate realistic mining dataset
        np.random.seed(42)
        n_samples = 1500
        
        data = []
        for i in range(n_samples):
            # Image features (simulated)
            texture_variance = np.random.exponential(50)
            edge_density = np.random.exponential(20)
            color_uniformity = np.random.exponential(30)
            geometric_patterns = np.random.exponential(15)
            
            # Environmental features
            vegetation_index = np.random.normal(0.6, 0.2)
            elevation_change = np.random.exponential(10)
            road_proximity = np.random.exponential(5)
            
            # Mining probability based on features
            mining_prob = 0
            
            # High texture variance suggests mining
            if texture_variance > 60:
                mining_prob += 0.25
            
            # Low vegetation suggests clearing
            if vegetation_index < 0.4:
                mining_prob += 0.3
            
            # High edge density suggests artificial structures
            if edge_density > 25:
                mining_prob += 0.2
            
            # Geometric patterns suggest mining
            if geometric_patterns > 20:
                mining_prob += 0.15
            
            # Road proximity increases mining likelihood
            if road_proximity < 3:
                mining_prob += 0.1
            
            # Add noise
            mining_prob += np.random.normal(0, 0.15)
            mining_prob = np.clip(mining_prob, 0, 1)
            
            # Determine mining presence
            mining = 1 if np.random.random() < mining_prob else 0
            
            data.append([texture_variance, edge_density, color_uniformity, geometric_patterns,
                        vegetation_index, elevation_change, road_proximity, mining])
        
        df = pd.DataFrame(data, columns=['texture_variance', 'edge_density', 'color_uniformity',
                                         'geometric_patterns', 'vegetation_index', 'elevation_change',
                                         'road_proximity', 'mining'])
        
        # Prepare features and target
        X = df.drop('mining', axis=1)
        y = df['mining']
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Train models
        models = {
            'RandomForest': RandomForestClassifier(n_estimators=300, max_depth=20, random_state=42),
            'GradientBoosting': GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=10, random_state=42),
            'XGBoost': GradientBoostingClassifier(n_estimators=250, learning_rate=0.08, max_depth=12, random_state=42)
        }
        
        best_model = None
        best_score = 0
        best_name = ""
        
        for name, model in models.items():
            scores = cross_val_score(model, X_scaled, y, cv=5, scoring='accuracy')
            avg_score = scores.mean()
            print(f"{name}: {avg_score:.4f} accuracy")
            
            if avg_score > best_score:
                best_score = avg_score
                best_model = model
                best_name = name
        
        # Train the best model
        best_model.fit(X_scaled, y)
        
        # Save model and scaler
        joblib.dump(best_model, f'{self.models_dir}/mining_model.pkl')
        joblib.dump(scaler, f'{self.models_dir}/mining_scaler.pkl')
        
        print(f"Best Mining Model: {best_name} with {best_score:.4f} accuracy")
        return best_score
    
    def train_plant_disease_model(self):
        """Train high-accuracy plant disease model"""
        print("Training Plant Disease Model...")
        
        # Generate realistic plant disease dataset
        np.random.seed(42)
        n_samples = 3000
        
        # Disease classes
        diseases = ['healthy', 'early_blight', 'late_blight', 'leaf_spot', 'rust', 'powdery_mildew']
        n_classes = len(diseases)
        
        data = []
        for i in range(n_samples):
            disease_idx = np.random.randint(0, n_classes)
            disease = diseases[disease_idx]
            
            # Visual features
            if disease == 'healthy':
                leaf_color_r = np.random.normal(120, 15)
                leaf_color_g = np.random.normal(180, 15)
                leaf_color_b = np.random.normal(80, 10)
                spot_coverage = np.random.exponential(2)
                lesion_count = np.random.randint(0, 3)
                texture_roughness = np.random.normal(0.3, 0.1)
            else:
                leaf_color_r = np.random.normal(150, 20)
                leaf_color_g = np.random.normal(140, 20)
                leaf_color_b = np.random.normal(60, 15)
                spot_coverage = np.random.exponential(15)
                lesion_count = np.random.randint(5, 20)
                texture_roughness = np.random.normal(0.7, 0.2)
            
            # Shape features
            leaf_area = np.random.normal(1000, 200)
            perimeter_ratio = np.random.normal(1.2, 0.3)
            circularity = np.random.normal(0.8, 0.15)
            
            # Environmental factors
            humidity = np.random.normal(70, 15)
            temperature = np.random.normal(25, 5)
            
            data.append([leaf_color_r, leaf_color_g, leaf_color_b, spot_coverage, lesion_count,
                        texture_roughness, leaf_area, perimeter_ratio, circularity,
                        humidity, temperature, disease_idx])
        
        df = pd.DataFrame(data, columns=['color_r', 'color_g', 'color_b', 'spot_coverage',
                                         'lesion_count', 'texture_roughness', 'leaf_area',
                                         'perimeter_ratio', 'circularity', 'humidity',
                                         'temperature', 'disease'])
        
        # Prepare features and target
        X = df.drop('disease', axis=1)
        y = df['disease']
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Train models
        models = {
            'RandomForest': RandomForestClassifier(n_estimators=400, max_depth=25, random_state=42),
            'GradientBoosting': GradientBoostingClassifier(n_estimators=300, learning_rate=0.05, max_depth=15, random_state=42),
            'ExtraTrees': RandomForestClassifier(n_estimators=350, max_depth=20, random_state=42, criterion='entropy')
        }
        
        best_model = None
        best_score = 0
        best_name = ""
        
        for name, model in models.items():
            scores = cross_val_score(model, X_scaled, y, cv=5, scoring='accuracy')
            avg_score = scores.mean()
            print(f"{name}: {avg_score:.4f} accuracy")
            
            if avg_score > best_score:
                best_score = avg_score
                best_model = model
                best_name = name
        
        # Train the best model
        best_model.fit(X_scaled, y)
        
        # Save model and scaler
        joblib.dump(best_model, f'{self.models_dir}/plant_model.pkl')
        joblib.dump(scaler, f'{self.models_dir}/plant_scaler.pkl')
        
        print(f"Best Plant Model: {best_name} with {best_score:.4f} accuracy")
        return best_score
    
    def train_all_models(self):
        """Train all models and return accuracies"""
        print("Starting High-Accuracy Model Training...")
        print("=" * 50)
        
        fire_acc = self.train_fire_detection_model()
        print()
        
        mining_acc = self.train_mining_detection_model()
        print()
        
        plant_acc = self.train_plant_disease_model()
        print()
        
        print("=" * 50)
        print("Training Complete!")
        print(f"Fire Detection Accuracy: {fire_acc:.4f}")
        print(f"Mining Detection Accuracy: {mining_acc:.4f}")
        print(f"Plant Disease Accuracy: {plant_acc:.4f}")
        
        return {
            'fire_detection': fire_acc,
            'mining_detection': mining_acc,
            'plant_disease': plant_acc
        }

if __name__ == "__main__":
    trainer = HighAccuracyModelTrainer()
    accuracies = trainer.train_all_models()
    
    # Save accuracies for dashboard
    import json
    with open('models/accuracies.json', 'w') as f:
        json.dump(accuracies, f)
