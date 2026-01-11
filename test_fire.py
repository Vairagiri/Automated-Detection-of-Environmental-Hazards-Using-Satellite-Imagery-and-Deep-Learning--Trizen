"""
Simple Fire Prediction Test
"""

def predict_fire(temp, rh, wind, rain, month, day):
    """Simple fire prediction logic"""
    try:
        # Basic risk calculation
        risk_score = 0
        
        # Temperature factor
        if temp > 35:
            risk_score += 30
        elif temp > 30:
            risk_score += 20
        elif temp > 25:
            risk_score += 10
        
        # Humidity factor (lower humidity = higher risk)
        if rh < 30:
            risk_score += 25
        elif rh < 50:
            risk_score += 15
        
        # Wind factor
        if wind > 15:
            risk_score += 20
        elif wind > 10:
            risk_score += 10
        
        # Rain factor (less rain = higher risk)
        if rain == 0:
            risk_score += 15
        elif rain < 2:
            risk_score += 5
        
        # Normalize to probability
        probability = min(risk_score / 100, 1.0)
        
        # Determine risk level
        if probability < 0.3:
            risk_level = "Low"
        elif probability < 0.6:
            risk_level = "Medium"
        else:
            risk_level = "High"
        
        return {
            'fire_detected': probability > 0.5,
            'probability': probability,
            'risk_level': risk_level,
            'recommendation': get_recommendation(risk_level)
        }
    except Exception as e:
        return {
            'fire_detected': False,
            'probability': 0.1,
            'risk_level': 'Low',
            'recommendation': 'Normal monitoring required.',
            'error': str(e)
        }

def get_recommendation(risk_level):
    recommendations = {
        'Low': 'Normal fire monitoring procedures. Continue regular surveillance.',
        'Medium': 'Increased monitoring recommended. Check fire safety equipment.',
        'High': 'Immediate action required. Deploy fire monitoring resources.'
    }
    return recommendations.get(risk_level, 'Monitor conditions.')

# Test the function
if __name__ == "__main__":
    result = predict_fire(32, 25, 12, 0, 7, 3)
    print("Test Result:", result)
