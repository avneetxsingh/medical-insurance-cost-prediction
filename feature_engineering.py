def add_features(data):
    data = data.copy()
 
    # Capture nonlinear age-related effects
    data['age_squared'] = data['age'] ** 2
 
    # Capture the interaction between BMI and smoking
    data['bmi_smoker'] = data['bmi'] * data['smoker']
 
    return data