from flask import Flask, jsonify, request
from flask_cors import CORS
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)
CORS(app)

df = pd.read_csv("crop_yield.csv")
regions = ['West', 'South', 'North', 'East']

le_dict = {}
df_encoded = df.copy()
categorical_cols = ['Region', 'Soil_Type', 'Crop', 'Weather_Condition']
for col in categorical_cols:
    le = LabelEncoder()
    df_encoded[col] = le.fit_transform(df_encoded[col])
    le_dict[col] = le

df_encoded['Fertilizer_Used'] = df_encoded['Fertilizer_Used'].astype(int)
df_encoded['Irrigation_Used'] = df_encoded['Irrigation_Used'].astype(int)

feature_cols = ['Region', 'Soil_Type', 'Crop', 'Rainfall_mm', 'Temperature_Celsius',
                'Fertilizer_Used', 'Irrigation_Used', 'Weather_Condition', 'Days_to_Harvest']

X = df_encoded[feature_cols]
y = df_encoded['Yield_tons_per_hectare']

model = LinearRegression()
model.fit(X, y)

dist = np.array([
    [0, 120, 200, 150],
    [120, 0, np.inf, 100],
    [200, np.inf, 0, 90],
    [150, 100, 90, 0]
])

def floyd_warshall(dist):
    n = len(dist)
    d = dist.copy()
    for k in range(n):
        for i in range(n):
            for j in range(n):
                if d[i][k] + d[k][j] < d[i][j]:
                    d[i][j] = d[i][k] + d[k][j]
    return d

shortest_paths = floyd_warshall(dist)

@app.route('/recommend-route', methods=['GET'])
def recommend_route():
    region_yields = {}
    for i, region in enumerate(regions):
        sample = X[X['Region'] == i]
        region_yields[region] = model.predict(sample).mean()

    sorted_regions = sorted(region_yields.items(), key=lambda x: x[1])
    lowest_region, lowest_val = sorted_regions[0]
    highest_region, highest_val = sorted_regions[-1]
    lowest_idx = regions.index(lowest_region)
    highest_idx = regions.index(highest_region)

    return jsonify({
        "lowest_yield_region": lowest_region,
        "lowest_yield": round(float(lowest_val), 4),
        "highest_yield_region": highest_region,
        "highest_yield": round(float(highest_val), 4),
        "recommended_route": f"{highest_region} -> {lowest_region}",
        "distance_km": float(shortest_paths[highest_idx][lowest_idx])
    })

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    try:
        for field, key in [('region', 'Region'), ('soil_type', 'Soil_Type'),
                            ('crop', 'Crop'), ('weather_condition', 'Weather_Condition')]:
            if data[field] not in le_dict[key].classes_:
                return jsonify({"error": f"Invalid {field}: '{data[field]}'"}), 400

        rainfall = float(data['rainfall_mm'])
        temperature = float(data['temperature_celsius'])
        days = float(data['days_to_harvest'])

        if not (df['Rainfall_mm'].min() <= rainfall <= df['Rainfall_mm'].max()):
            return jsonify({"error": f"Rainfall must be between {df['Rainfall_mm'].min()} and {df['Rainfall_mm'].max()} mm"}), 400
        if not (df['Temperature_Celsius'].min() <= temperature <= df['Temperature_Celsius'].max()):
            return jsonify({"error": f"Temperature must be between {df['Temperature_Celsius'].min()} and {df['Temperature_Celsius'].max()} degrees C"}), 400
        if not (df['Days_to_Harvest'].min() <= days <= df['Days_to_Harvest'].max()):
            return jsonify({"error": f"Days to Harvest must be between {df['Days_to_Harvest'].min()} and {df['Days_to_Harvest'].max()}"}), 400

        region_val = le_dict['Region'].transform([data['region']])[0]
        soil_val = le_dict['Soil_Type'].transform([data['soil_type']])[0]
        crop_val = le_dict['Crop'].transform([data['crop']])[0]
        weather_val = le_dict['Weather_Condition'].transform([data['weather_condition']])[0]

        row = pd.DataFrame([{
            'Region': region_val, 'Soil_Type': soil_val, 'Crop': crop_val,
            'Rainfall_mm': rainfall, 'Temperature_Celsius': temperature,
            'Fertilizer_Used': int(data['fertilizer_used']), 'Irrigation_Used': int(data['irrigation_used']),
            'Weather_Condition': weather_val, 'Days_to_Harvest': days
        }])

        predicted_yield = model.predict(row)[0]
        return jsonify({"predicted_yield_tons_per_hectare": round(float(predicted_yield), 4)})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route('/options', methods=['GET'])
def options():
    return jsonify({
        "regions": list(le_dict['Region'].classes_),
        "soil_types": list(le_dict['Soil_Type'].classes_),
        "crops": list(le_dict['Crop'].classes_),
        "weather_conditions": list(le_dict['Weather_Condition'].classes_),
        "rainfall_mm_range": [float(df['Rainfall_mm'].min()), float(df['Rainfall_mm'].max())],
        "temperature_range": [float(df['Temperature_Celsius'].min()), float(df['Temperature_Celsius'].max())],
        "days_to_harvest_range": [float(df['Days_to_Harvest'].min()), float(df['Days_to_Harvest'].max())]
    })

if __name__ == '__main__':
    app.run(debug=True)