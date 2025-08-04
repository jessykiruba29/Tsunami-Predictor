import joblib
from preprocess import extract_features
import pandas as pd

model = joblib.load("tsunami_model.pkl")
label_encoder = joblib.load("district_encoder.pkl")  

def predict_tsunami(date_str: str, district: str) -> bool:
    features = extract_features(date_str, district)
    features["District"] = label_encoder.transform([features["District"]])[0]
    df_feat = pd.DataFrame([features])
    return bool(model.predict(df_feat)[0])

def get_predicted_dates(district: str):
    all_dates = pd.date_range(start="1980-01-01", end="2025-12-31", freq="D")
    predicted = []
    for d in all_dates:
        features = extract_features(d.strftime("%Y-%m-%d"), district)
        features["District"] = label_encoder.transform([features["District"]])[0] 
        feat = pd.DataFrame([features])
        if model.predict(feat)[0] == 1:
            predicted.append(d.strftime("%Y-%m-%d"))
    return predicted
