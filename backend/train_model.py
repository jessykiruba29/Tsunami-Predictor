import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib
from preprocess import extract_features

df = pd.read_csv("tamilnadu_tsunami_dataset.csv")

features = []
labels = []

for _, row in df.iterrows():
    feat = extract_features(row["Date"], row["District"])
    features.append(feat)
    labels.append(1 if row["Tsunami"].strip().lower() == "yes" else 0) 

X = pd.DataFrame(features)
y = pd.Series(labels)

if X['District'].dtype == object:
    le = LabelEncoder()
    feat["District"] = le.transform(feat["District"])
    X['District'] = le.fit_transform(X['District'])
    joblib.dump(le, "district_encoder.pkl")  


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

joblib.dump(model, "tsunami_model.pkl")

print("✅ Model trained and saved as tsunami_model.pkl")
