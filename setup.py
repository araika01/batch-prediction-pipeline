import sqlite3 
import numpy as np 
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib

print("Training model...")
data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, test_size=0.2)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
joblib.dump(model, "model.joblib")
print(f"Model saved. Accuracy: {model.score(X_test, y_test):.2%}")

print("Creating database and adding samples...")
conn = sqlite3.connect('ml_data.db')
cursor = conn.cursor()

cursor.execute('''CREATE TABLE IF NOT EXISTS input_data (
    id INTEGER PRIMARY KEY, 
    feature_1 REAL, feature_2 REAL, feature_3 REAL, feature_4 REAL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')

cursor.execute('''CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY, input_data_id INTEGER, prediction REAL,
    prediction_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')


for i, sample in enumerate(data.data[:10]):
    cursor.execute('INSERT INTO input_data (feature_1, feature_2, feature_3, feature_4) VALUES (?, ?, ?, ?)',
                   (sample[0], sample[1], sample[2], sample[3]))

conn.commit()
conn.close()
print("Database ready. 10 samples added.")
print("\nNow run:")
print("  python batch_predictor.py  (or)")
print("  docker-compose up -d")
