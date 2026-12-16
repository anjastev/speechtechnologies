
import pandas as pd
import joblib
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Load training split and extracted features
train = pd.read_csv("data/processed/MAS/splits/train.csv")
df = pd.read_csv("data/processed/MAS/mas_audio_features.csv")

# Select only samples belonging to the training set
train_features = df[df["filename"].isin(train["filename"])].copy()

# Select the 63 numerical features
feature_columns = [
    col for col in df.columns
    if col not in ["filename", "source_video", "target"]
]

X_train = train_features[feature_columns]
y_train = train_features["target"]

# Load trained SVM model
model = joblib.load("models/mas_stress_svm.joblib")

# Predict
predictions = model.predict(X_train)

print("TRAINING SET EVALUATION")
print("Number of samples:", len(train_features))
print("Accuracy:", accuracy_score(y_train, predictions))

print("\nClassification Report:")
print(classification_report(y_train, predictions))

print("Confusion Matrix:")
print(confusion_matrix(y_train, predictions))
