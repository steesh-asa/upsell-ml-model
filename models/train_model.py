import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# ----------------------------
# LOAD DATA
# ----------------------------
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_path = os.path.join(base_dir, "data", "customer_usage.csv")

df = pd.read_csv(data_path)

# ----------------------------
# PREPROCESSING
# ----------------------------
le = LabelEncoder()
df["account_type"] = le.fit_transform(df["account_type"])

X = df.drop(["upsell_target", "customer_id"], axis=1)
y = df["upsell_target"]

# ----------------------------
# SPLIT DATA
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------
# MODEL TRAINING
# ----------------------------
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ----------------------------
# PREDICTION
# ----------------------------
y_pred = model.predict(X_test)

# ----------------------------
# EVALUATION
# ----------------------------
acc = accuracy_score(y_test, y_pred)

print("\n=== MODEL PERFORMANCE ===")
print(f"Accuracy: {acc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ----------------------------
# SAVE MODEL
# ----------------------------
model_path = os.path.join(base_dir, "models", "upsell_model.pkl")
joblib.dump(model, model_path)

print(f"\nModel saved at: {model_path}")
