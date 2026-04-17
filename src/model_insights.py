import pandas as pd
import os
import joblib
import matplotlib.pyplot as plt

# ----------------------------
# LOAD DATA + MODEL
# ----------------------------
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

data_path = os.path.join(base_dir, "data", "customer_usage.csv")
model_path = os.path.join(base_dir, "models", "upsell_model.pkl")

df = pd.read_csv(data_path)
model = joblib.load(model_path)

# ----------------------------
# PREPARE FEATURES
# ----------------------------
df["account_type"] = df["account_type"].astype("category").cat.codes

X = df.drop(["upsell_target", "customer_id"], axis=1)

# ----------------------------
# FEATURE IMPORTANCE
# ----------------------------
importances = model.feature_importances_
features = X.columns

feat_df = pd.DataFrame({
    "feature": features,
    "importance": importances
}).sort_values(by="importance", ascending=False)

print("\n=== TOP UPSSELL DRIVERS ===")
print(feat_df)

# ----------------------------
# VISUALIZATION
# ----------------------------
plt.figure()
plt.bar(feat_df["feature"], feat_df["importance"])
plt.xticks(rotation=45)
plt.title("Feature Importance - Upsell Drivers")
plt.tight_layout()
plt.show()

# ----------------------------
# BUSINESS INSIGHT GENERATION
# ----------------------------
top_feature = feat_df.iloc[0]["feature"]

print("\n=== BUSINESS INSIGHT ===")
print(f"Key driver of upsell likelihood: {top_feature}")

if top_feature == "avg_monthly_spend":
    print("Insight: High spending customers are most likely to upgrade plans.")
elif top_feature == "data_usage_gb":
    print("Insight: Heavy data users are strong upsell candidates.")
elif top_feature == "network_quality_score":
    print("Insight: Better network experience increases upgrade likelihood.")
else:
    print("Insight: Mixed behavioral factors influence upsell decisions.")
