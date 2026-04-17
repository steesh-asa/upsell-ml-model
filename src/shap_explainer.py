import pandas as pd
import os
import joblib
import shap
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
# PREPROCESSING (must match training)
# ----------------------------
df["account_type"] = df["account_type"].astype("category").cat.codes

X = df.drop(["upsell_target", "customer_id"], axis=1)

# ----------------------------
# SHAP EXPLAINER
# ----------------------------
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

# ----------------------------
# HANDLE SHAP VERSION DIFFERENCES
# ----------------------------
# Case 1: older SHAP -> list (class 0, class 1)
if isinstance(shap_values, list):
    shap_values_class = shap_values[1]
    expected_value = explainer.expected_value[1]

# Case 2: newer SHAP -> numpy array
else:
    shap_values_class = shap_values
    expected_value = explainer.expected_value

# ----------------------------
# GLOBAL EXPLANATION (FEATURE IMPACT)
# ----------------------------
print("\n=== GLOBAL FEATURE IMPORTANCE (SHAP) ===")

plt.figure()
shap.summary_plot(shap_values_class, X, show=False)
plt.title("SHAP Feature Impact on Upsell Prediction")
plt.tight_layout()
plt.show()

# ----------------------------
# SINGLE CUSTOMER EXPLANATION
# ----------------------------
index = 0  # change this to test other customers

print("\n=== SINGLE CUSTOMER EXPLANATION ===")

shap.initjs()

plt.figure()
shap.force_plot(
    expected_value,
    shap_values_class[index],
    X.iloc[index],
    matplotlib=True
)
plt.show()

# ----------------------------
# BUSINESS INTERPRETATION
# ----------------------------
# Get most influential feature for this customer
top_feature_index = abs(shap_values_class[index]).argmax()
top_feature = X.columns[top_feature_index]

print("\n=== BUSINESS INSIGHT ===")
print(f"Top driver for upsell prediction: {top_feature}")

if top_feature == "avg_monthly_spend":
    print("Insight: High revenue customers are strong upsell candidates.")
elif top_feature == "data_usage_gb":
    print("Insight: Heavy data users are likely to upgrade plans.")
elif top_feature == "network_quality_score":
    print("Insight: Better experience increases upgrade likelihood.")
elif top_feature == "tenure_months":
    print("Insight: Long-term customers are more likely to be upsold.")
else:
    print("Insight: Mixed behavioral factors influence upsell decisions.")
