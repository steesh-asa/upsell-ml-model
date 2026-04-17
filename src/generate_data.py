import pandas as pd
import numpy as np
import os

np.random.seed(42)

n = 2000

data = pd.DataFrame({
    "customer_id": range(1, n+1),
    "account_type": np.random.choice(["prepaid", "hybrid", "postpaid"], n, p=[0.6, 0.3, 0.1]),
    "avg_monthly_spend": np.random.randint(5, 200, n),
    "data_usage_gb": np.random.randint(1, 120, n),
    "call_minutes": np.random.randint(20, 2000, n),
    "sms_count": np.random.randint(0, 500, n),
    "tenure_months": np.random.randint(1, 120, n),
    "complaints_count": np.random.randint(0, 10, n),
    "network_quality_score": np.random.randint(1, 10, n)
})

# Target logic
data["upsell_target"] = (
    (data["avg_monthly_spend"] > 80) &
    (data["data_usage_gb"] > 40) &
    (data["network_quality_score"] >= 6)
).astype(int)

# -----------------------------
# FIXED PATH HANDLING
# -----------------------------
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_dir = os.path.join(base_dir, "data")

# ensure folder exists
os.makedirs(data_dir, exist_ok=True)

file_path = os.path.join(data_dir, "customer_usage.csv")

data.to_csv(file_path, index=False)

print(f"Dataset created successfully at: {file_path}")
