"""
STEP 2: Feature Extraction & Pre-processing
--------------------------------------------
INPUT : step1_verified_flows.csv
OUTPUT: step2_feature_matrix.npz  (X_scaled, y, feature_names)
        step2_feature_names.json
"""

import numpy as np
import pandas as pd
import json
from sklearn.preprocessing import MinMaxScaler

print("Loading Step 1 output...")
df = pd.read_csv("../outputs/step1_verified_flows.csv", low_memory=False)
print(f"Flows received from Step 1: {len(df):,}")

y = df["binary_label"].values

# Drop non-feature columns
DROP = ["Label","label","Attack","attack","Category","Subcategory",
        "binary_label","flow_id","Flow ID","Timestamp","timestamp",
        "Src IP","Dst IP","src_ip","dst_ip","device_id",
        "sig_valid","id_on_chain","block_reason"]
X = df.drop(columns=[c for c in DROP if c in df.columns], errors="ignore")

X = X.select_dtypes(include=[np.number])

# trust_score_T is already in X (blockchain feature) — confirm
if "trust_score_T" in X.columns:
    print(f"   Blockchain trust score T included as feature")
else:
    print(f"   trust_score_T not found — check Step 1 output")

# Clean: drop >50% missing, zero variance
X = X.dropna(axis=1, thresh=int(0.5 * len(X)))
X = X.loc[:, X.std() > 0]
X.replace([float("inf"), float("-inf")], float("nan"), inplace=True)
X.fillna(X.median(), inplace=True)

# Min-Max scale [0,1]
scaler  = MinMaxScaler()
X_scaled = scaler.fit_transform(X)
feature_names = X.columns.tolist()

print(f"Feature matrix shape : {X_scaled.shape}")
print(f"Spoofed flows        : {y.sum():,}  ({y.mean()*100:.1f}%)")
print(f"Top 5 features       : {feature_names[:5]}")

# Save
np.savez("../outputs/step2_feature_matrix.npz",
         X=X_scaled, y=y)
with open("../outputs/step2_feature_names.json", "w") as f:
    json.dump(feature_names, f)

import pickle
with open("../outputs/step2_scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print(f"\n STEP 2 COMPLETE")
print(f"   → ../outputs/step2_feature_matrix.npz")
print(f"   → ../outputs/step2_feature_names.json")
print(f"   → ../outputs/step2_scaler.pkl")
