"""
STEP 4: Threshold Optimization & Verdict Generation
----------------------------------------------------
INPUT : step3_splits.npz
OUTPUT: step4_verdicts.npz  (y_pred, best_theta, prob_test)
        step4_threshold_search.csv
        step4_blockchain_verdicts.csv  (audit trail)
"""

import numpy as np
import pandas as pd
import json
from sklearn.metrics import f1_score, confusion_matrix

RANDOM_STATE = 42
THRESHOLD_GRID = np.round(np.arange(0.10, 0.91, 0.05), 2)

print("Loading Step 3 output...")
data = np.load("../outputs/step3_splits.npz", allow_pickle=True)
y_val      = data["y_val"]
y_te       = data["y_te"]
prob_val   = data["prob_val"]
prob_test  = data["prob_test"]
X_te       = data["X_te"]

# ── GRID SEARCH ON VALIDATION SET ───────────────────────────
print("\nGrid search over θ ∈ [0.10, 0.90]...")
search_rows = []
best_f1, best_theta = 0.0, 0.50
for theta in THRESHOLD_GRID:
    preds = (prob_val >= theta).astype(int)
    f1  = f1_score(y_val, preds, pos_label=1, zero_division=0)
    search_rows.append({"theta": theta, "val_f1": round(f1, 4)})
    if f1 > best_f1:
        best_f1, best_theta = f1, theta

print(f"Optimal θ*         = {best_theta:.2f}")
print(f"Validation F1      = {best_f1:.4f}")

# ── APPLY TO TEST SET ────────────────────────────────────────
y_pred = (prob_test >= best_theta).astype(int)

# ── BUILD BLOCKCHAIN AUDIT TRAIL ────────────────────────────
# c = [S, T, θ*] committed per flow
with open("../outputs/step2_feature_names.json") as f:
    feature_names = json.load(f)

trust_idx = feature_names.index("trust_score_T") if "trust_score_T" in feature_names else -1

audit_rows = []
for i in range(len(y_te)):
    T_val = float(X_te[i, trust_idx]) if trust_idx >= 0 else -1
    audit_rows.append({
        "flow_idx":    i,
        "S":           round(float(prob_test[i]), 4),
        "T":           round(T_val, 4),
        "theta_star":  best_theta,
        "verdict":     "DENY" if y_pred[i] == 1 else "ALLOW",
        "true_label":  int(y_te[i]),
    })

audit_df = pd.DataFrame(audit_rows)
search_df = pd.DataFrame(search_rows)

# ── SAVE ────────────────────────────────────────────────────
np.savez("../outputs/step4_verdicts.npz",
         y_pred=y_pred, y_te=y_te,
         prob_test=prob_test, best_theta=np.array([best_theta]))
audit_df.to_csv("../outputs/step4_blockchain_verdicts.csv", index=False)
search_df.to_csv("../outputs/step4_threshold_search.csv", index=False)

print(f"\n STEP 4 COMPLETE")
print(f"   → ../outputs/step4_verdicts.npz")
print(f"   → ../outputs/step4_blockchain_verdicts.csv  ({len(audit_df):,} audit entries)")
print(f"   → ../outputs/step4_threshold_search.csv")
