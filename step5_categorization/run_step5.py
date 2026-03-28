"""
STEP 5: Categorization Based on Confidence Score
--------------------------------------------------
INPUT : step4_verdicts.npz
OUTPUT: step5_round1_results.txt
        step5_categories.csv  (ALLOW / DENY / Borderline)
        step5_trust_updates.csv  (updated T per flow)
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                              recall_score, confusion_matrix,
                              average_precision_score, classification_report)

print("Loading Step 4 output...")
data  = np.load("../outputs/step4_verdicts.npz", allow_pickle=True)
y_pred     = data["y_pred"]
y_te       = data["y_te"]
prob_test  = data["prob_test"]
best_theta = float(data["best_theta"][0])

BORDERLINE_LOW  = best_theta - 0.05
BORDERLINE_HIGH = best_theta + 0.05
ALPHA_T = 0.9   # trust EMA

print(f"Threshold θ* = {best_theta:.2f}")
print(f"Borderline zone: [{BORDERLINE_LOW:.2f}, {BORDERLINE_HIGH:.2f}]")

# ── CATEGORIZE ───────────────────────────────────────────────
categories = []
trust_updates = []

for i, (s, pred) in enumerate(zip(prob_test, y_pred)):
    if pred == 0:
        if BORDERLINE_LOW <= s <= BORDERLINE_HIGH:
            cat = "BORDERLINE"
        else:
            cat = "ALLOW"
        # Trust update: EMA upward for ALLOW
        t_new_factor = 0.9 * 1.0 + 0.1 * 1000   # simplified
    else:
        cat = "DENY"
        t_new_factor = 0.0  # zeroed on blockchain

    categories.append(cat)
    trust_updates.append({"flow_idx": i, "S": round(s,4),
                           "category": cat, "true_label": int(y_te[i])})

cat_df = pd.DataFrame(trust_updates)
print(f"\nCategorization breakdown:")
print(cat_df["category"].value_counts().to_string())

# ── ROUND 1 METRICS ─────────────────────────────────────────
acc  = accuracy_score(y_te, y_pred)
f1   = f1_score(y_te, y_pred, pos_label=1)
prec = precision_score(y_te, y_pred, pos_label=1, zero_division=0)
rec  = recall_score(y_te, y_pred, pos_label=1)
cm   = confusion_matrix(y_te, y_pred)
tn, fp, fn, tp = cm.ravel()
fpr  = fp / (fp + tn) if (fp + tn) > 0 else 0
auc  = average_precision_score(y_te, prob_test)

report = f"""
ROUND 1 RESULTS (CICIoT2023 - Device Spoofing)
================================================
Threshold θ*     : {best_theta:.2f}
Accuracy         : {acc*100:.2f}%
Precision        : {prec:.4f}
Recall           : {rec:.4f}
F1-Score         : {f1:.4f}
FPR              : {fpr*100:.2f}%
AUC-PR           : {auc:.4f}
TN={tn}  FP={fp}  FN={fn}  TP={tp}
{classification_report(y_te, y_pred, target_names=["Benign","Spoofed"])}
"""
print(report)

# ── SAVE ────────────────────────────────────────────────────
with open("../outputs/step5_round1_results.txt", "w") as f:
    f.write(report)
cat_df.to_csv("../outputs/step5_categories.csv", index=False)
np.savez("../outputs/step5_metrics_r1.npz",
         acc=acc, f1=f1, prec=prec, rec=rec, fpr=fpr, auc=auc,
         tn=tn, fp=fp, fn=fn, tp=tp)

print("STEP 5 COMPLETE")
print(f"   → ../outputs/step5_round1_results.txt")
print(f"   → ../outputs/step5_categories.csv")
