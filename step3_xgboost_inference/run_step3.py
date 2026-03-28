"""
STEP 3: Focal-Loss XGBoost Training & Inference
-------------------------------------------------
INPUT : step2_feature_matrix.npz, step2_feature_names.json
OUTPUT: step3_model.json
        step3_splits.npz  (train/val/test indices + probabilities)
        step3_feature_importance.csv
"""

import numpy as np
import pandas as pd
import json
import xgboost as xgb
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
ALPHA, GAMMA = 0.25, 2.0

print("Loading Step 2 output...")
data = np.load("../outputs/step2_feature_matrix.npz")
X, y = data["X"], data["y"]
with open("../outputs/step2_feature_names.json") as f:
    feature_names = json.load(f)

print(f"Feature matrix: {X.shape}  |  Labels: {y.shape}")

# ── TRAIN / VAL / TEST SPLIT (70/15/15) ─────────────────────
X_tr, X_tmp, y_tr, y_tmp = train_test_split(
    X, y, test_size=0.30, random_state=RANDOM_STATE, stratify=y)
X_val, X_te, y_val, y_te = train_test_split(
    X_tmp, y_tmp, test_size=0.50, random_state=RANDOM_STATE, stratify=y_tmp)

print(f"Train: {len(X_tr):,}  Val: {len(X_val):,}  Test: {len(X_te):,}")

# ── FOCAL LOSS ───────────────────────────────────────────────
def focal_loss_obj(predt, dtrain):
    y   = dtrain.get_label()
    p   = 1.0 / (1.0 + np.exp(-predt))
    fw  = np.where(y==1, ALPHA*(1-p)**GAMMA, (1-ALPHA)*p**GAMMA)
    g   = np.where(y==1,
                   -fw*(1-p) + GAMMA*fw*p*np.log(p+1e-8),
                    fw*p     - GAMMA*fw*(1-p)*np.log(1-p+1e-8))
    h   = np.clip(np.abs(fw * p * (1-p)), 1e-6, None)
    return g, h

dtrain = xgb.DMatrix(X_tr,  label=y_tr,  feature_names=feature_names)
dval   = xgb.DMatrix(X_val, label=y_val, feature_names=feature_names)
dtest  = xgb.DMatrix(X_te,  label=y_te,  feature_names=feature_names)

params = {
    "max_depth": 6, "eta": 0.05,
    "subsample": 0.85, "colsample_bytree": 0.80,
    "tree_method": "hist", "seed": RANDOM_STATE,
    "eval_metric": "logloss",
    "disable_default_eval_metric": 1,
}

print("\nTraining Focal-Loss XGBoost (max 500 rounds, early stop 40)...")
model = xgb.train(
    params, dtrain, num_boost_round=500,
    obj=focal_loss_obj,
    evals=[(dval, "val")],
    early_stopping_rounds=40,
    verbose_eval=50,
)
print(f"Best iteration: {model.best_iteration}")

# ── PREDICT PROBABILITIES ────────────────────────────────────
def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))
prob_val  = sigmoid(model.predict(dval))
prob_test = sigmoid(model.predict(dtest))

# ── FEATURE IMPORTANCE ───────────────────────────────────────
imp = model.get_score(importance_type="gain")
imp_df = pd.DataFrame(list(imp.items()), columns=["Feature","Gain"])
imp_df = imp_df.sort_values("Gain", ascending=False).head(15)
print("\nTop 10 features by gain:")
print(imp_df.head(10).to_string(index=False))

# ── SAVE ────────────────────────────────────────────────────
model.save_model("../outputs/step3_model.json")
np.savez("../outputs/step3_splits.npz",
         X_tr=X_tr, y_tr=y_tr,
         X_val=X_val, y_val=y_val,
         X_te=X_te, y_te=y_te,
         prob_val=prob_val,
         prob_test=prob_test)
imp_df.to_csv("../outputs/step3_feature_importance.csv", index=False)

print(f"\n STEP 3 COMPLETE")
print(f"   → ../outputs/step3_model.json")
print(f"   → ../outputs/step3_splits.npz")
print(f"   → ../outputs/step3_feature_importance.csv")
