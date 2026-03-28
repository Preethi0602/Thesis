"""
run_all.py  —  Run all 7 steps in sequence
Usage: python run_all.py
"""
import subprocess, sys, os

steps = [
    ("Step 1: Blockchain Identity",     "step1_blockchain_identity/run_step1.py"),
    ("Step 2: Feature Extraction",      "step2_feature_extraction/run_step2.py"),
    ("Step 3: XGBoost Inference",       "step3_xgboost_inference/run_step3.py"),
    ("Step 4: Threshold & Verdict",     "step4_threshold_verdict/run_step4.py"),
    ("Step 5: Categorization",          "step5_categorization/run_step5.py"),
    ("Step 6: Mitigation Cascade",      "step6_mitigation/run_step6.py"),
    ("Step 7: Feedback & FedAvg",       "step7_feedback_refinement/run_step7.py"),
]

for name, script in steps:
    print(f"\n{'='*60}")
    print(f"  RUNNING: {name}")
    print(f"{'='*60}")
    result = subprocess.run(
        [sys.executable, script],
        cwd=os.path.dirname(os.path.abspath(__file__)),
        capture_output=False
    )
    if result.returncode != 0:
        print(f"  ❌ {name} FAILED — stopping pipeline")
        sys.exit(1)
    print(f"  ✅ {name} done")

print("\n" + "="*60)
print("  ALL 7 STEPS COMPLETE")
print("  Results in: experiment/outputs/")
print("="*60)
