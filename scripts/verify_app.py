"""
Verification script for HealthyArtery desktop app and realistic sample prediction.
"""

import os
import sys
sys.path.insert(0, os.path.abspath("."))

from app import HealthyArteryApp
from src.predict import validate_input_values, predict_single_instance

def run_verification():
    print("=== STARTING HEALTHY ARTERY GUI VERIFICATION ===")
    app = HealthyArteryApp()
    print("Window title:", app.title())
    print("Loaded models:", list(app.models.keys()))

    patient_values = {
        "age": "55",
        "trestbps": "140",
        "chol": "250",
        "thalach": "150",
        "oldpeak": "1.5"
    }
    print("\nRealistic Patient Inputs:")
    for k, v in patient_values.items():
        print(f"  {k} = {v}")

    # Validate inputs
    is_valid, cleaned, errors = validate_input_values(patient_values)
    print(f"\nInput validation status: {is_valid}")
    if not is_valid:
        print("Validation errors:", errors)
        sys.exit(1)

    # Perform predictions across all 3 trained models
    print("\nPredictions Output:")
    for model_name, model in app.models.items():
        res = predict_single_instance(model, cleaned)
        prob = res["probability"]
        pct = res["risk_percentage"]
        tier = res["risk_category"]
        color = res["status_color"]
        print(f"  - [{model_name}]")
        print(f"      Risk Probability : {prob:.4f} ({pct:.1f}%)")
        print(f"      Risk Tier        : {tier}")
        print(f"      Badge Color Code : {color}")

    # Test widget assignment through GUI event
    app._on_load_sample_clicked()
    app.model_dropdown.set("XGBoost")
    app._on_predict_clicked()

    gui_pct = app.risk_pct_label.cget("text")
    gui_badge = app.risk_badge.cget("text")
    gui_color = app.risk_badge.cget("fg_color")
    gui_echo = app.echo_label.cget("text")

    print("\nGUI Widget Live State:")
    print(f"  Risk Percentage Label : {gui_pct}")
    print(f"  Risk Badge Label      : {gui_badge}")
    print(f"  Risk Badge Color      : {gui_color}")
    print(f"  Evaluated Echo        :\n{gui_echo}")

    # Clean shutdown
    app.update()
    app.destroy()
    print("\n=== VERIFICATION FINISHED SUCCESSFULLY ===")

if __name__ == "__main__":
    run_verification()
