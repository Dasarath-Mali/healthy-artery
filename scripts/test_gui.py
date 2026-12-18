"""
Automated headless test for HealthyArteryApp.
Tests window instantiation, sample loading, input validation,
prediction calculation, and widget updates without blocking indefinitely.
"""

import os
import sys
sys.path.insert(0, os.path.abspath("."))

from app import HealthyArteryApp

def test_app():
    print("Initializing HealthyArteryApp...")
    app = HealthyArteryApp()
    
    # Verify title
    print(f"App Title: '{app.title()}'")
    assert app.title() == "Heart disease risk predictor"
    
    # 1. Test clicking 'Sample Values' button
    print("\n--- Testing Sample Loading ---")
    app._on_load_sample_clicked()
    for feat in ["age", "trestbps", "chol", "thalach", "oldpeak"]:
        val = app.input_entries[feat].get()
        print(f"  Field '{feat}': {val}")
        assert val != ""
        
    # 2. Test Predict with each model
    for model_name in list(app.models.keys()):
        print(f"\n--- Testing Prediction with '{model_name}' ---")
        app.model_dropdown.set(model_name)
        app._on_predict_clicked()
        
        pct_text = app.risk_pct_label.cget("text")
        badge_text = app.risk_badge.cget("text")
        badge_color = app.risk_badge.cget("fg_color")
        print(f"  Result Percentage: {pct_text}")
        print(f"  Risk Badge: {badge_text}")
        print(f"  Badge Color: {badge_color}")
        assert "%" in pct_text
        assert "RISK" in badge_text
        
    # 3. Test Invalid Input Handling
    print("\n--- Testing Input Validation ---")
    app.input_entries["age"].delete(0, "end")
    app.input_entries["age"].insert(0, "not_a_number")
    app._on_predict_clicked()
    age_err = app.error_labels["age"].cget("text")
    print(f"  Error message for invalid age: '{age_err}'")
    assert age_err != ""
    
    # 4. Test Out-of-Range Handling
    app.input_entries["age"].delete(0, "end")
    app.input_entries["age"].insert(0, "500")
    app._on_predict_clicked()
    range_err = app.error_labels["age"].cget("text")
    print(f"  Error message for out-of-range age: '{range_err}'")
    assert "Out of range" in range_err
    
    # 5. Test Clear Button
    print("\n--- Testing Clear Button ---")
    app._on_clear_clicked()
    assert app.input_entries["age"].get() == ""
    assert app.risk_pct_label.cget("text") == "-- %"
    print("  Clear verified successfully.")
    
    # Clean destruction
    app.update()
    app.destroy()
    print("\nAll GUI functional tests passed successfully!")

if __name__ == "__main__":
    test_app()

