#!/usr/bin/env python3
# =============================================================
# Model 11: Food Healthiness Scorer
# File: run_food_health_scorer.py
# =============================================================
# What it does:
#   Takes 5 numerical features as input and outputs
#   a score from 0.0 to 1.0.
#   - Score < 0.5 → UNHEALTHY 🍔
#   - Score ≥ 0.5 → HEALTHY 🥗
#
# Input features (features[0..4]):
#   [0] sugar_inv (1-sugar_g/50)
#   [1] sodium_inv (1-sodium_mg/2300)
#   [2] protein_norm (protein_g/50)
#   [3] fiber_norm (fiber_g/25)
#   [4] vitamin_density (0.0-1.0)
#
# Run:  py run_food_health_scorer.py
# Dep:  pip install onnxruntime numpy
# =============================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), "food_health_scorer.onnx")

# ─── Load the model once at startup ───
print(f"\nLoading food_health_scorer.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model loaded successfully!\n")

def predict(features: list) -> dict:
    """
    Run inference on the model.

    Args:
        features: list of 5 float values

    Returns:
        dict with keys: score, label, confidence
    """
    # Shape the input as [1, 5] — one row, 5 columns
    x = np.array([features], dtype=np.float32)

    # Run model inference
    output = session.run(None, {"features": x})
    score = float(output[0][0][0])

    # Interpret the score
    if score >= 0.5:
        label = "HEALTHY 🥗"
    else:
        label = "UNHEALTHY 🍔"

    confidence = score if score >= 0.5 else 1 - score
    bar = "█" * int(confidence * 20) + "░" * (20 - int(confidence * 20))

    return {"score": score, "label": label, "confidence": confidence, "bar": bar}


def display(result: dict, features: list, sample_label: str = ""):
    print("-" * 60)
    if sample_label:
        print(f"  Sample     : {sample_label}")
    print(f"  Features   : {features}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()


def run_demos():
    """Run built-in demo examples."""
    print("=" * 60)
    print(f"  Food Healthiness Scorer — Demo Examples")
    print("=" * 60)
    samples = [
    {"label": "Healthy salad", "values": [0.9, 0.8, 0.4, 0.6, 0.9], "expected": "HEALTHY"},
    {"label": "Junk food", "values": [0.1, 0.2, 0.1, 0.0, 0.0], "expected": "UNHEALTHY"},
    {"label": "Balanced meal", "values": [0.7, 0.6, 0.5, 0.4, 0.6], "expected": "HEALTHY"},
    ]
    for s in samples:
        result = predict(s["values"])
        display(result, s["values"], s["label"])


def run_interactive():
    """Interactive mode: type your own feature values."""
    print("\n✏️  Interactive Mode")
    print("   Enter 5 feature values separated by commas.")
    print("   Features: sugar_inv, sodium_inv, protein_norm, fiber_norm, vitamin_density\n")
    print("   Type 'quit' to exit.\n")

    while True:
        raw = input("   Features: ").strip()
        if raw.lower() in ("quit", "exit", "q"):
            print("\n👋 Goodbye!")
            break
        if not raw:
            continue
        try:
            values = [float(x.strip()) for x in raw.split(",")]
            if len(values) != 5:
                print(f"   ⚠️  Please enter exactly 5 values.\n")
                continue
            result = predict(values)
            display(result, values)
        except ValueError:
            print("   ⚠️  Please enter only numbers separated by commas.\n")


if __name__ == "__main__":
    run_demos()
    run_interactive()
