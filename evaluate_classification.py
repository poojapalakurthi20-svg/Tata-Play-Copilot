
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report

# Load original ticket data
original = pd.read_csv("data/raw/tickets.csv")

# Separate readable tickets
original["text_length"] = original["text"].fillna("").str.len()
readable = original[original["text_length"] >= 15].copy()

# Load few-shot predictions
predictions = pd.read_csv("outputs/ticket_classification_few_shot.csv")

# Reset indexes to ensure correct comparison
readable = readable.reset_index(drop=True)
predictions = predictions.reset_index(drop=True)

y_true = readable["true_category"].str.strip().str.lower()
y_pred = predictions["predicted_category"].str.strip().str.lower()

# Few-shot evaluation
accuracy = accuracy_score(y_true, y_pred)

print("\n--- FEW-SHOT EVALUATION ---")
print("Few-shot Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:\n")
print(classification_report(y_true, y_pred, zero_division=0))

# Find incorrect predictions
wrong = readable[y_true != y_pred].copy()
wrong["predicted_category"] = y_pred[y_true != y_pred].values

print("\nIncorrect Predictions:", len(wrong))

wrong.to_csv("outputs/few_shot_errors.csv", index=False)

print("Saved: outputs/few_shot_errors.csv")

# Load zero-shot predictions
zero_shot = pd.read_csv("outputs/ticket_classification.csv")
zero_shot = zero_shot.reset_index(drop=True)

zero_shot_pred = zero_shot["predicted_category"].str.strip().str.lower()

# Compare both methods
zero_shot_accuracy = accuracy_score(y_true, zero_shot_pred)

print("\n--- MODEL COMPARISON ---")
print("Zero-shot Accuracy:", round(zero_shot_accuracy * 100, 2), "%")
print("Few-shot Accuracy:", round(accuracy * 100, 2), "%")

improvement = (accuracy - zero_shot_accuracy) * 100

print("Improvement:", round(improvement, 2), "percentage points")

print("\nEvaluation completed successfully!")
