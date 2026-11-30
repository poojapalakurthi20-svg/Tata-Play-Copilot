
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix
)


# 1. LOAD DATA

subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")

print("Subscribers:", subscribers.shape)
print("Recharges:", recharges.shape)


# 2. FEATURE ENGINEERING

recharges["recharge_date"] = pd.to_datetime(recharges["recharge_date"])

cutoff = pd.Timestamp("2026-03-31")
start_6m = pd.Timestamp("2025-10-01")

recharges = recharges[
    recharges["recharge_date"] <= cutoff
].copy()

six_month_data = recharges[
    recharges["recharge_date"] >= start_6m
]

success_counts = (
    six_month_data[
        six_month_data["status"].str.lower() == "success"
    ]
    .groupby("subscriber_id")
    .size()
    .rename("n_success_6m")
)

failed_counts = (
    six_month_data[
        six_month_data["status"].str.lower() == "failed"
    ]
    .groupby("subscriber_id")
    .size()
    .rename("n_failed_6m")
)

last_success = (
    recharges[
        recharges["status"].str.lower() == "success"
    ]
    .groupby("subscriber_id")["recharge_date"]
    .max()
)

recency = (
    cutoff - last_success
).dt.days.rename("recency_days")

recharge_features = pd.concat(
    [success_counts, failed_counts, recency],
    axis=1
)

data = subscribers.merge(
    recharge_features,
    on="subscriber_id",
    how="left"
)

data.to_csv(
    "data/clean/subscribers_partb.csv",
    index=False
)

print("Feature creation completed:", data.shape)


# 3. REMOVE DATA LEAKAGE

# Keep a separate copy only for the leakage experiment.
data_with_leakage = data.copy()

leakage_columns = [
    "closure_request_logged",
    "next_cycle_recharge_inr"
]

data = data.drop(columns=leakage_columns)

print("\n--- LEAKAGE CHECK ---")
print("Excluded leakage columns:", leakage_columns)
print("Final model feature count:", len(
    data.drop(columns=["churned", "subscriber_id"]).columns
))


# 4. DATA SPLITTING

train_val, test = train_test_split(
    data,
    test_size=0.20,
    stratify=data["churned"],
    random_state=42
)

train, validation = train_test_split(
    train_val,
    test_size=0.25,
    stratify=train_val["churned"],
    random_state=42
)

print("\nTraining:", train.shape)
print("Validation:", validation.shape)
print("Test:", test.shape)


# 5. PREPARE FEATURES

X_train = train.drop(columns=["churned", "subscriber_id"])
y_train = train["churned"]

X_val = validation.drop(columns=["churned", "subscriber_id"])
y_val = validation["churned"]

X_test = test.drop(columns=["churned", "subscriber_id"])
y_test = test["churned"]


# 6. PREPROCESSING

numeric_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    exclude=["number"]
).columns.tolist()

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

print("\nPreprocessing created!")


# 6A. LEAKAGE EXPERIMENT
# Uses training and validation rows only.
# Test rows are not used in this experiment.

X_train_leak = data_with_leakage.loc[train.index].drop(
    columns=["churned", "subscriber_id"]
)

X_val_leak = data_with_leakage.loc[validation.index].drop(
    columns=["churned", "subscriber_id"]
)

leak_numeric = X_train_leak.select_dtypes(
    include=["number"]
).columns.tolist()

leak_categorical = X_train_leak.select_dtypes(
    exclude=["number"]
).columns.tolist()

leak_preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, leak_numeric),
    ("cat", categorical_pipeline, leak_categorical)
])

leak_pipeline = Pipeline([
    ("preprocessing", leak_preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

leak_pipeline.fit(X_train_leak, y_train)
leak_predictions = leak_pipeline.predict(X_val_leak)

clean_pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

clean_pipeline.fit(X_train, y_train)
clean_predictions = clean_pipeline.predict(X_val)

print("\n--- LEAKAGE EXPERIMENT ---")
print("Validation F1 WITH leakage:",
      round(f1_score(y_val, leak_predictions), 4))
print("Validation F1 WITHOUT leakage:",
      round(f1_score(y_val, clean_predictions), 4))
print("Final model excludes both leakage columns.")


# 7. TRAIN BASELINE MODELS

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42)
}

results = []

for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_val)

    accuracy = accuracy_score(y_val, predictions)
    f1 = f1_score(y_val, predictions)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "F1 Score": f1
    })

    print("\n", name)
    print("Accuracy:", round(accuracy, 4))
    print("F1 Score:", round(f1, 4))


# 8. MODEL COMPARISON

results_df = pd.DataFrame(results)

print("\n--- MODEL COMPARISON ---")
print(results_df.sort_values("F1 Score", ascending=False))


# 9. CROSS VALIDATION

lr_pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

cv_scores = cross_val_score(
    lr_pipeline,
    X_train,
    y_train,
    cv=5,
    scoring="f1"
)

print("\n--- 5-FOLD CROSS VALIDATION ---")
print("Scores:", cv_scores)
print("Mean F1 Score:", round(cv_scores.mean(), 4))
print("Standard Deviation:", round(cv_scores.std(), 4))


# 10. HYPERPARAMETER TUNING

print("\nStarting hyperparameter tuning...")

tuning_pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

param_grid = {
    "model__C": [0.01, 0.1, 1, 10, 100],
    "model__class_weight": [None, "balanced"]
}

grid_search = GridSearchCV(
    tuning_pipeline,
    param_grid,
    cv=5,
    scoring="f1",
    n_jobs=-1,
    return_train_score=True
)

grid_search.fit(X_train, y_train)

print("\n--- HYPERPARAMETER TUNING ---")
print("Grid combinations:", len(param_grid["model__C"]) *
      len(param_grid["model__class_weight"]))
print("Best Parameters:", grid_search.best_params_)
print("Best CV F1 Score:", round(grid_search.best_score_, 4))

best_index = grid_search.best_index_
print("Best CV F1 Standard Deviation:",
      round(grid_search.cv_results_["std_test_score"][best_index], 4))

best_model = grid_search.best_estimator_

val_predictions = best_model.predict(X_val)

print("Validation Accuracy:", round(
    accuracy_score(y_val, val_predictions), 4
))

print("Validation F1 Score:", round(
    f1_score(y_val, val_predictions), 4
))


# 11. MODEL EVALUATION

print("\n--- CLASSIFICATION REPORT ---")

print(classification_report(
    y_val,
    val_predictions,
    zero_division=0
))

cm = confusion_matrix(y_val, val_predictions)

print("\n--- CONFUSION MATRIX ---")
print(cm)

print("\nEvaluation completed!")


# 12. TESTING STATUS

print("\nTest dataset is ready:", X_test.shape)


# 13. FINAL TEST EVALUATION
# Test set is used only after model selection.

test_predictions = best_model.predict(X_test)

test_accuracy = accuracy_score(y_test, test_predictions)
test_f1 = f1_score(y_test, test_predictions)
test_precision = precision_score(
    y_test, test_predictions, zero_division=0
)
test_recall = recall_score(
    y_test, test_predictions, zero_division=0
)

print("\n--- FINAL TEST RESULTS ---")
print("Test Accuracy:", round(test_accuracy, 4))
print("Test F1 Score:", round(test_f1, 4))
print("Test Precision:", round(test_precision, 4))
print("Test Recall:", round(test_recall, 4))

print("\nTest Classification Report:")
print(classification_report(
    y_test,
    test_predictions,
    zero_division=0
))

print("\nTest Confusion Matrix:")
print(confusion_matrix(y_test, test_predictions))

print("\nFinal test evaluation completed!")


# 14. SAVE THE FINAL MODEL

Path("outputs").mkdir(exist_ok=True)

joblib.dump(best_model, "outputs/churn_model.joblib")

print("\nModel saved successfully to outputs/churn_model.joblib!")


# 15. SAVE TEST SCORES

test_scores = pd.DataFrame([{
    "Model": "Logistic Regression (Tuned)",
    "Accuracy": test_accuracy,
    "F1 Score": test_f1,
    "Precision": test_precision,
    "Recall": test_recall
}])

test_scores.to_csv("outputs/test_scores.csv", index=False)

print("\nTest scores saved to outputs/test_scores.csv!")
