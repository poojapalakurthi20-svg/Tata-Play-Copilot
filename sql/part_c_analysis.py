
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    r2_score,
    mean_absolute_error,
    mean_squared_error
)
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso

warnings.filterwarnings("ignore")

# ---------------------------------------------------------
# 0. PATHS AND DATA
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "clean" / "subscribers.csv"
PART_B_DATA = ROOT / "data" / "clean" / "subscribers_partb.csv"
TEST_SCORES = ROOT / "outputs" / "test_scores.csv"
MODEL_PATH = ROOT / "outputs" / "churn_model.joblib"
OUTPUT = ROOT / "outputs"

OUTPUT.mkdir(exist_ok=True)

df = pd.read_csv(DATA)

print("\nSUBSCRIBER DATA:", df.shape)
print("COLUMNS:", df.columns.tolist())

required = [
    "subscriber_id",
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr",
    "churned",
    "next_cycle_recharge_inr",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns in subscribers.csv: {missing}")

# ---------------------------------------------------------
# TASK 1: K-MEANS CLUSTERING
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("TASK 1: K-MEANS CLUSTERING")
print("=" * 60)

cluster_features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

cluster_data = df[cluster_features].copy()

cluster_scaler = StandardScaler()
X_cluster = cluster_scaler.fit_transform(cluster_data)

cluster_results = []

for k in range(2, 9):
    km = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = km.fit_predict(X_cluster)

    inertia = km.inertia_
    silhouette = silhouette_score(X_cluster, labels)

    cluster_results.append({
        "K": k,
        "Inertia": inertia,
        "Silhouette": silhouette
    })

cluster_table = pd.DataFrame(cluster_results)

print("\nK-MEANS RESULTS:")
print(cluster_table.round(4).to_string(index=False))

cluster_table.to_csv(
    OUTPUT / "kmeans_results.csv",
    index=False
)

print("""
K-MEANS INTERPRETATION:
K=8 has lower inertia than K=2 because increasing the number
of clusters allows observations to be closer to their cluster
centres, so inertia normally decreases.

K=2 has the best silhouette here because two broad groups are
more separated on average. However, the best silhouette alone
does not guarantee useful business segments. The elbow and
business usefulness also matter.

K=4 is selected to create four interpretable subscriber groups.
""")

# Select K=4 based on elbow and business interpretation.
FINAL_K = 4

kmeans = KMeans(
    n_clusters=FINAL_K,
    n_init=10,
    random_state=42
)

df["segment_id"] = kmeans.fit_predict(X_cluster)

# ---------------------------------------------------------
# TASK 2: SEGMENT PROFILE AND BUSINESS NAMES
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("TASK 2: SEGMENT PROFILES")
print("=" * 60)

profile = (
    df.groupby("segment_id")
    .agg(
        subscriber_count=("subscriber_id", "count"),
        mean_tenure=("tenure_months", "mean"),
        mean_weekly_hours=("hours_watched_per_week", "mean"),
        mean_monthly_recharge=("monthly_recharge_inr", "mean"),
        churn_rate=("churned", "mean")
    )
    .reset_index()
)

profile["churn_rate"] = profile["churn_rate"] * 100

at_risk_id = int(
    profile.loc[profile["churn_rate"].idxmax(), "segment_id"]
)

premium_id = int(
    profile.loc[
        profile["mean_monthly_recharge"].idxmax(),
        "segment_id"
    ]
)

# Assign unique names to the remaining segments.
remaining_ids = [
    int(x) for x in profile["segment_id"]
    if int(x) not in [at_risk_id, premium_id]
]

other_profiles = (
    profile[profile["segment_id"].isin(remaining_ids)]
    .sort_values("mean_weekly_hours", ascending=False)
)

segment_names = {
    at_risk_id: "At-Risk",
    premium_id: "Premium"
}

other_names = ["Engaged Viewers", "Core Subscribers"]

for sid, name in zip(other_profiles["segment_id"], other_names):
    segment_names[int(sid)] = name

profile["segment_name"] = profile["segment_id"].map(segment_names)

actions = {
    "At-Risk": "Offer personalised retention support and recharge incentives.",
    "Premium": "Provide loyalty benefits and premium plan upgrades.",
    "Engaged Viewers": "Recommend relevant content and suitable add-on packs.",
    "Core Subscribers": "Encourage regular recharges through simple loyalty offers."
}

profile["recommended_action"] = profile["segment_name"].map(actions)

print("\nSEGMENT PROFILE:")
print(profile.round(2).to_string(index=False))

profile.to_csv(
    OUTPUT / "segment_profile.csv",
    index=False
)

# Save subscriber-to-segment assignment.
df["segment_name"] = df["segment_id"].map(segment_names)

segments_output = df[
    ["subscriber_id", "segment_id", "segment_name"]
].copy()

segments_output.to_csv(
    OUTPUT / "segments.csv",
    index=False
)

print("\nSaved outputs/segments.csv")
print("Number of subscribers:", len(segments_output))

# ---------------------------------------------------------
# NEW SUBSCRIBER: MANUAL CENTROID DISTANCE
# ---------------------------------------------------------

print("\nNEW SUBSCRIBER ASSIGNMENT")

new_subscriber = pd.DataFrame([{
    "tenure_months": 4,
    "hours_watched_per_week": 15,
    "monthly_recharge_inr": 520
}])

new_scaled = cluster_scaler.transform(new_subscriber)

distances = np.linalg.norm(
    kmeans.cluster_centers_ - new_scaled,
    axis=1
)

distance_table = pd.DataFrame({
    "segment_id": range(FINAL_K),
    "segment_name": [
        segment_names[i] for i in range(FINAL_K)
    ],
    "distance": distances
}).sort_values("distance")

predicted_segment = int(kmeans.predict(new_scaled)[0])
nearest_segment = int(distance_table.iloc[0]["segment_id"])

print("\nDistances to all centroids:")
print(distance_table.to_string(index=False))

print("\nNearest segment by hand:", nearest_segment)
print("Nearest segment name:", segment_names[nearest_segment])
print("KMeans predict result:", predicted_segment)

assert nearest_segment == predicted_segment, (
    "Manual centroid calculation and KMeans prediction do not agree."
)

# ---------------------------------------------------------
# TASK 3A: CORRELATION MATRIX
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("TASK 3A: CORRELATION AND COLLINEARITY")
print("=" * 60)

correlation_features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

corr_matrix = df[correlation_features].corr()

print("\nCORRELATION MATRIX:")
print(corr_matrix.round(3))

corr_matrix.to_csv(
    OUTPUT / "correlation_matrix.csv"
)

print("\nPAIRS WITH ABSOLUTE CORRELATION ABOVE 0.9:")

for i in range(len(correlation_features)):
    for j in range(i + 1, len(correlation_features)):
        value = corr_matrix.iloc[i, j]

        if abs(value) > 0.9:
            print(
                correlation_features[i],
                "<->",
                correlation_features[j],
                ":",
                round(value, 3)
            )

# ---------------------------------------------------------
# TASK 3B: SPEND PREDICTION
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("TASK 3B: LINEAR REGRESSION, RIDGE AND LASSO")
print("=" * 60)

spend_features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

retained = df[df["churned"] == 0].copy()

X = retained[spend_features].copy()
y = retained["next_cycle_recharge_inr"].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining rows:", len(X_train))
print("Test rows:", len(X_test))

alpha_values = [
    0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100
]

# Linear Regression
linear_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

linear_pipeline.fit(X_train, y_train)

linear_cv = cross_val_score(
    linear_pipeline,
    X_train,
    y_train,
    cv=5,
    scoring="r2"
).mean()

# Ridge Grid Search
ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

ridge_search = GridSearchCV(
    ridge_pipeline,
    {"model__alpha": alpha_values},
    cv=5,
    scoring="r2",
    n_jobs=-1
)

ridge_search.fit(X_train, y_train)

best_ridge = ridge_search.best_estimator_

# Lasso Grid Search
lasso_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(max_iter=10000))
])

lasso_search = GridSearchCV(
    lasso_pipeline,
    {"model__alpha": alpha_values},
    cv=5,
    scoring="r2",
    n_jobs=-1
)

lasso_search.fit(X_train, y_train)

best_lasso = lasso_search.best_estimator_

# Evaluate all three models.
models = {
    "Linear Regression": linear_pipeline,
    "Ridge": best_ridge,
    "Lasso": best_lasso
}

spend_results = []

for name, model in models.items():

    predictions = model.predict(X_test)

    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    if name == "Linear Regression":
        cv_r2 = linear_cv
        alpha = "Not applicable"
    elif name == "Ridge":
        cv_r2 = ridge_search.best_score_
        alpha = ridge_search.best_params_["model__alpha"]
    else:
        cv_r2 = lasso_search.best_score_
        alpha = lasso_search.best_params_["model__alpha"]

    spend_results.append({
        "Model": name,
        "Best Alpha": alpha,
        "Cross Validated R2": cv_r2,
        "Test R2": r2,
        "Test MAE": mae,
        "Test RMSE": rmse
    })

spend_results_df = pd.DataFrame(spend_results)

print("\nSPEND MODEL RESULTS:")
print(spend_results_df.round(4).to_string(index=False))

spend_results_df.to_csv(
    OUTPUT / "spend_model_results.csv",
    index=False
)

print("\nBest Ridge alpha:", ridge_search.best_params_)
print("Best Ridge CV R2:", ridge_search.best_score_)

print("\nBest Lasso alpha:", lasso_search.best_params_)
print("Best Lasso CV R2:", lasso_search.best_score_)

# ---------------------------------------------------------
# TASK 3C: LASSO ZERO COEFFICIENTS
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("TASK 3C: LASSO COEFFICIENTS")
print("=" * 60)

lasso_coefficients = best_lasso.named_steps["model"].coef_

lasso_table = pd.DataFrame({
    "Feature": spend_features,
    "Coefficient": lasso_coefficients
})

print(lasso_table.to_string(index=False))

zero_features = lasso_table.loc[
    np.isclose(lasso_table["Coefficient"], 0.0, atol=1e-10),
    "Feature"
].tolist()

print("\nFeatures with exactly zero Lasso coefficients:")
print(zero_features)

lasso_table.to_csv(
    OUTPUT / "lasso_coefficients.csv",
    index=False
)

print("""
LASSO INTERPRETATION:
When features are highly correlated, they contain overlapping
information. Lasso can retain one feature and shrink another
redundant feature's coefficient to zero. Therefore, a zero
coefficient does not necessarily mean that the feature has
no relationship with subscriber spending.
""")

# ---------------------------------------------------------
# TASK 3D: COEFFICIENT STABILITY EXPERIMENT
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("TASK 3D: COEFFICIENT STABILITY")
print("=" * 60)

linear_coefficients = []
ridge_coefficients = []

for random_state in range(5):

    X_sample = X_train.sample(
        frac=0.8,
        random_state=random_state
    )

    y_sample = y_train.loc[X_sample.index]

    linear_sample = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    ridge_sample = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])

    linear_sample.fit(X_sample, y_sample)
    ridge_sample.fit(X_sample, y_sample)

    feature_index = spend_features.index(
        "hours_watched_per_week"
    )

    linear_coefficients.append(
        linear_sample.named_steps["model"].coef_[feature_index]
    )

    ridge_coefficients.append(
        ridge_sample.named_steps["model"].coef_[feature_index]
    )

linear_std = np.std(linear_coefficients, ddof=0)
ridge_std = np.std(ridge_coefficients, ddof=0)

print("\nLinear Regression coefficients:")
print(linear_coefficients)

print("\nRidge coefficients:")
print(ridge_coefficients)

print("\nPopulation standard deviation:")
print("Linear Regression:", round(linear_std, 4))
print("Ridge:", round(ridge_std, 4))

print("""
STABILITY INTERPRETATION:
The Ridge coefficient should be more stable than the Linear
Regression coefficient. With correlated features, individual
Linear Regression coefficients can change substantially across
samples, so individual coefficients should be interpreted
carefully rather than as independent measures of importance.
""")

# ---------------------------------------------------------
# TASK 4: REVENUE AT RISK
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("TASK 4: REVENUE AT RISK")
print("=" * 60)

# Prefer detailed Part B test scores when they contain
# subscriber IDs, probabilities and actual churn labels.
scores = pd.read_csv(TEST_SCORES)

score_columns = {c.lower(): c for c in scores.columns}

def find_column(possible_names):
    for name in possible_names:
        if name.lower() in score_columns:
            return score_columns[name.lower()]
    return None

id_col = find_column(["subscriber_id", "id"])
prob_col = find_column([
    "churn_probability",
    "probability",
    "y_probability",
    "predicted_probability"
])
actual_col = find_column(["churned", "actual", "y_true"])

if id_col and prob_col and actual_col and len(scores) == 480:

    priority_base = scores[
        [id_col, prob_col, actual_col]
    ].copy()

    priority_base.columns = [
        "subscriber_id",
        "churn_probability",
        "churned"
    ]

    print("Using detailed Part B test_scores.csv.")

else:
    print(
        "The Part B test_scores.csv does not contain all 480 "
        "subscriber-level scores. Reconstructing the exact Part B "
        "test split and probabilities from the saved model."
    )

    if not PART_B_DATA.exists() or not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Need subscribers_partb.csv and churn_model.joblib "
            "to reconstruct the Part B test scores."
        )

    part_b = pd.read_csv(PART_B_DATA)

    leakage_columns = [
        "closure_request_logged",
        "next_cycle_recharge_inr"
    ]

    model_data = part_b.drop(
        columns=leakage_columns,
        errors="ignore"
    )

    train_val_b, test_b = train_test_split(
        model_data,
        test_size=0.20,
        stratify=model_data["churned"],
        random_state=42
    )

    churn_model = joblib.load(MODEL_PATH)

    model_features = getattr(
        churn_model,
        "feature_names_in_",
        None
    )

    if model_features is None:
        model_features = [
            c for c in test_b.columns
            if c not in ["subscriber_id", "churned"]
        ]

    model_features = list(model_features)

    probabilities = churn_model.predict_proba(
        test_b[model_features]
    )[:, 1]

    priority_base = pd.DataFrame({
        "subscriber_id": test_b["subscriber_id"].values,
        "churn_probability": probabilities,
        "churned": test_b["churned"].values
    })

    priority_base.to_csv(
        OUTPUT / "test_scores_partc_detail.csv",
        index=False
    )

# Join subscriber segment names.
priority_base["subscriber_id"] = (
    priority_base["subscriber_id"].astype(str)
)

df["subscriber_id"] = df["subscriber_id"].astype(str)

priority_base = priority_base.merge(
    df[["subscriber_id", "segment_name"]],
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

# Predict next-cycle recharge for every Part B test subscriber,
# including subscribers who actually churned.
priority_base = priority_base.merge(
    df[["subscriber_id"] + spend_features],
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

priority_base["predicted_next_recharge_inr"] = best_ridge.predict(
    priority_base[spend_features]
)

priority_base["revenue_at_risk_inr"] = (
    priority_base["churn_probability"]
    * priority_base["predicted_next_recharge_inr"]
)

priority_list = (
    priority_base.sort_values(
        "revenue_at_risk_inr",
        ascending=False
    )
    .head(15)
    .copy()
)

priority_list = priority_list[
    [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned"
    ]
]

priority_list.to_csv(
    OUTPUT / "retention_priority.csv",
    index=False
)

print("\nTOP 15 RETENTION PRIORITY SUBSCRIBERS:")
print(priority_list.round(2).to_string(index=False))

risk_sum = priority_list["revenue_at_risk_inr"].sum()
actual_churners = int(priority_list["churned"].sum())

print("\nTotal revenue at risk for top 15:")
print(round(risk_sum, 2), "INR")

print("\nNumber who actually churned:")
print(actual_churners, "out of 15")

if actual_churners < 9:
    print(
        "\nWARNING: Fewer than 9 of the top 15 actually churned. "
        "Check the Part B test-score alignment and model."
    )
else:
    print("\nPASS: At least 9 of the top 15 actually churned.")

# ---------------------------------------------------------
# FINAL OUTPUT SUMMARY
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("PART C OUTPUT FILES")
print("=" * 60)

output_files = [
    "kmeans_results.csv",
    "segment_profile.csv",
    "segments.csv",
    "correlation_matrix.csv",
    "spend_model_results.csv",
    "lasso_coefficients.csv",
    "retention_priority.csv"
]

for filename in output_files:
    path = OUTPUT / filename
    print(filename, "->", "CREATED" if path.exists() else "MISSING")

print("\nPART C SCRIPT FINISHED.")
