Tata Play Subscriber Retention & Support Copilot

Part A – Data Cleaning and SQL Analysis

1. Data Generation

- Generated the raw Tata Play datasets using "generate_data.py".
- Generated 2,415 subscribers, 13,055 recharge records, 150 tickets and 5 policy files.

2. Data Cleaning

Subscribers

- Removed exact duplicate rows.
- Standardised city names and spelling.
- Standardised "auto_renew" values to Yes and No.
- Set ages outside 10–100 to missing.
- Kept missing values in age and payment_mode unchanged.

Recharges

- Removed exact duplicate rows.
- Removed recharge records for subscribers who do not exist.
- Converted status values to lowercase.
- Converted recharge amounts to numeric values.
- Rebuilt 364 invalid recharge amounts using the subscriber's monthly recharge amount.
- Parsed recharge dates as dates.

Plans

- Copied the plans table unchanged.

3. Cleaned Data Results

Table| Rows| Columns
Subscribers| 2,400| 17
Recharges| 12,985| 6

Missing values remaining:

- Age: 104
- Payment mode: 114

Auto-renew:

- No: 1,355
- Yes: 1,045

Recharge status:

- Success: 11,442
- Failed: 1,422
- Pending: 121

Total successful recharge amount: INR 6,457,573.

4. Database

The three cleaned tables were stored in "data/tataplay.db" using SQLite.

5. SQL Analysis

Four SQL queries were created in "sql/queries.sql".

- Q1: Revenue by plan using successful recharges and INNER JOIN.
- Q2: Subscribers who never successfully recharged using LEFT JOIN.
- Q3: Subscriber ranking within each city using RANK(), DENSE_RANK() and ROW_NUMBER().
- Q4: Running recharge total for subscriber TP00010.

6. Missing Values

Missing subscriber values were not filled because Part A requires missing values to remain unchanged.

---

## Part B – Subscriber Churn Prediction

### 1. Feature Engineering
- Created successful recharge count for the last six months.
- Created failed recharge count for the last six months.
- Calculated days since the last successful recharge.
- Merged features with subscriber data.
- Final dataset: 2,400 rows and 20 columns.

### 2. Data Leakage Prevention
Excluded:
- closure_request_logged
- next_cycle_recharge_inr

Leakage experiment:
- Validation F1 with leakage: 0.9231
- Validation F1 without leakage: 0.5275

Both leakage columns were excluded from the final model.

### 3. Dataset Splitting

| Dataset | Rows |
|---|---:|
| Training | 1,440 |
| Validation | 480 |
| Test | 480 |

Final model feature count: 16.

### 4. Preprocessing
- Numerical features: Median imputation and StandardScaler.
- Categorical features: Most frequent imputation and OneHotEncoder.
- Used a Scikit-learn preprocessing pipeline.

### 5. Model Comparison

| Model | Accuracy | F1 Score |
|---|---:|---:|
| Logistic Regression | 0.8208 | 0.5275 |
| Decision Tree | 0.7625 | 0.5000 |
| Random Forest | 0.8208 | 0.5169 |

### 6. Cross Validation and Hyperparameter Tuning
- 5-fold cross-validation.
- Baseline mean F1: 0.5046.
- Baseline standard deviation: 0.0863.
- GridSearchCV: 10 parameter combinations.
- Best C: 0.01.
- Best class weight: balanced.
- Best CV F1: 0.5850.
- Best CV standard deviation: 0.0372.

### 7. Final Test Results

Selected model: Tuned Logistic Regression.

| Metric | Result |
|---|---:|
| Accuracy | 0.7667 |
| F1 Score | 0.6111 |
| Precision | 0.4757 |
| Recall | 0.8544 |

Test confusion matrix:

```text
[[280  97]
 [ 15  88]]
```

### 8. Saved Model Files
- outputs/churn_model.joblib
- outputs/test_scores.csv
