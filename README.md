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
## Part C — Segments, Spend Model and Revenue at Risk

### 1. K-means Clustering

Applied StandardScaler to tenure_months, hours_watched_per_week and monthly_recharge_inr for all 2,400 subscribers.

Evaluated K-means for K=2 to K=8 using n_init=10 and random_state=42.

Selected K=4 based on the elbow, silhouette scores and business interpretability.

K=8 has lower inertia than K=2 because increasing the number of clusters reduces within-cluster distances. K=2 has the highest silhouette score because its two broad groups are relatively well separated. Neither result alone determines the best business segmentation.

### 2. Subscriber Segments

Created four subscriber segments:

| Segment | Subscribers | Mean Tenure | Mean Weekly Hours | Mean Recharge | Churn Rate |
|---|---:|---:|---:|---:|---:|
| Core Subscribers | 593 | 23.58 | 7.08 | ₹301.33 | 22.43% |
| Engaged Viewers | 543 | 34.16 | 22.24 | ₹559.73 | 13.44% |
| Premium | 480 | 34.20 | 33.64 | ₹942.32 | 10.62% |
| At-Risk | 784 | 6.32 | 14.85 | ₹513.51 | 32.78% |

Premium represents the highest average monthly recharge. At-Risk represents the highest churn rate.

Cluster numbers are identifiers only and do not represent an order or ranking.

Recommended actions include retention incentives for At-Risk subscribers, loyalty benefits for Premium subscribers, relevant content recommendations for Engaged Viewers and recharge loyalty offers for Core Subscribers.

**New Subscriber Assignment:** A subscriber with 4 months of tenure, 15 weekly viewing hours and ₹520 monthly recharge was assigned to At-Risk. The manually calculated nearest centroid distance was 0.152947, agreeing with kmeans.predict.

### 3. Collinearity and Spend Prediction

The correlation analysis identified five feature pairs with absolute correlation above 0.9:

- Hours watched and HD hours: 0.979
- Hours watched and sports hours: 0.947
- Hours watched and channels watched: 0.938
- HD hours and sports hours: 0.927
- HD hours and channels watched: 0.921

Used 1,886 non-churned subscribers to predict next-cycle recharge. The training dataset contained 1,508 rows and the test dataset contained 378 rows.

| Model | Best Alpha | CV R² | Test R² | MAE | RMSE |
|---|---:|---:|---:|---:|---:|
| Linear Regression | N/A | 0.9941 | 0.993 | 20.1567 | 24.7015 |
| Ridge | 0.01 | 0.9941 | 0.993 | 20.1564 | 24.7010 |
| Lasso | 0.1 | 0.9941 | 0.993 | 20.1135 | 24.6488 |

Lasso reduced the coefficients of tenure_months, hours_watched_per_week and channels_watched to zero. Highly correlated features contain overlapping information, so Lasso can retain one feature while removing another redundant feature.

### 4. Coefficient Stability

Compared Linear Regression and Ridge with alpha=30 using five random 80% subsamples of the training data.

| Model | Population Standard Deviation |
|---|---:|
| Linear Regression | 1.9451 |
| Ridge | 0.8955 |

Ridge produced a more stable coefficient for hours_watched_per_week. This demonstrates that individual coefficients from models with correlated features should be interpreted carefully.

### 5. Revenue at Risk

Predicted next-cycle recharge for all 480 Part B test subscribers, including subscribers who actually churned.

Calculated:

Revenue at Risk = Churn Probability × Predicted Next-Cycle Recharge

Selected the 15 subscribers with the highest revenue at risk.

- Total revenue at risk for the top 15: ₹12,272.15
- Actual churners among the top 15: 12 out of 15

The retention priority list is built from Part B test-set subscribers whose actual churn outcomes are already known, so it illustrates the method and is not a forward-looking evaluation.

### Part C Output Files

- outputs/kmeans_results.csv
- outputs/segment_profile.csv
- outputs/segments.csv
- outputs/correlation_matrix.csv
- outputs/spend_model_results.csv
- outputs/lasso_coefficients.csv
- outputs/retention_priority.csv

## Part D – Tata Play Subscriber Retention & Support Copilot

### 1. Project Objective

Built an AI-powered retention copilot that identifies high-risk subscribers and generates personalized retention recommendations using churn predictions, customer information, and company policy documents.

### 2. Churn Model Integration

- Loaded the trained churn prediction model from `outputs/churn_model.joblib`.
- Reused the shared feature engineering function from `features.py`.
- Excluded target and data leakage columns from model inputs.
- Calculated churn probabilities for priority subscribers.
- Assigned risk bands using the following thresholds:

| Risk Band | Churn Probability |
|---|---|
| High | 0.40 or above |
| Medium | 0.20 to below 0.40 |
| Low | Below 0.20 |

### 3. Retrieval-Augmented Generation (RAG)

- Loaded five Tata Play policy documents.
- Split policy documents into chunks using a chunk size of 400 characters and overlap of 60 characters.
- Generated embeddings using Sentence Transformers (`all-MiniLM-L6-v2`).
- Stored embeddings in an in-memory ChromaDB vector database using cosine distance.
- Retrieved the top 3 relevant policy chunks for retention recommendations.

### 4. Retention Recommendation Rules

The copilot applies the following retention rules:

| Subscriber Condition | Recommended Action |
|---|---|
| High risk and at least 3 failed recharges in 6 months | Auto-renew setup call and 7-day grace extension |
| High risk and tenure of at least 12 months, without the condition above | 15% loyalty discount on the next 3 recharges |
| Other High-risk subscribers | Free add-on pack for 2 months |
| Medium or Low risk | No retention offer; continue monitoring |

Only policy-supported recommendations are generated.

### 5. LLM and Structured Output Validation

- Used the shared LLM client to generate retention briefs.
- Used a structured prompt with subscriber details and retrieved policy context.
- Validated responses using Pydantic.
- Checked subscriber ID, risk band, and policy source.
- Saved successful records in JSON Lines format.

### 6. Retention Copilot Results

| Metric | Result |
|---|---:|
| Priority subscribers processed | 15 |
| Valid retention briefs generated | 15 |
| Errors | 0 |
| High-risk subscribers | 15 |
| Medium-risk subscribers | 0 |
| Low-risk subscribers | 0 |
| Correct policy source | 15/15 |

All 15 selected priority subscribers received valid retention briefs.

### 7. Output Files

- `copilot.py` – Main retention copilot application.
- `features.py` – Shared feature engineering logic.
- `rag.py` – Policy document chunking, embeddings, and retrieval.
- `llm_client.py` – LLM API client with retry handling.
- `outputs/retention_briefs.jsonl` – Generated and validated retention recommendations.

### 8. Project Limitations

- The retention workflow was evaluated on 15 selected priority subscribers, not the entire subscriber population.
- All 15 selected subscribers were classified as High risk; Medium- and Low-risk recommendations were not demonstrated in this run.
- The LLM was run using the mock environment rather than a live production API.
- The ChromaDB vector database is in memory and is rebuilt when the RAG module runs.
- Recommendations are generated from available policy documents and historical subscriber data. Their real-world impact on reducing churn has not yet been measured.

### 9. Future Improvements

- Integrate a live LLM API.
- Deploy the copilot as a web application.
- Connect to live subscriber and recharge data.
- Evaluate recommendations across High, Medium, and Low risk groups.
- Track retention campaign outcomes and measure actual churn reduction.


