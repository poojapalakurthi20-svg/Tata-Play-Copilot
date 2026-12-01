# Tata Play Subscriber Retention & Support Copilot

## Overview

An end-to-end Data Analytics, Machine Learning, and Generative AI project designed to identify customers at risk of churn and generate customer retention recommendations.

The project combines customer analytics, churn prediction, ticket classification, information extraction, and Retrieval-Augmented Generation (RAG).

## Business Problem

Subscription businesses lose revenue when customers discontinue their services. Identifying customers who are likely to churn helps companies take preventive actions and improve customer retention.

## Project Objectives

- Clean and analyse subscriber and recharge data.
- Predict customer churn using Machine Learning.
- Segment customers based on behaviour.
- Classify customer support tickets using LLMs.
- Extract structured information from customer complaints.
- Retrieve relevant answers from policy documents using RAG.
- Generate customer-specific retention recommendations.

## Technologies Used

- Python
- SQL
- Pandas and NumPy
- Scikit-learn
- Matplotlib
- LangChain
- Large Language Models (LLMs)
- Sentence Transformers
- ChromaDB
- Pydantic
- Git and GitHub

## Reproduce

### Prerequisites

- Python 3.11
- Git
- Internet connection for installing dependencies and downloading required models
- API configuration if using live LLM functionality

### Setup Instructions

1. Clone the repository:

```bash
git clone https://github.com/poojapalakurthi20-svg/Tata-Play-Copilot.git
cd Tata-Play-Copilot
```

2. Create a virtual environment:

```bash
python -m venv .venv
```

3. Activate the virtual environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

4. Install dependencies:

```bash
pip install -r requirements.txt
```

5. Run the project scripts from the repository root directory. Run data preparation and model training before running the copilot if the required database or trained model files are not already available.

6. Run the retention copilot:

```bash
python copilot.py
```

Note: Live LLM functionality may require API configuration. The project also supports mock mode.

## Part A – Data Cleaning and SQL Analysis

- Cleaned 2,400 subscriber records.
- Cleaned 12,985 recharge records.
- Handled missing values, duplicates, and inconsistent data.
- Performed business analysis using SQL.

## Part B – Customer Churn Prediction

- Created customer-level features.
- Trained Logistic Regression, Decision Tree, and Random Forest models.
- Applied cross-validation and hyperparameter tuning.
- Achieved a tuned Logistic Regression F1-score of 0.6111.

## Part C – Customer Segmentation and Revenue Analysis

- Applied K-Means clustering.
- Identified four customer segments.
- Analysed customer spending and revenue at risk.
- Evaluated regression models.

## Part D – AI Support and Retention Copilot

- Implemented zero-shot and few-shot ticket classification.
- Achieved 97.26% few-shot classification accuracy on 146 readable tickets.
- Extracted structured ticket information using Pydantic.
- Built a RAG pipeline using company policy documents.
- Used ChromaDB for semantic retrieval.
- Generated 15 validated customer retention briefs with zero processing errors.

## Key Results

| Metric | Result |
|---|---:|
| Subscriber records | 2,400 |
| Recharge records | 12,985 |
| Support tickets | 150 |
| Readable tickets | 146 |
| Tuned churn model F1-score | 0.6111 |
| Few-shot classification accuracy | 97.26% |
| Retention briefs generated | 15 |
| Copilot processing errors | 0 |

## Limitations and Next Steps

### Limitations

- Churn prediction performance can be improved further.
- Ticket classification was evaluated on 146 readable tickets.
- LLM-generated outputs may require human review.
- Live LLM functionality may require API configuration.
- Model performance on real-world subscriber data may differ from the supplied dataset.

### Future Improvements

- Develop an interactive Power BI dashboard.
- Deploy the copilot as a web application.
- Integrate real-time subscriber data.
- Improve churn prediction and model monitoring.
- Add human review for high-impact retention decisions.

## Repository Structure

```text
Tata-Play-Copilot/
│
├── data/
│   ├── raw/
│   ├── clean/
│   ├── processed/
│   └── policies/
│
├── outputs/
├── sql/
│   ├── queries.sql
│   ├── part_b_churn.py
│   ├── part_c_analysis.py
│   ├── part_d_analysis.py
│   └── llm_client.py
│
├── .gitignore
├── requirements.txt
├── README.md
├── copilot.py
├── llm_client.py
├── features.py
├── rag.py
├── rag_answer.py
├── rag_evaluation.py
├── ticket_classification.py
├── ticket_extraction.py
├── few_shot_classification.py
├── weak_prompt_classification.py
├── keyword_baseline.py
└── evaluate_classification.py
```

## Author

Developed as an end-to-end learning project demonstrating Data Analytics, Machine Learning, and Generative AI skills.