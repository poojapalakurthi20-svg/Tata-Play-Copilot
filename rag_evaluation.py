
import pandas as pd

from rag import retrieve


# =====================================
# 1. LOAD EVALUATION DATA
# =====================================

eval_data = pd.read_csv(
    "data/raw/policy_eval.csv"
)

results = []

top1_correct = 0
top3_correct = 0

answerable_count = 0
unanswerable_count = 0


# =====================================
# 2. EVALUATE RETRIEVAL
# =====================================

print("\nStarting RAG evaluation...")

for index, row in eval_data.iterrows():

    question = row["question"]

    expected_file = row["expected_file"]

    expected_fact = row["expected_fact"]

    retrieved = retrieve(question, k=3)

    top1_file = retrieved[0]["source"]

    top1_text = retrieved[0]["text"]

    top1_distance = retrieved[0]["distance"]

    retrieved_files = [
        item["source"] for item in retrieved
    ]

    if pd.notna(expected_file):

        answerable_count += 1

        top1_match = (
            top1_file == expected_file
        )

        top3_match = (
            expected_file in retrieved_files
        )

        if top1_match:
            top1_correct += 1

        if top3_match:
            top3_correct += 1

        fact_found = (
            str(expected_fact).lower()
            in top1_text.lower()
        )

    else:

        unanswerable_count += 1

        top1_match = False
        top3_match = False
        fact_found = False

    results.append({

        "question": question,

        "expected_file": expected_file,

        "expected_fact": expected_fact,

        "top1_file": top1_file,

        "top1_distance": top1_distance,

        "top1_correct": top1_match,

        "top3_correct": top3_match,

        "expected_fact_in_top1": fact_found

    })

    print("\nQuestion:", question)

    print("Expected file:", expected_file)

    print("Retrieved file:", top1_file)

    print(
        "Top 1 distance:",
        round(top1_distance, 4)
    )

    print("Top 1 correct:", top1_match)

    print("Top 3 correct:", top3_match)

    print("Expected fact in top 1:", fact_found)


# =====================================
# 3. CALCULATE ACCURACY
# =====================================

output = pd.DataFrame(results)

output.to_csv(
    "outputs/rag_eval.csv",
    index=False
)


# =====================================
# 4. PRINT FINAL RESULTS
# =====================================

print("\n========== RAG EVALUATION SUMMARY ==========")

print("Total questions:", len(eval_data))

print("Answerable questions:", answerable_count)

print("Unanswerable questions:", unanswerable_count)

if answerable_count > 0:

    top1_accuracy = (
        top1_correct / answerable_count
    ) * 100

    top3_accuracy = (
        top3_correct / answerable_count
    ) * 100

    print(
        "Top 1 accuracy:",
        round(top1_accuracy, 2),
        "%"
    )

    print(
        "Top 3 accuracy:",
        round(top3_accuracy, 2),
        "%"
    )

print("\nSaved: outputs/rag_eval.csv")

print("\nRAG evaluation completed!")
