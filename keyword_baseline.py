
import pandas as pd
import re
from pathlib import Path

POLICY_DIR = Path("data/policies")


def tokenize(text):
    return set(re.findall(r"[a-z]+", text.lower()))


def keyword_search(question, policy_files):

    question_words = tokenize(question)

    best_file = None
    best_score = 0

    for file_path in policy_files:

        content = file_path.read_text(encoding="utf-8")
        policy_words = tokenize(content)

        score = len(question_words & policy_words)

        if score > best_score:
            best_score = score
            best_file = file_path.name

    return best_file, best_score


if __name__ == "__main__":

    evaluation = pd.read_csv("data/raw/policy_eval.csv")

    policy_files = sorted(POLICY_DIR.glob("*.txt"))

    results = []

    for _, row in evaluation.iterrows():

        question = row["question"]
        expected_file = row["expected_file"]

        predicted_file, score = keyword_search(
            question,
            policy_files
        )

        is_unanswerable = pd.isna(expected_file)

        correct = (
            not is_unanswerable
            and predicted_file == expected_file
        )

        results.append({
            "question": question,
            "expected_file": expected_file,
            "predicted_file": predicted_file,
            "keyword_score": score,
            "is_unanswerable": is_unanswerable,
            "correct": correct
        })

    output = pd.DataFrame(results)

    output.to_csv(
        "outputs/keyword_baseline.csv",
        index=False
    )

    answerable = output[~output["is_unanswerable"]]

    correct_count = answerable["correct"].sum()

    print("\n========== KEYWORD BASELINE ==========")

    print("Total questions:", len(output))
    print("Answerable questions:", len(answerable))
    print("Correct policy retrieval:", correct_count)

    print(
        "Accuracy:",
        round(correct_count / len(answerable) * 100, 2),
        "%"
    )

    print("\nSaved: outputs/keyword_baseline.csv")
