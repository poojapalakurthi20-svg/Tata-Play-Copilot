
import pandas as pd

from rag import retrieve
from llm_client import call_llm

SIMILARITY_THRESHOLD = 0.32

FALLBACK = "I don't have enough information to answer that."


def answer_question(question):

    results = retrieve(question, k=3)

    if not results:
        return FALLBACK

    similarity = 1 - results[0]["distance"]

    if similarity < SIMILARITY_THRESHOLD:
        return FALLBACK

    context = "\n\n".join(
        [
            f"[{item['source']}]\n{item['text']}"
            for item in results
        ]
    )

    system_prompt = """
POLICY ASSISTANT

You must answer using ONLY the policy context.

Do not invent facts or use outside knowledge.
If the answer is not present in the context,
reply exactly:
I don't have enough information to answer that.

Keep answers short and clear.
"""

    user_prompt = f"""
CONTEXT:

{context}

QUESTION:

{question}
"""

    response = call_llm(
        [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        temperature=0.0,
        max_tokens=200
    )

    return response.strip()


if __name__ == "__main__":

    evaluation = pd.read_csv(
        "data/raw/policy_eval.csv"
    )

    results = []

    print("\nStarting RAG answer evaluation...")

    for index, row in evaluation.iterrows():

        question = row["question"]
        expected_file = row["expected_file"]

        answer = answer_question(question)

        is_unanswerable = pd.isna(expected_file)
        used_fallback = answer == FALLBACK

        results.append({
            "question": question,
            "expected_file": expected_file,
            "answer": answer,
            "is_unanswerable": is_unanswerable,
            "used_fallback": used_fallback
        })

        print(f"\nQuestion {index + 1}: {question}")
        print("Answer:", answer)
        print("Fallback used:", used_fallback)

    output = pd.DataFrame(results)

    output.to_csv(
        "outputs/rag_answers.csv",
        index=False
    )

    unanswerable = output[output["is_unanswerable"]]
    answerable = output[~output["is_unanswerable"]]

    correct_fallbacks = unanswerable["used_fallback"].sum()
    incorrect_fallbacks = answerable["used_fallback"].sum()

    print("\n========== ANSWER EVALUATION ==========")

    print("Total questions:", len(output))
    print("Answerable questions:", len(answerable))
    print("Unanswerable questions:", len(unanswerable))

    print(
        "Correct fallbacks:",
        correct_fallbacks,
        "/",
        len(unanswerable)
    )

    print(
        "Answerable questions incorrectly rejected:",
        incorrect_fallbacks
    )

    print("\nSaved: outputs/rag_answers.csv")
    print("\nRAG answer evaluation completed!")
