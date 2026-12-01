
import pandas as pd

from langchain_core.prompts import ChatPromptTemplate
from llm_client import call_llm


def classify_ticket(ticket_text):

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a helpful customer support assistant. "
            "Read the customer's message and respond."
        ),
        ("human", "{ticket}")
    ])

    messages = prompt.format_messages(ticket=ticket_text)

    response = call_llm([
        {"role": "system", "content": messages[0].content},
        {"role": "user", "content": messages[1].content}
    ])

    return response.strip().lower()


if __name__ == "__main__":

    tickets = pd.read_csv("data/raw/tickets.csv")

    tickets["text_length"] = tickets["text"].fillna("").str.len()

    readable = tickets[tickets["text_length"] >= 15].copy()

    print("Total readable tickets:", len(readable))

    predictions = []

    for i, row in enumerate(readable.itertuples(), start=1):

        prediction = classify_ticket(row.text)
        predictions.append(prediction)

        if i % 10 == 0:
            print(f"Processed {i}/{len(readable)} tickets")

    readable["predicted_category"] = predictions

    readable.to_csv(
        "outputs/ticket_classification_weak.csv",
        index=False
    )

    print("\nWeak-prompt experiment completed!")
    print("Saved: outputs/ticket_classification_weak.csv")

    valid_labels = [
        "billing",
        "signal",
        "plan_change",
        "cancellation"
    ]

    valid_count = readable["predicted_category"].isin(valid_labels).sum()

    print("Valid predictions:", valid_count)
    print("Invalid predictions:", len(readable) - valid_count)
