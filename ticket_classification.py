
import pandas as pd

from langchain_core.prompts import ChatPromptTemplate

from llm_client import call_llm


def classify_ticket(ticket_text):

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "TICKET CLASSIFIER. Classify the customer ticket into exactly "
            "one category: billing, signal, plan_change, or cancellation. "
            "Return only the label."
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
    unreadable = tickets[tickets["text_length"] < 15].copy()

    print("Total tickets:", len(tickets))
    print("Readable tickets:", len(readable))
    print("Unreadable tickets:", len(unreadable))

    predictions = []

    for i, row in enumerate(readable.itertuples(), start=1):

        prediction = classify_ticket(row.text)

        predictions.append(prediction)

        if i % 10 == 0:
            print(f"Processed {i}/{len(readable)} tickets")

    readable["predicted_category"] = predictions

    readable.to_csv(
        "outputs/ticket_classification.csv",
        index=False
    )

    print("\nClassification completed!")
    print("Saved: outputs/ticket_classification.csv")
    print("\nPrediction counts:")
    print(readable["predicted_category"].value_counts())
