import pandas as pd

from langchain_core.prompts import ChatPromptTemplate
from llm_client import call_llm


def classify_ticket(ticket_text, examples):

    example_text = ""

    for row in examples.itertuples():
        example_text += (
            f"Ticket: {row.text}\n"
            f"Label: {row.label}\n\n"
        )

    system_prompt = (
        "TICKET CLASSIFIER. Classify the customer ticket into exactly "
        "one category: billing, signal, plan_change, or cancellation. "
        "Use the examples below to learn the labels. "
        "Return only the label.\n\n"
        "Examples:\n"
        + example_text
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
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
    examples = pd.read_csv("data/raw/few_shot_examples.csv")

    tickets["text_length"] = tickets["text"].fillna("").str.len()

    readable = tickets[tickets["text_length"] >= 15].copy()
    unreadable = tickets[tickets["text_length"] < 15].copy()

    print("Total tickets:", len(tickets))
    print("Readable tickets:", len(readable))
    print("Unreadable tickets:", len(unreadable))
    print("Few-shot examples:", len(examples))

    predictions = []

    for i, row in enumerate(readable.itertuples(), start=1):

        prediction = classify_ticket(row.text, examples)
        predictions.append(prediction)

        if i % 10 == 0:
            print(f"Processed {i}/{len(readable)} tickets")

    readable["predicted_category"] = predictions

    readable.to_csv(
        "outputs/ticket_classification_few_shot.csv",
        index=False
    )

    print("\nFew-shot classification completed!")
    print("Saved: outputs/ticket_classification_few_shot.csv")

    print("\nPrediction counts:")
    print(readable["predicted_category"].value_counts())