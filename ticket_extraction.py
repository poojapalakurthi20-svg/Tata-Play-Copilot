
import json
import pandas as pd

from typing import Literal, Optional
from pydantic import BaseModel, Field

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

from llm_client import call_llm


# 1. Define the required output structure
class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = None

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation"
    ]

    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


parser = PydanticOutputParser(pydantic_object=TicketRecord)


# 2. Extract ticket information with automatic retries
def extract_ticket(ticket_text):

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "TICKET EXTRACTOR. Extract structured information "
            "from the customer support ticket.\n"
            "Return valid JSON only. Do not add explanations.\n"
            "{format_instructions}"
        ),
        ("human", "{ticket}")
    ])

    formatted_messages = prompt.format_messages(
        ticket=ticket_text,
        format_instructions=parser.get_format_instructions()
    )

    messages = [
        {"role": "system", "content": formatted_messages[0].content},
        {"role": "user", "content": formatted_messages[1].content}
    ]

    for attempt in range(3):

        response = call_llm(messages)

        try:
            record = parser.parse(response)
            return record, attempt

        except Exception as error:

            if attempt == 2:
                return None, attempt

            print(
                f"Validation failed. Retry {attempt + 1}/2"
            )

            messages.append({
                "role": "assistant",
                "content": response
            })

            messages.append({
                "role": "user",
                "content": (
                    "VALIDATION ERROR: "
                    + str(error)
                    + "\nPlease correct the previous response. "
                    "Return valid JSON only."
                )
            })

    return None, 2


# 3. Process all tickets
if __name__ == "__main__":

    tickets = pd.read_csv("data/raw/tickets.csv")

    tickets["text_length"] = tickets["text"].fillna("").str.len()

    readable = tickets[tickets["text_length"] >= 15].copy()
    unreadable = tickets[tickets["text_length"] < 15].copy()

    results = []
    manual_review = []

    first_try_success = 0
    retry_success = 0

    print("Total tickets:", len(tickets))
    print("Readable tickets:", len(readable))
    print("Unreadable tickets:", len(unreadable))

    # Unreadable tickets go directly to manual review
    for row in unreadable.itertuples():

        manual_review.append({
            "ticket_id": row.ticket_id,
            "text": row.text,
            "reason": "Unreadable ticket"
        })

    # Extract readable tickets
    for i, row in enumerate(readable.itertuples(), start=1):

        record, attempts_used = extract_ticket(row.text)

        if record is not None:

            results.append({
                "ticket_id": row.ticket_id,
                **record.model_dump()
            })

            if attempts_used == 0:
                first_try_success += 1
            else:
                retry_success += 1

        else:

            manual_review.append({
                "ticket_id": row.ticket_id,
                "text": row.text,
                "reason": "Extraction failed after retries"
            })

        if i % 10 == 0:
            print(f"Processed {i}/{len(readable)} tickets")

    # Save valid extractions
    with open(
        "outputs/ticket_extractions.jsonl",
        "w",
        encoding="utf-8"
    ) as file:

        for result in results:
            file.write(json.dumps(result) + "\n")

    # Save manual review tickets
    pd.DataFrame(manual_review).to_csv(
        "outputs/ticket_manual_review.csv",
        index=False
    )

    # Final report
    print("\n--- EXTRACTION SUMMARY ---")
    print("First-try successes:", first_try_success)
    print("Retry successes:", retry_success)
    print("Manual review:", len(manual_review))
    print("Total valid extractions:", len(results))

    print("\nSaved: outputs/ticket_extractions.jsonl")
    print("Saved: outputs/ticket_manual_review.csv")

    print("\nTicket extraction completed!")
