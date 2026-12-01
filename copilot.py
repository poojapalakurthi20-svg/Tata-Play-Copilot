
import json
import pandas as pd
import joblib

from pydantic import BaseModel
from typing import Literal

from features import build_features
from rag import retrieve
from llm_client import call_llm


MODEL_PATH = "outputs/churn_model.joblib"
PRIORITY_PATH = "outputs/retention_priority.csv"
OUTPUT_PATH = "outputs/retention_briefs.jsonl"


class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def get_risk_band(probability):
    if probability >= 0.40:
        return "High"
    elif probability >= 0.20:
        return "Medium"
    return "Low"


def build_brief(subscriber_id):

    # Load cleaned data
    subscribers = pd.read_csv("data/clean/subscribers.csv")
    recharges = pd.read_csv("data/clean/recharges.csv")

    # Build the same features used by the churn model
    data = build_features(subscribers, recharges)

    if subscriber_id not in data["subscriber_id"].values:
        raise ValueError(f"Subscriber not found: {subscriber_id}")

    # Load trained churn model
    model = joblib.load(MODEL_PATH)

    # Remove target and leakage columns
    X = data.drop(
        columns=[
            "subscriber_id",
            "churned",
            "closure_request_logged",
            "next_cycle_recharge_inr"
        ],
        errors="ignore"
    )

    # Predict churn probability
    probabilities = model.predict_proba(X)[:, 1]
    data["churn_probability"] = probabilities

    row = data.loc[
        data["subscriber_id"] == subscriber_id
    ].iloc[0]

    probability = float(row["churn_probability"])
    risk_band = get_risk_band(probability)

    # Get subscriber details
    tenure = int(row["tenure_months"])

    failed = row.get("n_failed_6m", 0)
    failed = 0 if pd.isna(failed) else int(failed)

    # Retrieve retention policy
    policy_results = retrieve(
        "retention offers for High risk subscribers, "
        "failed recharges, loyalty discounts and free add-on packs",
        k=3
    )

    context = "\n\n".join(
        f"[{item['source']}]\n{item['text']}"
        for item in policy_results
    )

    # Prepare LLM prompt
    system_prompt = """
RETENTION BRIEF

You are a Tata Play subscriber retention assistant.

Use ONLY the supplied policy context.

Follow these rules:
1. High risk with at least 3 failed recharges:
   Recommend an auto-renew setup call and 7 day grace extension.
2. Other High risk with tenure of at least 12 months:
   Recommend a 15 percent discount on the next 3 recharges.
3. Other High risk:
   Recommend a free add-on pack for 2 months.
4. Medium or Low risk:
   Recommend no retention offer and continued monitoring.

Return ONLY valid JSON with these exact fields:
subscriber_id, risk_band, recommended_action, policy_source.

The policy_source must be:
retention_offers_policy.txt
"""

    user_prompt = f"""
subscriber_id: {subscriber_id}
risk_band: {risk_band}
tenure_months: {tenure}
failed_recharges_6m: {failed}

POLICY CONTEXT:
{context}
"""

    # Call LLM
    response = call_llm(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.0,
        max_tokens=300
    )

    # Validate LLM response
    result = json.loads(response)
    brief = RetentionBrief(**result)

    if brief.subscriber_id != subscriber_id:
        raise ValueError("Subscriber ID mismatch")

    if brief.risk_band != risk_band:
        raise ValueError("Risk band mismatch")

    if brief.policy_source != "retention_offers_policy.txt":
        raise ValueError("Incorrect policy source")

    return {
        **brief.model_dump(),
        "churn_probability": round(probability, 4),
        "tenure_months": tenure,
        "failed_recharges_6m": failed
    }


if __name__ == "__main__":

    # Read the 15 priority subscribers
    priority = pd.read_csv(PRIORITY_PATH)
    subscriber_ids = priority["subscriber_id"].tolist()

    successful = []
    errors = []

    print("Subscribers to process:", len(subscriber_ids))

    for number, subscriber_id in enumerate(subscriber_ids, start=1):

        try:
            brief = build_brief(subscriber_id)
            successful.append(brief)

            print(
                f"{number}/{len(subscriber_ids)} completed: "
                f"{subscriber_id} - {brief['risk_band']}"
            )

        except Exception as error:
            errors.append({
                "subscriber_id": subscriber_id,
                "error": str(error)
            })

            print(f"{subscriber_id} FAILED: {error}")

    # Save successful retention briefs
    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        for brief in successful:
            file.write(json.dumps(brief) + "\n")

    print("\n========== RETENTION COPILOT RESULTS ==========")
    print("Priority subscribers:", len(subscriber_ids))
    print("Valid briefs:", len(successful))
    print("Errors:", len(errors))
    print("Output file:", OUTPUT_PATH)

    if errors:
        print("\nFailed subscribers:")
        for error in errors:
            print(error)
