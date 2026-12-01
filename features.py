import pandas as pd


def build_features(subscribers, recharges):

    subscribers = subscribers.copy()
    recharges = recharges.copy()

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"]
    )

    cutoff = pd.Timestamp("2026-03-31")
    start_6m = pd.Timestamp("2025-10-01")

    recharges = recharges[
        recharges["recharge_date"] <= cutoff
    ].copy()

    six_month_data = recharges[
        recharges["recharge_date"] >= start_6m
    ]

    success_counts = (
        six_month_data[
            six_month_data["status"].str.lower() == "success"
        ]
        .groupby("subscriber_id")
        .size()
        .rename("n_success_6m")
    )

    failed_counts = (
        six_month_data[
            six_month_data["status"].str.lower() == "failed"
        ]
        .groupby("subscriber_id")
        .size()
        .rename("n_failed_6m")
    )

    last_success = (
        recharges[
            recharges["status"].str.lower() == "success"
        ]
        .groupby("subscriber_id")["recharge_date"]
        .max()
    )

    recency = (
        cutoff - last_success
    ).dt.days.rename("recency_days")

    recharge_features = pd.concat(
        [success_counts, failed_counts, recency],
        axis=1
    )

    data = subscribers.merge(
        recharge_features,
        on="subscriber_id",
        how="left"
    )

    return data