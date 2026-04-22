import pandas as pd
import numpy as np
from faker import Faker
from datetime import datetime

fake = Faker()
np.random.seed(42)

n_members = 500
n_groups = 40

group_ids = [f"{i:02d}" for i in range(1, n_groups + 1)]

groups = pd.DataFrame({
    "group_id": group_ids,
    "size": np.random.randint(8, 30, n_groups),
    "avg_contrib_xaf": np.random.randint(500, 10000, n_groups),
    "founded_year": np.random.randint(2015, 2025, n_groups),
    "district": np.random.choice(
        ["Kigali", "Musanze", "Rubavu", "Huye", "Nyagatare"],
        n_groups
    ),
    "urban_flag": np.random.choice([0, 1], n_groups, p=[0.6, 0.4])
})
members = []

for i in range(1, n_members + 1):
    gid = np.random.choice(group_ids)
    group = groups[groups["group_id"] == gid].iloc[0]

    contrib = max(
        500,
        int(np.random.normal(group["avg_contrib_xaf"], group["avg_contrib_xaf"] * 0.15))
    )

    missed = np.random.binomial(2, np.random.beta(2, 20), 12)
    on_time = np.clip(1 - missed / 3, 0, 1)

    borrowed = np.random.choice(
        [0, np.random.lognormal(np.log(contrib * 8 * 3), 0.5)],
        p=[0.7, 0.3]
    )

    repaid = borrowed * np.random.uniform(0.5, 1.0)

    row = {
        "member_id": i,
        "join_date": fake.date_between(start_date="-2y", end_date="today"),
        "role": np.random.choice(
            ["member", "secretary", "treasurer"],
            p=[0.8, 0.1, 0.1]
        ),
        "weekly_contrib_xaf": contrib,
        "penalty_paid_count": np.random.randint(0, 6),
        "borrowed_total_xaf": round(borrowed, 0),
        "repaid_total_xaf": round(repaid, 0),
        "group_id": gid,
        "district": group["district"]
    }

    for m in range(1, 13):
        row[f"on_time_rate_m{m}"] = round(on_time[m-1], 2)
        row[f"missed_count_m{m}"] = int(missed[m-1])

    members.append(row)

members = pd.DataFrame(members)
members["total_missed"] = members[[f"missed_count_m{i}" for i in range(1,13)]].sum(axis=1)

risk = (
    0.15 * members["total_missed"] +
    0.00001 * (members["borrowed_total_xaf"] - members["repaid_total_xaf"])
)

prob = 1 / (1 + np.exp(-(risk - 1.5)))
labels = pd.DataFrame({
    "member_id": members["member_id"],
    "defaulted_within_6m": (np.random.rand(n_members) < prob).astype(int)
})
groups.to_csv("data/ikimina_groups.csv", index=False)
members.drop(columns=["total_missed"]).to_csv("data/ikimina_members.csv", index=False)
labels.to_csv("data/labels.csv", index=False)

print("CSV files created in data/")