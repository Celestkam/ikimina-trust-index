# Import required libraries
import argparse
import joblib
import pandas as pd
import numpy as np

# Load the trained model and feature list
model = joblib.load("model/reliability_model.pkl")
feature_cols = joblib.load("model/feature_cols.pkl")


def build_features(member_record, group_record):
    """
    Recreate all features exactly as during training.
    Inputs:
        member_record: one-row dataframe for the selected member
        group_record: one-row dataframe for the selected group
    Returns:
        dataframe containing the final feature vector
    """

    features = {}

    # Monthly contribution history columns
    miss_cols = [f"missed_count_m{i}" for i in range(1, 13)]
    ontime_cols = [f"on_time_rate_m{i}" for i in range(1, 13)]

    # Total number of missed contributions
    features["total_missed"] = member_record[miss_cols].sum(axis=1).iloc[0]

    # Average on-time payment rate
    features["avg_on_time"] = member_record[ontime_cols].mean(axis=1).iloc[0]

    # Borrowed / repaid ratio
    borrowed = member_record["borrowed_total_xaf"].iloc[0]
    repaid = member_record["repaid_total_xaf"].iloc[0]
    features["borrow_repay_ratio"] = borrowed / (repaid + 1)

    # Encode member role numerically
    role_map = {
        "member": 0,
        "secretary": 1,
        "treasurer": 2
    }
    features["role_score"] = role_map.get(member_record["role"].iloc[0], 0)

    # Compute weighted missed contributions
    weights = np.arange(1, 13)
    weighted_miss = 0

    for i in range(1, 13):
        weighted_miss += (
            member_record[f"missed_count_m{i}"].iloc[0] * weights[i - 1]
        )

    features["weighted_miss"] = weighted_miss / weights.sum()

    # Flag possible unpaid penalties
    features["late_penalty_unpaid"] = int(
        features["total_missed"] >
        member_record["penalty_paid_count"].iloc[0]
    )

    # Group age in years
    founded_year = group_record["founded_year"].iloc[0]
    features["group_age"] = 2026 - founded_year

    # Compare member contribution with group average
    weekly_contrib = member_record["weekly_contrib_xaf"].iloc[0]
    avg_contrib = group_record["avg_contrib_xaf"].iloc[0]

    features["contrib_gap"] = weekly_contrib - avg_contrib
    features["contrib_ratio"] = weekly_contrib / (avg_contrib + 1)

    # Urban or rural group
    features["urban_flag"] = int(group_record["urban_flag"].iloc[0])

    # Fixed approximate tenure
    features["tenure_months"] = 12

    # Remaining unpaid amount
    features["unpaid_amount"] = borrowed - repaid

    # Whether the member ever borrowed
    features["has_loan"] = int(borrowed > 0)

    # Recent missed contributions (last 3 months)
    features["recent_missed"] = (
        member_record["missed_count_m10"].iloc[0] +
        member_record["missed_count_m11"].iloc[0] +
        member_record["missed_count_m12"].iloc[0]
    )

    # Average number of missed contributions per month
    features["avg_missed"] = member_record[miss_cols].mean(axis=1).iloc[0]

    # Longest streak of months without missing contributions
    longest = 0
    current = 0

    for i in range(1, 13):
        if member_record[f"missed_count_m{i}"].iloc[0] == 0:
            current += 1
            longest = max(longest, current)
        else:
            current = 0

    features["longest_streak"] = longest

    # Return features in the exact same order as during training
    return pd.DataFrame([features])[feature_cols]


def score(member_record, group_record):
    """
    Predict the reliability score for one member.
    Higher score = lower probability of default.
    """

    # Build feature vector
    X = build_features(member_record, group_record)

    # Predict probability of default
    prob_default = model.predict_proba(X)[0][1]

    # Convert into a reliability score from 0 to 100
    reliability_score = int(round((1 - prob_default) * 100))

    # Keep score within valid bounds
    return max(0, min(100, reliability_score))


def risk_tier(score_value):
    """
    Convert numeric score into a simple risk category.
    """

    if score_value <= 40:
        return "High Risk"
    elif score_value <= 70:
        return "Watch"
    else:
        return "Low Risk"


if __name__ == "__main__":

    # Parse command-line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--member",
        type=int,
        required=True,
        help="Member ID"
    )
    parser.add_argument(
        "--group",
        type=str,
        required=True,
        help="Group ID"
    )

    args = parser.parse_args()

    # Load source data
    members = pd.read_csv("data/ikimina_members.csv")
    groups = pd.read_csv("data/ikimina_groups.csv")

    # Retrieve the requested member and group
    member_record = members[members["member_id"] == args.member]
    group_record = groups[
        groups["group_id"].astype(str) == str(args.group)
    ]

    # Validate inputs
    if member_record.empty:
        print(f"Error: member_id {args.member} not found.")

    elif group_record.empty:
        print(f"Error: group_id {args.group} not found.")

    else:
        # Compute score and risk level
        score_value = score(member_record, group_record)
        tier = risk_tier(score_value)

        # Display final result
        print(f"Member ID: {args.member}")
        print(f"Group ID: {args.group}")
        print(f"Reliability Score: {score_value}/100")
        print(f"Risk Tier: {tier}")