
import pandas as pd

df = pd.read_csv("models/test_predictions.csv")

load_mapping = {
    "CFL": "Full Load",
    "HFL": "Full Load",
    "CML": "Medium Load",
    "HML": "Medium Load",
    "CNL": "No Load",
    "HNL": "No Load"
}

df["load"] = df["condition"].map(load_mapping)

print("\n========== LOAD-WISE MODEL PERFORMANCE ==========")

for load in ["Full Load", "Medium Load", "No Load"]:

    subset = df[df["load"] == load]

    print(f"\n{load}")
    print("-" * 40)

    for condition in subset["condition"].unique():

        group = subset[subset["condition"] == condition]

        print(
            f"{condition}: "
            f"{len(group)} images, "
            f"{(group['actual'] == group['predicted']).mean() * 100:.2f}% accuracy, "
            f"average confidence {group['confidence'].mean() * 100:.2f}%"
        )

    print(
        "Overall load accuracy:",
        f"{(subset['actual'] == subset['predicted']).mean() * 100:.2f}%"
    )

print("\nAnalysis completed.")
