import pandas as pd

# Using the correct dataset path in your local project
df = pd.read_csv("data/processed/merged_df_dataset.csv")

# Ensure 'label' exists (in your dataset, Resistant = 1, Susceptible = 0)
resistant = df[df["label"] == 1].sample(100, random_state=42)
susceptible = df[df["label"] == 0].sample(100, random_state=42)

sample_df = pd.concat([resistant, susceptible])

sample_df.to_csv(
    "amr_200_genome_sample.csv",
    index=False
)

sample_df["genome_id"].to_csv(
    "genome_ids_200.txt",
    index=False,
    header=False
)

print("Successfully generated amr_200_genome_sample.csv and genome_ids_200.txt")
