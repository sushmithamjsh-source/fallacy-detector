from datasets import load_dataset

ds = load_dataset("tasksource/logical-fallacy")
print(ds)

df = ds["train"].to_pandas()
print("\nColumns:", list(df.columns))
print("\nConfig values:\n", df["config"].value_counts())
print("\nLabel counts:\n", df["logical_fallacies"].value_counts())

print("\nOne example per label:")
for label, group in df.groupby("logical_fallacies"):
    print(f"\n[{label}]\n{group['source_article'].iloc[0][:300]}")

lengths = df["source_article"].str.split().str.len()
print("\nWords per example: median", lengths.median(), "max", lengths.max())
