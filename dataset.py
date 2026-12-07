import pandas as pd
from sklearn.model_selection import train_test_split

def load_dataset(file_path):
    return pd.read_csv(
        file_path,
        sep="\t",
        skiprows=1,
        header=None,
        usecols=[0, 1],
        names=["pmid", "manual_annotation"],
        dtype={"pmid": str}
    )

def inspect_dataset(df):
    print(f"Dataset dimensions: {df.shape}")
    print(f"Data types: {df.dtypes}")
    print(f"Missing values: {df.isna().sum()}")
    print(f"Duplicate PMIDs: {df["pmid"].duplicated().sum()}")
    print(f"Annotation counts: {df["manual_annotation"].value_counts()}")

def clean_dataset(df):
    # Remove unannotated documents
    df = df[df["manual_annotation"] != "Unannotated"].copy()

    # Convert annotations to binary label for LongCovid classification
    df["long_covid"] = df["manual_annotation"].map({
        "Relevant": 1,
        "Irrelevant": 0
    })

    # Drop original annotation label
    df = df.drop(columns=["manual_annotation"])

    return df

def partition_dataset(df):
    train = {}
    val = {}

    for year in range(2020, 2024):
        subset = df[df["year"] == year]

        train[year], val[year] = train_test_split(
            subset,
            test_size=0.2,
            random_state=42,
            stratify=subset["long_covid"]
        )

    test = df[df["year"] >= 2024]

    return train, val, test

def select_years(partition, start_year, end_year):
    return pd.concat([
        partition[year]
        for year in range(start_year, end_year + 1)
    ])


def sample_balanced(df, n, seed=42):
    positive = df[df["long_covid"] == 1]
    negative = df[df["long_covid"] == 0]

    positive = positive.sample(n=n // 2, random_state=seed)
    negative = negative.sample(n=n // 2, random_state=seed)

    return pd.concat([positive, negative]).sample(
        frac=1,
        random_state=seed
    )