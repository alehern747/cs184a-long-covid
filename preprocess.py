import pandas as pd
from fetch import fetch_articles, parse_article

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

BATCH_SIZE = 200

if __name__ == "__main__":
    df = load_dataset("release_2026W38.tsv")
    labels_df = clean_dataset(df)
    labels_df["pmid"] = labels_df["pmid"].astype(str)

    pmids = labels_df["pmid"].tolist()
    data = []

    for i in range(0, len(pmids), BATCH_SIZE):
        batch = pmids[i:i + BATCH_SIZE]
        articles = fetch_articles(batch)

        for article in articles:
            data.append(parse_article(article))

    articles_df = pd.DataFrame(data)
    merged_df = articles_df.merge(labels_df, on="pmid", how="inner")

    clean = merged_df.dropna(subset=["abstract", "year"]).copy()
    clean = clean[clean["abstract"].str.strip() != ""].copy()
    clean["year"] = clean["year"].astype(int)

    clean.to_csv("long_covid_dataset.csv", index=False)