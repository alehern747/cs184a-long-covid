import pandas as pd
from fetch import fetch_articles, parse_article
from dataset import load_dataset, clean_dataset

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