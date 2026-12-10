import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/long_covid_dataset.csv")

summary = pd.DataFrame({
    "Statistic": [
        "Total documents",
        "Relevant documents",
        "Irrelevant documents",
        "Earliest publication year",
        "Latest publication year"
    ],
    "Value": [
        len(df),
        (df["long_covid"] == 1).sum(),
        (df["long_covid"] == 0).sum(),
        df["year"].min(),
        df["year"].max()
    ]
})

print(summary.to_string(index=False))

####

summary = pd.crosstab(df["year"], df["long_covid"])
summary = summary.rename(columns={
    0: "Irrelevant", 
    1: "Relevant"
})
summary["Total"] = summary.sum(axis=1)

print(summary)

#####

distribution = pd.crosstab(df["year"], df["long_covid"])
distribution = distribution.rename(columns={
    0: "Irrelevant",
    1: "Relevant"
})

ax = distribution.plot(kind="bar", stacked=True, figsize=(9, 5))

for i, total in enumerate(distribution.sum(axis=1)):
    ax.text(i, total + 50, str(total), ha="center")

plt.title("Document Distribution by Publication Year")
plt.xlabel("Publication Year")
plt.ylabel("Number of Documents")
plt.xticks(rotation=0)
plt.legend()
plt.tight_layout()

plt.savefig("doc_distribution.png", dpi=300)
plt.show()