import pandas as pd
from models.logistic_regression import train_regression
from dataset import partition_dataset

if __name__ == "__main__":
    # Load dataset and concatenate title, abstract text
    df = pd.read_csv("long_covid_dataset.csv")
    df["text"] = df["title"] + " " + df["abstract"]
    train, val, test = partition_dataset(df)

    # TODO: Test separate year ranges, weight years differently
    train_all = pd.concat(train.values())
    model = train_regression(train)