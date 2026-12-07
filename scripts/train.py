import pandas as pd
from sklearn.metrics import classification_report
from dataset import partition_dataset
from models.logistic_regression import train_regression
from models.pubmedbert import train_pubmedbert

if __name__ == "__main__":
    # Load dataset and concatenate title, abstract text
    df = pd.read_csv("long_covid_dataset.csv")
    df["text"] = df["title"] + " " + df["abstract"]
    train, val, test = partition_dataset(df)

    # TODO: Test separate year ranges, weight years differently
    train_all = pd.concat(train.values())
    val_all = pd.concat(val.values())

    model = train_regression(train)
    trainer, tokenizer = train_pubmedbert(train_all, val_all)