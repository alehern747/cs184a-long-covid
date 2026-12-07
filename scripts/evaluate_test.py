import argparse
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from scipy.special import softmax

from dataset import partition_dataset
from eval import evaluate


def evaluate_saved_model(model_name, model_path, test_df):

    if model_name == "logistic_regression":
        model = joblib.load(model_path / "model.joblib")

        predictions = model.predict(test_df["text"])
        probabilities = model.predict_proba(test_df["text"])[:, 1]

    elif model_name == "pubmedbert":
        from transformers import (
            AutoTokenizer,
            AutoModelForSequenceClassification,
            DataCollatorWithPadding,
            Trainer
        )
        from models.pubmedbert import prepare_dataset

        model = AutoModelForSequenceClassification.from_pretrained(
            str(model_path / "final")
        )

        tokenizer = AutoTokenizer.from_pretrained(
            str(model_path / "final")
        )

        test_dataset = prepare_dataset(test_df, tokenizer)

        trainer = Trainer(
            model=model,
            data_collator=DataCollatorWithPadding(tokenizer)
        )

        output = trainer.predict(test_dataset)

        predictions = np.argmax(output.predictions, axis=1)
        probabilities = softmax(output.predictions, axis=1)[:, 1]

    return evaluate(
        test_df["long_covid"],
        predictions,
        probabilities
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["logistic_regression", "pubmedbert"],
        required=True
    )

    parser.add_argument(
        "--save-dir",
        default="saved_models"
    )

    args = parser.parse_args()

    df = pd.read_csv("data/long_covid_dataset.csv")
    df["text"] = df["title"] + " " + df["abstract"]

    _, _, test = partition_dataset(df)

    print(f"Test samples: {len(test)}")

    model_dir = Path(args.save_dir) / args.model

    results = []

    for model_path in sorted(model_dir.iterdir()):
        if not model_path.is_dir():
            continue

        print(f"\nEvaluating: {model_path.name}")

        metrics = evaluate_saved_model(
            args.model,
            model_path,
            test
        )

        result = {
            "model": args.model,
            "experiment": model_path.name,
            "test_samples": len(test),
            **metrics
        }

        results.append(result)
        print(result)

    Path("results").mkdir(exist_ok=True)

    pd.DataFrame(results).to_csv(
        f"results/{args.model}_test.csv",
        index=False
    )