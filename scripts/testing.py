import argparse
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from scipy.special import softmax

from dataset import (
    partition_dataset,
    select_years,
    sample_balanced
)

from models.logistic_regression import train_regression
from eval import evaluate


SEED = 42
SAMPLE_SIZE = 400

EXPERIMENTS = {
    "2020": (2020, 2020, SAMPLE_SIZE),
    "2021": (2021, 2021, SAMPLE_SIZE),
    "2022": (2022, 2022, SAMPLE_SIZE),
    "2023": (2023, 2023, SAMPLE_SIZE),

    "early": (2020, 2021, SAMPLE_SIZE),
    "recent": (2022, 2023, SAMPLE_SIZE),
    "mixed": (2020, 2023, SAMPLE_SIZE),

    "full": (2020, 2023, None)
}

def run_experiment(
    model_name, experiment_name,
    train_df, val_df, eval_df,
    save_dir
):
    model_path = Path(save_dir) / model_name / experiment_name
    model_path.mkdir(parents=True, exist_ok=True)

    if model_name == "logistic_regression":
        model = train_regression(train_df)

        predictions = model.predict(eval_df["text"])
        probabilities = model.predict_proba(eval_df["text"])[:, 1]

        joblib.dump(model, model_path / "model.joblib")

    elif model_name == "pubmedbert":
        from models.pubmedbert import (
            train_pubmedbert,
            prepare_dataset
        )

        trainer, tokenizer = train_pubmedbert(
            train_df,
            val_df,
            output_dir=str(model_path / "checkpoints")
        )

        eval_dataset = prepare_dataset(eval_df, tokenizer)

        output = trainer.predict(eval_dataset)

        predictions = np.argmax(output.predictions, axis=1)
        probabilities = softmax(output.predictions, axis=1)[:, 1]

        trainer.save_model(str(model_path / "final"))
        tokenizer.save_pretrained(str(model_path / "final"))

    metrics = evaluate(
        eval_df["long_covid"],
        predictions,
        probabilities
    )

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["logistic_regression", "pubmedbert"],
        required=True
    )

    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=list(EXPERIMENTS),
        required=True
    )

    parser.add_argument(
        "--save-dir",
        default="saved_models"
    )

    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="validation"
    )

    args = parser.parse_args()

    df = pd.read_csv("data/long_covid_dataset.csv")
    df["text"] = df["title"] + " " + df["abstract"]

    train, val, test = partition_dataset(df)

    val_all = pd.concat(val.values())

    eval_df = val_all if args.split == "validation" else test

    Path("results").mkdir(exist_ok=True)

    results_path = (
        f"results/{args.model}_{args.split}.csv"
    )

    for name in args.experiments:
        start, end, n = EXPERIMENTS[name]

        train_df = select_years(train, start, end)

        if n is not None:
            train_df = sample_balanced(train_df, n, SEED)

        print(f"\nRunning experiment: {name}")
        print(f"Training samples: {len(train_df)}")

        metrics = run_experiment(
            args.model,
            name,
            train_df,
            val_all,
            eval_df,
            args.save_dir
        )

        result = {
            "model": args.model,
            "experiment": name,
            "start_year": start,
            "end_year": end,
            "training_samples": len(train_df),
            "evaluation_split": args.split,
            "seed": SEED,
            **metrics
        }

        pd.DataFrame([result]).to_csv(
            results_path,
            mode="a",
            header=not Path(results_path).exists(),
            index=False
        )

        print(result)


