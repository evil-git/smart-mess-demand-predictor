"""Vercel build-time hook to generate dataset and train the ML pipeline."""

from src.data_generator import generate_mess_dataset
from src.train_model import train_and_evaluate


def main() -> None:
    print("Generating Smart Mess dataset...")
    generate_mess_dataset()
    print("Training and evaluating demand prediction pipeline...")
    summary = train_and_evaluate()
    print(
        f"Build complete: model={summary['selected_model']} "
        f"test_mae={summary['test_metrics']['mae']} "
        f"r2={summary['test_metrics']['r2']}"
    )


if __name__ == "__main__":
    main()
