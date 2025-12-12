import argparse
from src.models.train import train_model


def main(sample_nonphish: int):
    print("\n=== Ethereum Phishing Detection Pipeline ===\n")

    rf, df, report = train_model(
        graph_path="data/raw/MulDiGraph.pkl",
        model_output_path="src/models/rf_phishing_detector.pkl",
        features_output_path="data/processed/node_phishing_scores.csv",
        sample_nonphish_size=sample_nonphish,
    )

    print("\n=== Classification Report ===")
    print(report)

    print("\n=== Summary ===")
    print(f"Total nodes used: {len(df)}")
    print("Model path: src/models/rf_phishing_detector.pkl")
    print("Features CSV: data/processed/node_phishing_scores.csv")
    print("\n=== Done. ===\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sample-nonphish",
        type=int,
        default=2000,
        help="Max number of non-phishing nodes to sample for training.",
    )
    args = parser.parse_args()
    main(sample_nonphish=args.sample_nonphish)
