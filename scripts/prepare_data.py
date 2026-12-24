from pathlib import Path
import duckdb


def main() -> None:
    csv_path = Path("data/hillstrom.csv")
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing dataset at {csv_path}")

    metrics_sql = Path("sql/01_ab_experiment_metrics.sql").read_text(encoding="utf-8")
    features_sql = Path("sql/02_ml_features.sql").read_text(encoding="utf-8")

    metrics_df = duckdb.sql(metrics_sql).df()
    features_df = duckdb.sql(features_sql).df()

    print(f"ّVerified dataset: {len(features_df):,} rows | {features_df.shape[1]} columns")
    print("\nA/B Experiment Summary")
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()
