"""Generate a lightweight 500-row synthetic fixture for CI tests (no Kaggle files required)."""

from __future__ import annotations

from pathlib import Path

from causal_credit.config import RANDOM_STATE
from causal_credit.simulation import simulate_dataset

OUTPUT_PATH = Path("data/sample/home_credit_sample.parquet")


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    sample_df = simulate_dataset(n=500, seed=RANDOM_STATE)
    sample_df.to_parquet(OUTPUT_PATH, index=False)
    print(f"Saved {len(sample_df)} synthetic rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
