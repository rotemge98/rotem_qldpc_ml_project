import pandas as pd
from pathlib import Path

# Data folder: project_root/data (works when run from project root or from src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

def report_dataset(path: Path) -> None:
    """Load a dataset CSV and print count, avg 4-cycles, avg LER."""
    df = pd.read_csv(path)
    name = path.stem.replace("qldpc_dataset_", "")
    print(f"\n{name}: {len(df)} codes")
    if "seed_4cycles" in df.columns:
        print(f"  Avg 4-Cycles: {df['seed_4cycles'].mean():.2f}")
    if "logical_error_rate" in df.columns:
        print(f"  Avg LER:      {df['logical_error_rate'].mean():.4f}")


def main():
    if not DATA_DIR.exists():
        print(f"Data directory not found: {DATA_DIR}")
        return

    csv_files = sorted(DATA_DIR.glob("qldpc_dataset_*.csv"))
    if not csv_files:
        print(f"No qldpc_dataset_*.csv files found in {DATA_DIR}")
        return

    print(f"LER and 4-cycle stats from: {DATA_DIR}")
    for path in csv_files:
        try:
            report_dataset(path)
        except Exception as e:
            print(f"\n{path.name}: error — {e}")


if __name__ == "__main__":
    main()
