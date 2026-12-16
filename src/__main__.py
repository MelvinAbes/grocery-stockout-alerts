"""Run validation followed by the same final-week replay used in the report."""

from pathlib import Path

from src import holdout, pipeline


def main():
    config = Path("config.yaml")
    pipeline.run(config, train_path=None, audit_only=False, skip_tracking=False)
    holdout.run(config, train_path=None, eval_path=None)
    print("Open outputs/holdout_noon_list.csv to see the products to check.")


if __name__ == "__main__":
    main()
