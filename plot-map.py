import sys
from pathlib import Path

import pandas as pd

from ultralytics.utils.plotting import plot_results


def detect_task_type(csv_path):
    """Auto-detect task type (segment/pose/classify) from CSV column names."""
    columns = [c.strip() for c in pd.read_csv(csv_path, nrows=0).columns]
    col_str = " ".join(columns)

    if "accuracy_top" in col_str:
        return {"classify": True}
    if "pose_loss" in col_str or "mAP50(P)" in col_str:
        return {"pose": True}
    if "seg_loss" in col_str or "mAP50(M)" in col_str:
        return {"segment": True}
    return {}


if __name__ == "__main__":
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "results.csv"
    csv_path = str(Path(csv_path).resolve())

    if not Path(csv_path).exists():
        print(f"File not found: {csv_path}")
        sys.exit(1)

    task_flags = detect_task_type(csv_path)
    task_name = next(iter(task_flags), "detect")
    print(f"Task type: {task_name}")

    plot_results(file=csv_path, **task_flags)

    save_path = Path(csv_path).parent / "results.png"
    print(f"Saved: {save_path}")
