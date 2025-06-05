"""Safe run-output helpers; historical files are never overwritten."""
import csv
import json
from pathlib import Path


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("No rows to write.")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def new_run_directory(path):
    path = Path(path)
    # Explicitly reject existing run directories, preventing accidental overwrites.
    path.mkdir(parents=True, exist_ok=False)
    return path
