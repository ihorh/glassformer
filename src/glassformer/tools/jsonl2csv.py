import csv
import json
import sys


def main() -> None:
    writer = None
    for line in sys.stdin:
        if not line.strip():
            continue
        row = json.loads(line)
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=row.keys())
            writer.writeheader()
        writer.writerow(row)
