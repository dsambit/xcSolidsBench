"""The crystals of the sets, the free atoms, and the reference values: one table of comma-separated columns per file. The lines with # at its top name the source of every column."""
import csv
import os

FOLDER = os.path.dirname(os.path.abspath(__file__))


def read(name):
    """{the first column: {the other columns, as text}} of data/NAME.csv, in the order of the file."""
    with open(os.path.join(FOLDER, f"{name}.csv"), encoding="utf-8") as f:
        rows = [[x.strip() for x in row] for row in csv.reader(line for line in f if not line.startswith("#"))]
    return {row[0]: dict(zip(rows[0][1:], row[1:])) for row in rows[1:]}
