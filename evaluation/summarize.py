"""Render CSV results as Markdown without changing their stored values."""
import argparse
import csv
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv",type=Path)
    p.add_argument("--columns",nargs="+")
    a=p.parse_args()
    with a.csv.open(encoding="utf-8-sig",newline="") as stream:
        reader=csv.DictReader(stream)
        cols=a.columns or reader.fieldnames
        if not set(cols)<=set(reader.fieldnames):
            p.error("Unknown column")
        print("| "+" | ".join(cols)+" |")
        print("| "+" | ".join(["---"]*len(cols))+" |")
        for row in reader:
            print("| "+" | ".join(row[x].replace("|",r"\|") for x in cols)+" |")

if __name__=="__main__":
    main()
