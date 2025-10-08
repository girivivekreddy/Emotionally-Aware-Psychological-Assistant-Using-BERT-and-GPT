# src/classifier/inspect_datasets.py
import pandas as pd
import glob
import csv

# Collect all CSVs from raw folders
files = glob.glob("data/raw/*.csv") + glob.glob("data/raw/empatheticdialogues/*.csv")

for file in files:
    try:
        df = pd.read_csv(file, quotechar='"', on_bad_lines='skip', encoding='utf-8')
        print(f"{file} rows: {len(df)}")
        print(f"Columns: {list(df.columns)}")
        print("Example row:")
        print(df.iloc[0])
        print("="*50)
    except Exception as e:
        print(f"Could not read {file}: {e}")

