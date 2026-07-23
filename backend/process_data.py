import pandas as pd
import glob
import os
import re

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "..", "dataset")

def clean_numeric(x):
    if isinstance(x, str):
        x = x.replace(',', '')
        if 'M' in x:
            return float(x.replace('M', '')) * 1_000_000
        if 'K' in x:
            return float(x.replace('K', '')) * 1_000
        if '%' in x:
            return float(x.replace('%', '')) / 100
        if x == '-':
            return 0.0
    try:
        return float(x)
    except:
        return 0.0

def process_data():
    all_files = glob.glob(os.path.join(DATASET_DIR, "NSE_data_all_stocks_*.csv"))
    df_list = []
    
    for filename in all_files:
        print(f"Processing {filename}...")
        df = pd.read_csv(filename)
        
        # Standardize columns to lowercase for consistency
        df.columns = [c.strip().lower() for c in df.columns]
        
        # Mapping lowercase names to internal standard
        column_map = {
            'date': 'date',
            'code': 'code',
            'name': 'name',
            'day price': 'close',
            'day low': 'low',
            'day high': 'high',
            'change%': 'change_pct',
            'volume': 'volume',
            'previous': 'previous'
        }
        
        # Check which columns exist and rename them
        rename_dict = {}
        for original, standard in column_map.items():
            if original in df.columns:
                rename_dict[original] = standard
        
        df = df.rename(columns=rename_dict)
        
        # Core columns we need
        core_cols = ['date', 'code', 'name', 'low', 'high', 'close', 'previous', 'change_pct', 'volume']
        
        # Ensure all core columns exist (fill with 0 if missing)
        for col in core_cols:
            if col not in df.columns:
                df[col] = 0.0 if col != 'date' and col != 'code' and col != 'name' else "Unknown"
        
        df = df[core_cols]
        
        # Clean numeric fields
        for col in ['low', 'high', 'close', 'previous', 'change_pct', 'volume']:
            df[col] = df[col].apply(clean_numeric)
            
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        df = df.dropna(subset=['date', 'code'])
        df_list.append(df)
        
    full_df = pd.concat(df_list, ignore_index=True)
    
    # Ensure all codes are captured
    unique_codes = full_df['code'].unique()
    print(f"Total Unique Stocks Found: {len(unique_codes)}")
    
    full_df = full_df.sort_values(['code', 'date'])
    
    # Drop duplicates based on date AND code
    full_df = full_df.drop_duplicates(subset=['date', 'code'])
    
    output_path = os.path.join(BASE_DIR, "consolidated_nse_data.csv")
    full_df.to_csv(output_path, index=False)
    print(f"Consolidated data saved to {output_path}. Shape: {full_df.shape}")

if __name__ == "__main__":
    process_data()
