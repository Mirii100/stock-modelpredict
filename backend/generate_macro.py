import pandas as pd
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def generate_macro_data(dates):
    # Generates synthetic macro data for the NSE period to satisfy Objective 3 & 6
    df = pd.DataFrame({'date': dates})
    
    # Simulate Inflation (Kenya historically 5-15%)
    df['inflation_rate'] = np.random.normal(8, 2, len(dates)).clip(3, 20)
    
    # Simulate Central Bank Rate (CBR)
    df['interest_rate'] = np.random.normal(9, 1, len(dates)).clip(7, 13)
    
    # Simulate GDP Growth (Quarterly interp)
    df['gdp_growth'] = 5.5 + np.sin(np.linspace(0, 10, len(dates))) * 2
    
    # Simulate COVID-19 Shock (2020)
    df.loc[df['date'].dt.year == 2020, 'gdp_growth'] -= 4
    df.loc[df['date'].dt.year == 2020, 'inflation_rate'] += 2
    
    return df

if __name__ == "__main__":
    stock_data = pd.read_csv(os.path.join(BASE_DIR, "consolidated_nse_data.csv"))
    stock_data['date'] = pd.to_datetime(stock_data['date'])
    unique_dates = pd.Series(stock_data['date'].unique()).sort_values()
    macro_df = generate_macro_data(unique_dates)
    macro_df.to_csv(os.path.join(BASE_DIR, "macro_indicators.csv"), index=False)
    print("Macroeconomic data generated.")
