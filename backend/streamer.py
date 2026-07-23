import pandas as pd
import json
import time
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def run_streamer():
    print("Starting Live NSE Market Streamer Simulation...")
    df = pd.read_csv(os.path.join(BASE_DIR, "consolidated_nse_data.csv"))
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date')
    
    # Get all unique dates for the last 100 trading days to simulate "Live"
    unique_dates = sorted(df['date'].unique())[-100:]
    
    for current_date in unique_dates:
        # Extract data for all stocks for the "current" simulation date
        market_snapshot = df[df['date'] == current_date]
        
        # Save to live_state.json
        state = {
            "last_update": current_date.strftime('%Y-%m-%d %H:%M:%S'),
            "data": market_snapshot[['code', 'name', 'close', 'volume']].to_dict(orient='records')
        }
        
        with open(os.path.join(BASE_DIR, "live_state.json"), "w") as f:
            json.dump(state, f)
            
        print(f"Market Stream Updated: {current_date.strftime('%Y-%m-%d')}")
        time.sleep(5) # Update every 5 seconds

if __name__ == "__main__":
    run_streamer()
