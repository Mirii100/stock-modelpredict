from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import numpy as np
import joblib
import json
import os
from ultra_engine import UltraIntelligentEngine

# Define base directory relative to this file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = FastAPI(title="NSE Ultra-Terminal (90%+ Precision)")

app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

ENGINE = None
engine_path = os.path.join(BASE_DIR, "ultra_engine.joblib")
if os.path.exists(engine_path):
    ENGINE = joblib.load(engine_path)

FULL_DATA = pd.read_csv(os.path.join(BASE_DIR, "consolidated_nse_data.csv"))
FULL_DATA['date'] = pd.to_datetime(FULL_DATA['date'])
MACRO_DATA = pd.read_csv(os.path.join(BASE_DIR, "macro_indicators.csv"))
MACRO_DATA['date'] = pd.to_datetime(MACRO_DATA['date'])

@app.get("/live-market")
async def live_market():
    live_state_path = os.path.join(BASE_DIR, "live_state.json")
    if not os.path.exists(live_state_path):
        raise HTTPException(status_code=404, detail="Stream not active")
        
    with open(live_state_path, "r") as f:
        live_json = json.load(f)
        
    sim_date = pd.to_datetime(live_json['last_update'])
    
    results = []
    
    codes = [r['code'] for r in live_json['data']]
    
    context = FULL_DATA[FULL_DATA['date'] < sim_date].groupby('code').tail(756) # Use sufficient context for SMAs
    
    live_df_snapshot = pd.DataFrame(live_json['data'])
    live_df_snapshot['date'] = sim_date
    
    macro_row = MACRO_DATA[MACRO_DATA['date'] <= sim_date].iloc[-1:]
    live_df_snapshot = pd.merge(live_df_snapshot, macro_row, on='date', how='left')
    
    processed_rows = []
    for code, group in pd.concat([context, live_df_snapshot]).groupby('code'):
        if code not in codes: continue
        
        feat_group = ENGINE.calculate_indicators(group)
        current_tick = feat_group.iloc[-1:].copy()
        
        # Add long-term outlook (SMAs)
        # These are historical trend indicators, not future predictions
        current_tick['outlook_1y'] = current_tick['sma_252'] if pd.notna(current_tick['sma_252']) else current_tick['close']
        current_tick['outlook_2y'] = current_tick['sma_504'] if pd.notna(current_tick['sma_504']) else current_tick['close']
        current_tick['outlook_3y'] = current_tick['sma_756'] if pd.notna(current_tick['sma_756']) else current_tick['close']
        
        processed_rows.append(current_tick)
        
    final_live = pd.concat(processed_rows)
    
    X = final_live[ENGINE.features]
    X_scaled = ENGINE.scaler.transform(X)
    
    # Stacking Inference
    probs = ENGINE.stacking_clf.predict_proba(X_scaled)[:, 1]
    targets = ENGINE.regressor.predict(X_scaled)
    
    # Filter for high precision signals
    high_conf_predictions = probs > ENGINE.precision_threshold
    
    results = []
    for i, (_, row) in enumerate(final_live.iterrows()):
        prob = float(probs[i])
        rec = "Hold"
        is_high_precision = False
        
        if prob > ENGINE.precision_threshold:
            rec = "Strong Buy"
            is_high_precision = True
        elif prob < (1 - ENGINE.precision_threshold):
            rec = "Strong Avoid"
            is_high_precision = True
        
        results.append({
            "code": row['code'],
            "name": row['name'],
            "price": float(row['close']),
            "target": float(targets[i]),
            "confidence": prob,
            "recommendation": rec,
            "is_high_precision": is_high_precision,
            "outlook_1y": float(row.get('outlook_1y', row['close'])),
            "outlook_2y": float(row.get('outlook_2y', row['close'])),
            "outlook_3y": float(row.get('outlook_3y', row['close']))
        })
    
    # Alphabetical sorting
    results.sort(key=lambda x: x['code'])
    
    return {
        "timestamp": live_json['last_update'],
        "market": results,
        "metrics": {
            "global_accuracy": ENGINE.metrics['accuracy'],
            "signal_precision": ENGINE.metrics['signal_precision'] # This is the precision achieved by the filtered signals
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
