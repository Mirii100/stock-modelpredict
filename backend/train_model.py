import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_absolute_error
import joblib
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def engineer_features(df):
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values(['code', 'date'])
    
    print("Calculating advanced technical indicators...")
    # Moving Averages
    df['sma_7'] = df.groupby('code')['close'].transform(lambda x: x.rolling(window=7).mean())
    df['sma_21'] = df.groupby('code')['close'].transform(lambda x: x.rolling(window=21).mean())
    df['ema_12'] = df.groupby('code')['close'].transform(lambda x: x.ewm(span=12).mean())
    df['ema_26'] = df.groupby('code')['close'].transform(lambda x: x.ewm(span=26).mean())
    
    # MACD
    df['macd'] = df['ema_12'] - df['ema_26']
    
    # RSI
    df['rsi_14'] = df.groupby('code')['close'].transform(lambda x: calculate_rsi(x))
    
    # Momentum & Volatility
    df['return_1d'] = df.groupby('code')['close'].transform(lambda x: x.pct_change(1))
    df['return_5d'] = df.groupby('code')['close'].transform(lambda x: x.pct_change(5))
    df['volatility_7d'] = df.groupby('code')['return_1d'].transform(lambda x: x.rolling(window=7).std())
    
    # Volume features
    df['volume_sma_7'] = df.groupby('code')['volume'].transform(lambda x: x.rolling(window=7).mean())
    df['volume_ratio'] = df['volume'] / (df['volume_sma_7'] + 1e-9)

    # Target: Next day's percentage change
    df['target'] = df.groupby('code')['close'].transform(lambda x: x.pct_change().shift(-1))

    # Date features
    df['day_of_week'] = df['date'].dt.dayofweek
    df['month'] = df['date'].dt.month
    
    # Drop rows with NaN or Inf
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()
    return df

def train_model():
    data_path = os.path.join(BASE_DIR, "consolidated_nse_data.csv")
    if not os.path.exists(data_path):
        print("Data not found. Run process_data.py first.")
        return

    print("Loading data for training...")
    df = pd.read_csv(data_path)
    
    df_feat = engineer_features(df)
    
    features = [
        'close', 'volume', 'sma_7', 'sma_21', 'macd', 'rsi_14', 
        'return_1d', 'return_5d', 'volatility_7d', 'volume_ratio',
        'day_of_week', 'month'
    ]
    
    X = df_feat[features]
    y = df_feat['target']
    
    # Time-series split
    split_idx = int(len(df_feat) * 0.9)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    print(f"Training robust XGBoost model on {len(X_train)} samples...")
    model = xgb.XGBRegressor(
        n_estimators=200,
        learning_rate=0.03,
        max_depth=8,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        tree_method='hist' # Faster training
    )
    
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=50)
    
    # Save model and feature metadata
    joblib.dump(model, os.path.join(BASE_DIR, "stock_model.joblib"))
    joblib.dump(features, os.path.join(BASE_DIR, "feature_cols.joblib"))
    print("Model and features saved.")
    
    # Generate and save latest predictions for ALL stocks
    print("Generating predictions for the entire market...")
    latest_dates = df_feat.groupby('code')['date'].max().reset_index()
    latest_feat = pd.merge(df_feat, latest_dates, on=['code', 'date'])
    
    latest_feat['predicted_return'] = model.predict(latest_feat[features])
    
    # Define recommendation logic
    def get_rec(ret):
        if ret > 0.02: return "Buy"
        if ret < -0.01: return "Avoid"
        return "Hold"
    
    latest_feat['recommendation'] = latest_feat['predicted_return'].apply(get_rec)
    
    # Save results for API
    output_cols = ['code', 'name', 'close', 'predicted_return', 'recommendation', 'date']
    latest_feat[output_cols].to_csv(os.path.join(BASE_DIR, "latest_predictions.csv"), index=False)
    print(f"Predictions saved for {len(latest_feat)} stocks.")

if __name__ == "__main__":
    train_model()
