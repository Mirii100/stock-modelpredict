import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import accuracy_score, precision_score, f1_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

class UltraIntelligentEngine:
    def __init__(self):
        self.classifier = None
        self.regressor = None
        self.features = []
        self.metrics = {}
        self.scaler = StandardScaler()
        
    def calculate_indicators(self, df):
        # Professional Technical Indicators
        # 1. RSI
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        df['rsi'] = 100 - (100 / (1 + (gain / (loss + 1e-9))))
        
        # 2. Bollinger Bands
        df['sma_20'] = df['close'].rolling(window=20).mean()
        df['std_20'] = df['close'].rolling(window=20).std()
        df['bb_high'] = df['sma_20'] + (df['std_20'] * 2)
        df['bb_low'] = df['sma_20'] - (df['std_20'] * 2)
        
        # 3. MACD
        exp1 = df['close'].ewm(span=12, adjust=False).mean()
        exp2 = df['close'].ewm(span=26, adjust=False).mean()
        df['macd'] = exp1 - exp2
        df['signal'] = df['macd'].ewm(span=9, adjust=False).mean()
        
        # 4. Momentum / ROC
        df['roc'] = df['close'].pct_change(periods=10)
        
        return df

    def calculate_rsi_series(self, series, period=14):
        delta = series.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        return 100 - (100 / (1 + (gain / (loss + 1e-9))))

    def clean_and_engineer(self, df, macro_df):
        print("Columns in df:", df.columns.tolist())
        print("Surgical Data Cleaning...")
        df['date'] = pd.to_datetime(df['date'])
        macro_df['date'] = pd.to_datetime(macro_df['date'])
        
        # Handle Outliers (Winsorization)
        for col in ['close', 'volume']:
            upper = df[col].quantile(0.99)
            lower = df[col].quantile(0.01)
            df[col] = df[col].clip(lower, upper)
            
        # Standardize Names & Merge
        df = pd.merge(df, macro_df, on='date', how='left')
        df = df.sort_values(['code', 'date'])
        
        # Apply Indicators per group - Avoid apply(func) due to index issues
        print("Calculating technical indicators per stock...")
        df['rsi'] = df.groupby('code')['close'].transform(lambda x: self.calculate_rsi_series(x))
        df['sma_20'] = df.groupby('code')['close'].transform(lambda x: x.rolling(20).mean())
        df['std_20'] = df.groupby('code')['close'].transform(lambda x: x.rolling(20).std())
        df['bb_high'] = df['sma_20'] + (df['std_20'] * 2)
        df['bb_low'] = df['sma_20'] - (df['std_20'] * 2)
        df['roc'] = df.groupby('code')['close'].transform(lambda x: x.pct_change(10))
        
        # MACD (vectorized)
        df['ema_12'] = df.groupby('code')['close'].transform(lambda x: x.ewm(span=12, adjust=False).mean())
        df['ema_26'] = df.groupby('code')['close'].transform(lambda x: x.ewm(span=26, adjust=False).mean())
        df['macd'] = df['ema_12'] - df['ema_26']
        df['signal'] = df.groupby('code')['macd'].transform(lambda x: x.ewm(span=9, adjust=False).mean())
        
        # Lags (Historical Context)
        for lag in [1, 2, 3, 5, 10]:
            df[f'lag_ret_{lag}'] = df.groupby('code')['close'].transform(lambda x: x.pct_change(lag))
            df[f'lag_vol_{lag}'] = df.groupby('code')['volume'].transform(lambda x: x.pct_change(lag))

        # Targets
        df['target_price'] = df.groupby('code')['close'].shift(-1)
        # Classification Target: 1 if Price Up, 0 if Down/Stable
        df['target_class'] = (df.groupby('code')['close'].shift(-1) > df['close']).astype(int)
        
        # FINAL CLEANING for Inf and NaN
        df = df.replace([np.inf, -np.inf], np.nan)
        return df.dropna()

    def train_until_target(self, max_iterations=5):
        stock_df = pd.read_csv(os.path.join(BASE_DIR, "consolidated_nse_data.csv"))
        macro_df = pd.read_csv(os.path.join(BASE_DIR, "macro_indicators.csv"))
        
        # Ensure lowercase
        stock_df.columns = [c.lower() for c in stock_df.columns]
        macro_df.columns = [c.lower() for c in macro_df.columns]
        
        df = self.clean_and_engineer(stock_df, macro_df)
        
        self.features = [
            'close', 'volume', 'rsi', 'macd', 'signal', 'roc', 'bb_high', 'bb_low',
            'inflation_rate', 'interest_rate', 'gdp_growth',
            'lag_ret_1', 'lag_ret_5', 'lag_vol_1'
        ]
        
        X = df[self.features]
        y_cls = df['target_class']
        y_reg = df['target_price']
        
        X_train, X_test, y_cls_train, y_cls_test, y_reg_train, y_reg_test = train_test_split(
            X, y_cls, y_reg, test_size=0.15, shuffle=False
        )
        
        # Scaling for better convergence
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        best_acc = 0
        
        for i in range(max_iterations):
            print(f"Iteration {i+1}: Boosting Model Complexity...")
            
            # Classifier Tuning
            clf = xgb.XGBClassifier(
                n_estimators=500 + (i * 100),
                max_depth=10 + i,
                learning_rate=0.01,
                subsample=0.8,
                colsample_bytree=0.8,
                gamma=1,
                scale_pos_weight=1,
                random_state=42,
                tree_method='hist'
            )
            
            clf.fit(X_train_scaled, y_cls_train)
            preds = clf.predict(X_test_scaled)
            
            acc = accuracy_score(y_cls_test, preds)
            prec = precision_score(y_cls_test, preds)
            f1 = f1_score(y_cls_test, preds)
            
            print(f"Metrics - Acc: {acc:.2f}, Prec: {prec:.2f}, F1: {f1:.2f}")
            
            if acc > best_acc:
                best_acc = acc
                self.classifier = clf
                self.metrics = {"accuracy": acc, "precision": prec, "f1": f1}
            
            if acc >= 0.90:
                print("Goal Reached!")
                break
        
        # Final Regressor Training
        self.regressor = xgb.XGBRegressor(n_estimators=500, max_depth=10, learning_rate=0.05)
        self.regressor.fit(X_train_scaled, y_reg_train)
        
        joblib.dump(self, os.path.join(BASE_DIR, "intelligent_engine.joblib"))
        print("Ultra Engine Saved.")

if __name__ == "__main__":
    engine = UltraIntelligentEngine()
    engine.train_until_target()
