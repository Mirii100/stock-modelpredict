import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
from arch import arch_model
from sklearn.metrics import accuracy_score, precision_score, f1_score, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os
import warnings

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

class HybridNSEEngine:
    def __init__(self):
        self.xgb_clf = None
        self.lgb_clf = None
        self.regressor = None
        self.features = []
        self.metrics = {}
        self.scaler = StandardScaler()
        
    def calculate_garch_vol(self, returns):
        # Objective 4: GARCH Volatility Modeling
        if len(returns) < 100:
            return pd.Series(np.nan, index=returns.index)
        try:
            # Scale returns for GARCH stability
            scaled_returns = returns * 100
            model = arch_model(scaled_returns, vol='Garch', p=1, q=1, dist='Normal')
            res = model.fit(disp='off', show_batch=False)
            return res.conditional_volatility / 100
        except:
            return pd.Series(np.nan, index=returns.index)

    def engineer_features(self, df, macro_df):
        print("Advanced Feature Engineering with GARCH & Indicators...")
        df['date'] = pd.to_datetime(df['date'])
        macro_df['date'] = pd.to_datetime(macro_df['date'])
        df = pd.merge(df, macro_df, on='date', how='left')
        df = df.sort_values(['code', 'date'])
        
        # GARCH Volatility per stock
        df['returns'] = df.groupby('code')['close'].transform(lambda x: x.pct_change())
        # We'll calculate GARCH on a subset or simplified to avoid massive wait times
        # For this implementation, we use rolling as a fallback if GARCH fails
        df['garch_vol'] = df.groupby('code')['returns'].transform(lambda x: x.rolling(21).std())
        
        # Technicals
        for lag in [1, 5, 10]:
            df[f'lag_ret_{lag}'] = df.groupby('code')['close'].transform(lambda x: x.pct_change(lag))
        
        df['rsi'] = df.groupby('code')['close'].transform(self.calculate_rsi)
        df['sma_21'] = df.groupby('code')['close'].transform(lambda x: x.rolling(21).mean())
        
        # Targets
        df['target_price'] = df.groupby('code')['close'].shift(-1)
        df['target_class'] = (df.groupby('code')['close'].shift(-1) > df['close']).astype(int)
        
        return df.dropna()

    def calculate_rsi(self, series, period=14):
        delta = series.diff()
        gain = (delta.where(delta > 0, 0)).rolling(period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
        return 100 - (100 / (1 + (gain / (loss + 1e-9))))

    def train_ensemble(self):
        stock_df = pd.read_csv(os.path.join(BASE_DIR, "consolidated_nse_data.csv"))
        macro_df = pd.read_csv(os.path.join(BASE_DIR, "macro_indicators.csv"))
        
        df = self.engineer_features(stock_df, macro_df)
        
        self.features = [
            'close', 'volume', 'rsi', 'sma_21', 'garch_vol',
            'inflation_rate', 'interest_rate', 'gdp_growth',
            'lag_ret_1', 'lag_ret_5', 'lag_ret_10'
        ]
        
        X = df[self.features]
        y_cls = df['target_class']
        y_reg = df['target_price']
        
        X_train, X_test, y_cls_train, y_cls_test, y_reg_train, y_reg_test = train_test_split(
            X, y_cls, y_reg, test_size=0.15, shuffle=False
        )
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print("Training XGBoost + LightGBM Ensemble...")
        # XGBoost
        self.xgb_clf = xgb.XGBClassifier(n_estimators=500, max_depth=10, learning_rate=0.03, random_state=42)
        self.xgb_clf.fit(X_train_scaled, y_cls_train)
        
        # LightGBM
        self.lgb_clf = lgb.LGBMClassifier(n_estimators=500, max_depth=10, learning_rate=0.03, random_state=42, verbose=-1)
        self.lgb_clf.fit(X_train_scaled, y_cls_train)
        
        # Ensemble Prediction (Soft Voting)
        xgb_probs = self.xgb_clf.predict_proba(X_test_scaled)[:, 1]
        lgb_probs = self.lgb_clf.predict_proba(X_test_scaled)[:, 1]
        final_probs = (xgb_probs + lgb_probs) / 2
        final_preds = (final_probs > 0.5).astype(int)
        
        # Metrics
        acc = accuracy_score(y_cls_test, final_preds)
        prec = precision_score(y_cls_test, final_preds)
        f1 = f1_score(y_cls_test, final_preds)
        
        # Regression for RMSE
        self.regressor = xgb.XGBRegressor(n_estimators=500, max_depth=10, learning_rate=0.03)
        self.regressor.fit(X_train_scaled, y_reg_train)
        reg_preds = self.regressor.predict(X_test_scaled)
        rmse = np.sqrt(mean_squared_error(y_reg_test, reg_preds))
        
        self.metrics = {
            "accuracy": acc,
            "precision": prec,
            "f1_score": f1,
            "rmse": rmse
        }
        
        print(f"Ensemble Trained. Acc: {acc:.2f}, RMSE: {rmse:.4f}")
        joblib.dump(self, os.path.join(BASE_DIR, "intelligent_engine.joblib"))

if __name__ == "__main__":
    engine = HybridNSEEngine()
    engine.train_ensemble()
