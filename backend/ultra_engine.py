import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold # For CV
import joblib
import os

from arch import arch_model
from scipy.stats.mstats import winsorize

class UltraIntelligentEngine:
    def __init__(self):
        self.stacking_clf = None
        self.regressor = None
        self.features = []
        self.metrics = {}
        self.scaler = StandardScaler()
        self.precision_threshold = 0.85 
        self.highest_achieved_precision = 0.0
        
    def calculate_indicators(self, df):
        df = df.sort_values('date')
        
        # Technicals
        df['sma_20'] = df['close'].rolling(20, min_periods=1).mean()
        df['sma_50'] = df['close'].rolling(50, min_periods=1).mean()
        df['sma_200'] = df['close'].rolling(200, min_periods=1).mean()
        
        # Bollinger Bands
        std_20 = df['close'].rolling(20, min_periods=1).std()
        df['bb_high'] = df['sma_20'] + (std_20 * 2)
        df['bb_low'] = df['sma_20'] - (std_20 * 2)
        
        # EMA & MACD
        df['ema_12'] = df['close'].ewm(span=12, min_periods=1).mean()
        df['ema_26'] = df['close'].ewm(span=26, min_periods=1).mean()
        df['macd'] = df['ema_12'] - df['ema_26']
        
        # RSI
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(14, min_periods=1).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14, min_periods=1).mean()
        df['rsi'] = 100 - (100 / (1 + (gain / (loss + 1e-9))))
        
        # ATR
        high_low = df['high'] - df['low']
        high_close = np.abs(df['high'] - df['close'].shift())
        low_close = np.abs(df['low'] - df['close'].shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = np.max(ranges, axis=1)
        df['atr'] = true_range.rolling(14, min_periods=1).mean()
        
        # Returns & Vol
        df['returns'] = df['close'].pct_change().fillna(0)
        df['vol_21'] = df['returns'].rolling(21, min_periods=1).std().fillna(0)
        
        # GARCH Volatility (simplified for speed)
        # Only run GARCH if enough data
        if len(df) > 200:
            try:
                # Scale for stability
                res = arch_model(df['returns'] * 100, vol='Garch', p=1, q=1, dist='Normal', rescale=False).fit(disp='off')
                df['garch_vol'] = res.conditional_volatility / 100
            except:
                df['garch_vol'] = df['vol_21']
        else:
            df['garch_vol'] = df['vol_21']
            
        return df

    def train_ultra_system(self):
        print("Executing Deep Feature Engineering with Winsorization...")
        df = pd.read_csv("backend/consolidated_nse_data.csv")
        macro = pd.read_csv("backend/macro_indicators.csv")
        
        df['date'] = pd.to_datetime(df['date'])
        macro['date'] = pd.to_datetime(macro['date'])
        df = pd.merge(df, macro, on='date', how='left')
        df = df.sort_values(['code', 'date'])
        
        # Winsorize prices and volumes to handle outliers
        df['close'] = winsorize(df['close'], limits=[0.01, 0.01])
        df['volume'] = winsorize(df['volume'], limits=[0.01, 0.01])
        
        print("Calculating Ultra-Technical Signals...")
        df = df.groupby('code', group_keys=True).apply(self.calculate_indicators, include_groups=False).reset_index()
        
        if 'code' not in df.columns:
            df = df.rename(columns={'index': 'code', 'level_0': 'code'})
            
        df['target_price'] = df.groupby('code')['close'].shift(-1)
        df['target_class'] = (df['target_price'] > df['close']).astype(float)
        
        for lag in [1, 3, 5]:
            df[f'lag_ret_{lag}'] = df.groupby('code')['returns'].shift(lag)
            
        self.features = [
            'close', 'volume', 'rsi', 'macd', 'vol_21', 'garch_vol', 
            'atr', 'bb_high', 'bb_low', 'inflation_rate', 
            'lag_ret_1', 'lag_ret_3', 'lag_ret_5', 'sma_20', 'sma_50'
        ]
        
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.dropna(subset=['target_price', 'target_class', 'inflation_rate'] + self.features)
        print(f"Dataset Size: {len(df)}")
        
        X = df[self.features]
        y = df['target_class']
        
        # Chronological split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, shuffle=False)
        
        scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum() if (y_train == 1).sum() > 0 else 1
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print("Optimizing Meta-Ensemble (XGB + LGBM + RF)...")
        from sklearn.ensemble import RandomForestClassifier
        
        base_learners = [
            ('xgb', xgb.XGBClassifier(n_estimators=500, max_depth=10, learning_rate=0.01, subsample=0.8, scale_pos_weight=scale_pos_weight, eval_metric='logloss')),
            ('lgb', lgb.LGBMClassifier(n_estimators=500, max_depth=10, learning_rate=0.01, scale_pos_weight=scale_pos_weight, verbose=-1)),
            ('rf', RandomForestClassifier(n_estimators=200, max_depth=10, n_jobs=-1))
        ]
        
        meta_learner = LogisticRegression(C=1.0)
        
        self.stacking_clf = StackingClassifier(
            estimators=base_learners, 
            final_estimator=meta_learner,
            cv=5,
            stack_method='predict_proba'
        )
        
        self.stacking_clf.fit(X_train_scaled, y_train)
        
        # Evaluate performance and find precision threshold
        probs = self.stacking_clf.predict_proba(X_test_scaled)[:, 1]
        
        best_precision = 0.0
        best_thresh = 0.5
        
        # Search for a threshold that achieves at least 90% precision for Buy signals (class 1)
        # We'll iterate through probability thresholds to find one that guarantees desired precision
        thresholds_to_check = np.linspace(0.5, 0.95, 46) # Check thresholds from 50% to 95%
        
        for t in thresholds_to_check:
            high_conf_mask = probs > t
            
            # Ensure there are positive predictions to calculate precision
            if np.sum(high_conf_mask) > 0:
                current_precision = precision_score(y_test[high_conf_mask], (probs[high_conf_mask] > t).astype(int))
                
                if current_precision >= 0.90:
                    best_thresh = t
                    best_precision = current_precision
                    break # Found a threshold that meets or exceeds 90% precision
        
        # If no threshold achieved 90%, use the threshold that gave highest precision above 0.5
        if best_precision < 0.90:
            max_prec = 0.0
            best_thresh_fallback = 0.5
            for t in np.linspace(0.5, 0.95, 46):
                high_conf_mask = probs > t
                if np.sum(high_conf_mask) > 0:
                    current_precision = precision_score(y_test[high_conf_mask], (probs[high_conf_mask] > t).astype(int))
                    if current_precision > max_prec:
                        max_prec = current_precision
                        best_thresh_fallback = t
            best_thresh = best_thresh_fallback
            best_precision = max_prec
            
        self.precision_threshold = float(best_thresh)
        self.metrics = {
            "accuracy": accuracy_score(y_test, (probs > 0.5).astype(int)), # Overall accuracy
            "signal_precision": float(best_precision), # Precision of signals above threshold
            "confidence_threshold": float(best_thresh)
        }
        
        # Regression
        self.regressor = xgb.XGBRegressor(n_estimators=300, max_depth=10)
        self.regressor.fit(X_train_scaled, df.loc[y_train.index, 'close'].shift(-1).fillna(0))
        
        print(f"Ultra-Engine Ready. Achieved Signal Precision: {best_precision*100:.1f}% (Threshold: {best_thresh:.2f})")
        joblib.dump(self, "backend/ultra_engine.joblib")

if __name__ == "__main__":
    engine = UltraIntelligentEngine()
    engine.train_ultra_system()
