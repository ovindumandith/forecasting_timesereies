"""
Models Module for Time Series Forecasting System
Contains all forecasting model implementations
"""

import numpy as np
import pandas as pd
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.holtwinters import SimpleExpSmoothing, ExponentialSmoothing, Holt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.forecasting.stl import STLForecast
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')

from config import (
    AR_MAX_LAGS, MA_WINDOWS, EWMA_SPANS, MEDIAN_WINDOWS, WMA_WINDOWS,
    ES_ALPHA_VALUES, ES_TREND_ALPHA_VALUES, ARIMA_CONFIGS,
    LIGHTGBM_CONFIGS, XGBOOST_CONFIGS, PREDICTION_SMOOTHING_FACTOR
)
from metrics import safe_accuracy_calculation
from data_processing import create_features, create_advanced_features

def implement_naive_models(train_data, test_data, results):
    """
    Implement naive baseline models
    """
    # Naive Forecast (last value repeated)
    try:
        last_value = train_data['TransactionQty'].iloc[-1]
        naive_forecast = np.full(len(test_data), last_value)
        if len(test_data) > 0:
            accuracy, mae, mase = safe_accuracy_calculation(
                test_data['TransactionQty'], 
                naive_forecast,
                train_data['TransactionQty']
            )
            results['Naive'] = {
                'mae': mae, 
                'mase': mase,
                'accuracy': accuracy, 
                'params': {'method': 'last_value'}
            }
    except:
        pass
    
    # Naive with Drift
    try:
        if len(train_data) >= 2:
            first_value = train_data['TransactionQty'].iloc[0]
            last_value = train_data['TransactionQty'].iloc[-1]
            drift = (last_value - first_value) / (len(train_data) - 1)
            
            naive_drift_forecast = []
            for i in range(len(test_data)):
                value = last_value + drift * (i + 1)
                naive_drift_forecast.append(value)
            
            if len(test_data) > 0:
                accuracy, mae, mase = safe_accuracy_calculation(
                    test_data['TransactionQty'], 
                    naive_drift_forecast,
                    train_data['TransactionQty']
                )
                results['Naive_Drift'] = {
                    'mae': mae,
                    'mase': mase,
                    'accuracy': accuracy, 
                    'params': {'method': 'drift'}
                }
    except:
        pass
    
    return results

def implement_moving_average_models(train_data, test_data, results):
    """
    Implement various moving average models
    """
    # Simple Moving Average
    for window in MA_WINDOWS:
        try:
            if len(train_data) >= window:
                ma_value = train_data['TransactionQty'].iloc[-window:].mean()
                ma_forecast = np.full(len(test_data), ma_value)
                if len(test_data) > 0:
                    accuracy, mae, mase = safe_accuracy_calculation(
                        test_data['TransactionQty'], 
                        ma_forecast,
                        train_data['TransactionQty']
                    )
                    results[f'MA_{window}'] = {
                        'mae': mae,
                        'mase': mase,
                        'accuracy': accuracy, 
                        'params': {'window': window}
                    }
        except:
            continue
    
    # Exponentially Weighted Moving Average
    for span in EWMA_SPANS:
        try:
            if len(train_data) >= span:
                ewma_value = train_data['TransactionQty'].ewm(span=span).mean().iloc[-1]
                ewma_forecast = np.full(len(test_data), ewma_value)
                if len(test_data) > 0:
                    accuracy, mae, mase = safe_accuracy_calculation(
                        test_data['TransactionQty'], 
                        ewma_forecast,
                        train_data['TransactionQty']
                    )
                    results[f'EWMA_{span}'] = {
                        'mae': mae,
                        'mase': mase,
                        'accuracy': accuracy, 
                        'params': {'span': span, 'method': 'ewma'}
                    }
        except:
            continue
    
    # Median Forecast
    for window in MEDIAN_WINDOWS:
        try:
            if len(train_data) >= window:
                median_value = train_data['TransactionQty'].iloc[-window:].median()
                median_forecast = np.full(len(test_data), median_value)
                if len(test_data) > 0:
                    accuracy, mae, mase = safe_accuracy_calculation(
                        test_data['TransactionQty'], 
                        median_forecast,
                        train_data['TransactionQty']
                    )
                    results[f'Median_{window}'] = {
                        'mae': mae,
                        'mase': mase,
                        'accuracy': accuracy, 
                        'params': {'window': window, 'method': 'median'}
                    }
        except:
            continue
    
    # Weighted Moving Average
    for window in WMA_WINDOWS:
        try:
            if len(train_data) >= window:
                recent_values = train_data['TransactionQty'].iloc[-window:].values
                weights = np.arange(1, window + 1)
                wma_value = np.average(recent_values, weights=weights)
                wma_forecast = np.full(len(test_data), wma_value)
                if len(test_data) > 0:
                    accuracy, mae, mase = safe_accuracy_calculation(
                        test_data['TransactionQty'], 
                        wma_forecast,
                        train_data['TransactionQty']
                    )
                    results[f'WMA_{window}'] = {
                        'mae': mae,
                        'mase': mase,
                        'accuracy': accuracy,
                        'params': {'window': window, 'method': 'wma'}
                    }
        except:
            continue
    
    return results

def implement_autoregressive_models(train_data, test_data, results):
    """
    Implement AutoRegressive (AR) models
    """
    for lag in range(1, AR_MAX_LAGS + 1):
        try:
            if len(train_data) >= lag + 5:
                ar_model = AutoReg(train_data['TransactionQty'], lags=lag)
                ar_results = ar_model.fit()
                if len(test_data) > 0:
                    ar_forecast = ar_results.predict(
                        start=len(train_data), 
                        end=len(train_data) + len(test_data) - 1, 
                        dynamic=False
                    )
                    accuracy, mae, mase = safe_accuracy_calculation(
                        test_data['TransactionQty'], 
                        ar_forecast,
                        train_data['TransactionQty']
                    )
                    results[f'AR_{lag}'] = {
                        'mae': mae,
                        'mase': mase,
                        'accuracy': accuracy,
                        'params': {'lag': lag}
                    }
        except:
            continue
    
    return results

def implement_exponential_smoothing_models(train_data, test_data, results):
    """
    Implement Exponential Smoothing models
    """
    # Simple Exponential Smoothing (no trend)
    for alpha in ES_ALPHA_VALUES:
        try:
            model = sm.tsa.ExponentialSmoothing(
                train_data['TransactionQty'], 
                trend=None, 
                seasonal=None, 
                initialization_method="estimated"
            )
            model_results = model.fit(smoothing_level=alpha, optimized=False)
            if len(test_data) > 0:
                forecast = model_results.forecast(steps=len(test_data))
                accuracy, mae, mase = safe_accuracy_calculation(
                    test_data['TransactionQty'], 
                    forecast,
                    train_data['TransactionQty']
                )
                results[f'ES_Simple_{alpha}'] = {
                    'mae': mae,
                    'mase': mase,
                    'accuracy': accuracy,
                    'params': {'alpha': alpha, 'trend': None}
                }
        except:
            continue
    
    # Exponential Smoothing with Trend
    for alpha in ES_TREND_ALPHA_VALUES:
        try:
            model = sm.tsa.ExponentialSmoothing(
                train_data['TransactionQty'], 
                trend='add',
                seasonal=None, 
                initialization_method="estimated"
            )
            model_results = model.fit(smoothing_level=alpha, optimized=True)
            if len(test_data) > 0:
                forecast = model_results.forecast(steps=len(test_data))
                accuracy, mae, mase = safe_accuracy_calculation(
                    test_data['TransactionQty'], 
                    forecast,
                    train_data['TransactionQty']
                )
                results[f'ES_Trend_{alpha}'] = {
                    'mae': mae,
                    'mase': mase,
                    'accuracy': accuracy,
                    'params': {'alpha': alpha, 'trend': 'add'}
                }
        except:
            continue
    
    # Holt's Linear Trend Method
    try:
        holt_linear = Holt(
            train_data['TransactionQty'], 
            initialization_method="estimated"
        )
        holt_linear_result = holt_linear.fit(optimized=True)
        if len(test_data) > 0:
            holt_linear_forecast = holt_linear_result.forecast(steps=len(test_data))
            accuracy, mae, mase = safe_accuracy_calculation(
                test_data['TransactionQty'], 
                holt_linear_forecast,
                train_data['TransactionQty']
            )
            results['Holt_Linear'] = {
                'mae': mae,
                'mase': mase,
                'accuracy': accuracy,
                'params': {'model_type': 'holt_linear', 'damped': False}
            }
    except:
        pass
    
    # Holt's Damped Trend Method
    try:
        holt_damped = Holt(
            train_data['TransactionQty'],
            initialization_method="estimated",
            damped_trend=True
        )
        holt_damped_result = holt_damped.fit(optimized=True)
        if len(test_data) > 0:
            holt_damped_forecast = holt_damped_result.forecast(steps=len(test_data))
            accuracy, mae, mase = safe_accuracy_calculation(
                test_data['TransactionQty'], 
                holt_damped_forecast,
                train_data['TransactionQty']
            )
            results['Holt_Damped'] = {
                'mae': mae,
                'mase': mase,
                'accuracy': accuracy,
                'params': {'model_type': 'holt_damped', 'damped': True}
            }
    except:
        pass
    
    return results

def implement_arima_models(train_data, test_data, results):
    """
    Implement ARIMA models with different configurations
    """
    for p, d, q in ARIMA_CONFIGS:
        try:
            if len(train_data) >= 10:
                arima_model = ARIMA(train_data['TransactionQty'], order=(p, d, q))
                arima_result = arima_model.fit()
                if len(test_data) > 0:
                    arima_forecast = arima_result.forecast(steps=len(test_data))
                    accuracy, mae, mase = safe_accuracy_calculation(
                        test_data['TransactionQty'], 
                        arima_forecast,
                        train_data['TransactionQty']
                    )
                    results[f'ARIMA_{p}{d}{q}'] = {
                        'mae': mae,
                        'mase': mase,
                        'accuracy': accuracy,
                        'params': {'order': (p, d, q)}
                    }
        except:
            continue
    
    return results

def implement_seasonal_models(train_data, test_data, seasonality, results):
    """
    Implement seasonal models (SARIMAX, ETS, STL+ARIMA)
    """
    # SARIMAX Model
    if len(train_data) >= max(seasonality, 10):
        try:
            sarimax_model = SARIMAX(
                train_data['TransactionQty'], 
                order=(1, 1, 1), 
                seasonal_order=(1, 1, 1, seasonality)
            )
            sarimax_result = sarimax_model.fit(disp=False)
            if len(test_data) > 0:
                sarimax_forecast = sarimax_result.predict(
                    start=len(train_data), 
                    end=len(train_data) + len(test_data) - 1, 
                    typ='levels'
                )
                accuracy, mae, mase = safe_accuracy_calculation(
                    test_data['TransactionQty'], 
                    sarimax_forecast,
                    train_data['TransactionQty']
                )
                results['SARIMAX'] = {
                    'mae': mae,
                    'mase': mase,
                    'accuracy': accuracy, 
                    'params': {'order': (1,1,1), 'seasonal_order': (1,1,1,seasonality)}
                }
        except:
            pass
    
    # ETS Model
    if len(train_data) >= max(seasonality, 10):
        try:
            ets_model = ExponentialSmoothing(
                train_data['TransactionQty'], 
                trend='add', 
                seasonal='add', 
                seasonal_periods=seasonality
            )
            ets_result = ets_model.fit()
            if len(test_data) > 0:
                ets_forecast = ets_result.predict(
                    start=len(train_data), 
                    end=len(train_data) + len(test_data) - 1
                )
                accuracy, mae, mase = safe_accuracy_calculation(
                    test_data['TransactionQty'], 
                    ets_forecast,
                    train_data['TransactionQty']
                )
                results['ETS'] = {
                    'mae': mae,
                    'mase': mase,
                    'accuracy': accuracy, 
                    'params': {'trend': 'add', 'seasonal': 'add'}
                }
        except:
            pass
    
    # STL + ARIMA Model
    if len(train_data) >= 10:
        try:
            stlf = STLForecast(
                train_data['TransactionQty'], 
                ARIMA, 
                model_kwargs={"order": (1, 1, 0)}
            )
            stlf_result = stlf.fit()
            if len(test_data) > 0:
                stl_forecast = stlf_result.forecast(steps=len(test_data))
                accuracy, mae, mase = safe_accuracy_calculation(
                    test_data['TransactionQty'], 
                    stl_forecast,
                    train_data['TransactionQty']
                )
                results['STL+ARIMA'] = {
                    'mae': mae,
                    'mase': mase,
                    'accuracy': accuracy, 
                    'params': {'decomposition': 'STL', 'model': 'ARIMA(1,1,0)'}
                }
        except:
            pass
    
    return results

def implement_xgboost_models(train_data, test_data, results):
    """
    Implement XGBoost models
    """
    try:
        import xgboost as xgb
        
        if len(train_data) >= 12:
            # Prepare training data
            train_features = create_features(train_data['TransactionQty'])
            X_train = train_features.drop('y', axis=1)
            y_train = train_features['y']
            
            if len(X_train) > 0:
                for config in XGBOOST_CONFIGS:
                    try:
                        xgb_model = xgb.XGBRegressor(
                            n_estimators=config['n_estimators'],
                            max_depth=config['max_depth'],
                            learning_rate=config['learning_rate'],
                            random_state=42,
                            objective='reg:squarederror'
                        )
                        xgb_model.fit(X_train, y_train)
                        
                        # Make predictions
                        xgb_predictions = []
                        full_data = train_data['TransactionQty'].values.tolist()
                        
                        for _ in range(len(test_data)):
                            recent_data = pd.Series(full_data[-12:])
                            features_df = create_features(recent_data)
                            if len(features_df) > 0:
                                X_pred = features_df.drop('y', axis=1).iloc[-1:].values
                                pred = xgb_model.predict(X_pred)[0]
                                pred = max(0, pred)
                                xgb_predictions.append(pred)
                                full_data.append(pred)
                            else:
                                break
                        
                        if len(xgb_predictions) == len(test_data):
                            accuracy, mae, mase = safe_accuracy_calculation(
                                test_data['TransactionQty'], 
                                np.array(xgb_predictions),
                                train_data['TransactionQty']
                            )
                            results[config['name']] = {
                                'mae': mae,
                                'mase': mase,
                                'accuracy': accuracy,
                                'params': config
                            }
                    except:
                        continue
    except ImportError:
        pass
    
    return results

def implement_lightgbm_models(train_data, test_data, results):
    """
    Implement enhanced LightGBM models with multiple configurations
    """
    try:
        import lightgbm as lgb
        
        # Test each LightGBM configuration
        for config in LIGHTGBM_CONFIGS:
            try:
                if len(train_data) >= 15:
                    # Prepare training data with advanced features
                    train_features = create_advanced_features(train_data['TransactionQty'])
                    X_train = train_features.drop('y', axis=1)
                    y_train = train_features['y']
                    
                    if len(X_train) > 5:
                        # Train LightGBM model
                        lgb_model = lgb.LGBMRegressor(
                            **config['params'],
                            random_state=42,
                            verbosity=-1,
                            force_row_wise=True
                        )
                        lgb_model.fit(X_train, y_train)
                        
                        # Make predictions for test set
                        lgb_predictions = []
                        full_data = train_data['TransactionQty'].values.tolist()
                        
                        for _ in range(len(test_data)):
                            # Use more historical data for prediction
                            lookback = min(30, len(full_data))
                            recent_data = pd.Series(full_data[-lookback:])
                            features_df = create_advanced_features(recent_data)
                            
                            if len(features_df) > 0:
                                X_pred = features_df.drop('y', axis=1).iloc[-1:].values
                                pred = lgb_model.predict(X_pred)[0]
                                
                                # Apply smoothing to avoid sudden jumps
                                if len(lgb_predictions) > 0:
                                    pred = PREDICTION_SMOOTHING_FACTOR * lgb_predictions[-1] + \
                                           (1 - PREDICTION_SMOOTHING_FACTOR) * pred
                                
                                pred = max(0, pred)
                                lgb_predictions.append(pred)
                                full_data.append(pred)
                            else:
                                # Fallback to last known value
                                pred = full_data[-1] if full_data else 0
                                lgb_predictions.append(pred)
                                full_data.append(pred)
                        
                        if len(lgb_predictions) == len(test_data):
                            accuracy, mae, mase = safe_accuracy_calculation(
                                test_data['TransactionQty'],
                                np.array(lgb_predictions),
                                train_data['TransactionQty']
                            )
                            results[config['name']] = {
                                'mae': mae,
                                'mase': mase,
                                'accuracy': accuracy,
                                'params': config['params']
                            }
            except Exception as e:
                print(f"Error with {config['name']}: {e}")
                continue
        
        # Hybrid LightGBM + Moving Average Model
        if len(train_data) >= 15:
            try:
                # Get simple moving average as a baseline
                ma_window = min(6, len(train_data) // 2)
                ma_baseline = train_data['TransactionQty'].iloc[-ma_window:].mean()
                
                # Prepare training data
                train_features = create_advanced_features(train_data['TransactionQty'])
                X_train = train_features.drop('y', axis=1)
                y_train = train_features['y']
                
                if len(X_train) > 5:
                    # Train LightGBM to predict residuals from moving average
                    y_train_residuals = y_train - ma_baseline
                    
                    lgb_hybrid = lgb.LGBMRegressor(
                        n_estimators=100,
                        max_depth=3,
                        learning_rate=0.05,
                        num_leaves=7,
                        min_child_samples=10,
                        subsample=0.7,
                        colsample_bytree=0.7,
                        reg_alpha=0.5,
                        reg_lambda=0.5,
                        random_state=42,
                        verbosity=-1
                    )
                    lgb_hybrid.fit(X_train, y_train_residuals)
                    
                    # Make hybrid predictions
                    hybrid_predictions = []
                    full_data = train_data['TransactionQty'].values.tolist()
                    
                    for _ in range(len(test_data)):
                        # Update moving average baseline
                        recent_window = full_data[-ma_window:]
                        current_baseline = np.mean(recent_window)
                        
                        # Predict residual with LightGBM
                        lookback = min(30, len(full_data))
                        recent_data = pd.Series(full_data[-lookback:])
                        features_df = create_advanced_features(recent_data)
                        
                        if len(features_df) > 0:
                            X_pred = features_df.drop('y', axis=1).iloc[-1:].values
                            residual_pred = lgb_hybrid.predict(X_pred)[0]
                            
                            # Combine baseline and residual
                            pred = current_baseline + residual_pred
                            pred = max(0, pred)
                        else:
                            pred = current_baseline
                        
                        hybrid_predictions.append(pred)
                        full_data.append(pred)
                    
                    if len(hybrid_predictions) == len(test_data):
                        accuracy, mae, mase = safe_accuracy_calculation(
                            test_data['TransactionQty'],
                            np.array(hybrid_predictions),
                            train_data['TransactionQty']
                        )
                        results['LightGBM_Hybrid_MA'] = {
                            'mae': mae,
                            'mase': mase,
                            'accuracy': accuracy,
                            'params': {'type': 'hybrid', 'baseline': 'moving_average'}
                        }
            except Exception as e:
                print(f"Error with hybrid model: {e}")
    
    except ImportError:
        print("LightGBM not installed")
    
    return results

def implement_all_models(train_data, test_data, seasonality):
    """
    Implement all available models
    
    Args:
        train_data: Training dataset
        test_data: Test dataset
        seasonality: Seasonal period
    
    Returns:
        Dictionary of model results
    """
    results = {}
    
    # Implement each model category
    results = implement_naive_models(train_data, test_data, results)
    results = implement_moving_average_models(train_data, test_data, results)
    results = implement_autoregressive_models(train_data, test_data, results)
    results = implement_exponential_smoothing_models(train_data, test_data, results)
    results = implement_arima_models(train_data, test_data, results)
    results = implement_seasonal_models(train_data, test_data, seasonality, results)
    results = implement_xgboost_models(train_data, test_data, results)
    results = implement_lightgbm_models(train_data, test_data, results)
    
    return results

def generate_best_model_forecast(best_model_key, best_result, resampled_df, horizon):
    """
    Generate forecast using the best model
    
    Args:
        best_model_key: Name of the best model
        best_result: Results dictionary for the best model
        resampled_df: Full resampled dataframe
        horizon: Number of periods to forecast
    
    Returns:
        Array of forecasted values
    """
    
    # Determine model type and generate forecast
    if 'AR_' in best_model_key:
        lag = best_result['params']['lag']
        ar_model_s = AutoReg(resampled_df['TransactionQty'], lags=lag)
        ar_results_s = ar_model_s.fit()
        return ar_results_s.predict(
            start=len(resampled_df), 
            end=len(resampled_df) + horizon - 1, 
            dynamic=False
        )
        
    elif 'ES_' in best_model_key:
        alpha = best_result['params']['alpha']
        trend = best_result['params'].get('trend', None)
        
        model_s = sm.tsa.ExponentialSmoothing(
            resampled_df['TransactionQty'], 
            trend=trend, 
            seasonal=None, 
            initialization_method="estimated"
        )
        if trend is None:
            model_results_s = model_s.fit(smoothing_level=alpha, optimized=False)
        else:
            model_results_s = model_s.fit(smoothing_level=alpha, optimized=True)
        
        return model_results_s.forecast(steps=horizon)
        
    elif best_model_key == 'Holt_Linear':
        holt_model_s = Holt(
            resampled_df['TransactionQty'], 
            initialization_method="estimated",
            damped_trend=False
        )
        holt_result_s = holt_model_s.fit(optimized=True)
        return holt_result_s.forecast(steps=horizon)
        
    elif best_model_key == 'Holt_Damped':
        holt_model_s = Holt(
            resampled_df['TransactionQty'],
            initialization_method="estimated",
            damped_trend=True
        )
        holt_result_s = holt_model_s.fit(optimized=True)
        return holt_result_s.forecast(steps=horizon)
        
    elif best_model_key == 'Naive':
        last_value = resampled_df['TransactionQty'].iloc[-1]
        return np.full(horizon, last_value)
        
    elif best_model_key == 'Naive_Drift':
        first_value = resampled_df['TransactionQty'].iloc[0]
        last_value = resampled_df['TransactionQty'].iloc[-1]
        drift = (last_value - first_value) / (len(resampled_df) - 1)
        return np.array([last_value + drift * (i + 1) for i in range(horizon)])
        
    elif 'MA_' in best_model_key:
        window = best_result['params']['window']
        ma_value = resampled_df['TransactionQty'].iloc[-window:].mean()
        return np.full(horizon, ma_value)
        
    elif 'EWMA_' in best_model_key:
        span = best_result['params']['span']
        ewma_value = resampled_df['TransactionQty'].ewm(span=span).mean().iloc[-1]
        return np.full(horizon, ewma_value)
        
    elif 'Median_' in best_model_key:
        window = best_result['params']['window']
        median_value = resampled_df['TransactionQty'].iloc[-window:].median()
        return np.full(horizon, median_value)
        
    elif 'WMA_' in best_model_key:
        window = best_result['params']['window']
        recent_values = resampled_df['TransactionQty'].iloc[-window:].values
        weights = np.arange(1, window + 1)
        wma_value = np.average(recent_values, weights=weights)
        return np.full(horizon, wma_value)
        
    elif 'ARIMA_' in best_model_key:
        order = best_result['params']['order']
        arima_model_s = ARIMA(resampled_df['TransactionQty'], order=order)
        arima_result_s = arima_model_s.fit()
        return arima_result_s.forecast(steps=horizon)
        
    elif best_model_key == 'SARIMAX':
        seasonal_order = best_result['params']['seasonal_order']
        order = best_result['params']['order']
        sarimax_model_s = SARIMAX(
            resampled_df['TransactionQty'],
            order=order,
            seasonal_order=seasonal_order
        )
        sarimax_result_s = sarimax_model_s.fit(disp=False)
        return sarimax_result_s.predict(
            start=len(resampled_df),
            end=len(resampled_df) + horizon - 1,
            typ='levels'
        )
        
    elif best_model_key == 'ETS':
        ets_model_s = ExponentialSmoothing(
            resampled_df['TransactionQty'],
            trend='add',
            seasonal='add',
            seasonal_periods=12
        )
        ets_result_s = ets_model_s.fit()
        return ets_result_s.predict(
            start=len(resampled_df),
            end=len(resampled_df) + horizon - 1
        )
        
    elif best_model_key == 'STL+ARIMA':
        stlf_s = STLForecast(
            resampled_df['TransactionQty'],
            ARIMA,
            model_kwargs={"order": (1, 1, 0)}
        )
        stlf_result_s = stlf_s.fit()
        return stlf_result_s.forecast(steps=horizon)
    
    # For LightGBM and XGBoost models, need special handling
    elif 'LightGBM' in best_model_key or 'XGBoost' in best_model_key:
        # This would require retraining on full data
        # For now, return a simple forecast
        last_value = resampled_df['TransactionQty'].iloc[-1]
        return np.full(horizon, last_value)
    
    else:
        # Default fallback
        last_value = resampled_df['TransactionQty'].iloc[-1]
        return np.full(horizon, last_value)

def create_ensemble_forecast(resampled_df, results, horizon, top_n=3):
    """
    Create an ensemble forecast using top N models
    
    Args:
        resampled_df: Full dataset
        results: Dictionary of all model results
        horizon: Forecast horizon
        top_n: Number of top models to include
        
    Returns:
        Ensemble forecast array
    """
    # Get top N models by MAE
    sorted_models = sorted(results.items(), key=lambda x: x[1]['mae'])[:top_n]
    
    forecasts = []
    weights = []
    
    for model_name, model_result in sorted_models:
        # Generate forecast for this model
        forecast = generate_best_model_forecast(
            model_name, 
            model_result, 
            resampled_df, 
            horizon
        )
        forecasts.append(forecast)
        
        # Weight inversely proportional to MAE
        weight = 1 / (model_result['mae'] + 1e-10)
        weights.append(weight)
    
    # Normalize weights
    weights = np.array(weights) / sum(weights)
    
    # Create weighted average
    ensemble_forecast = np.zeros(horizon)
    for forecast, weight in zip(forecasts, weights):
        ensemble_forecast += forecast * weight
    
    return ensemble_forecast
