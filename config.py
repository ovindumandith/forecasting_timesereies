"""
Configuration module for Time Series Forecasting System
Contains all constants, configuration parameters, and session state initialization
"""

import streamlit as st
from datetime import datetime

# App Configuration
APP_TITLE = "🔮 Enhanced Time Series Forecasting System"
APP_CAPTION = "Advanced forecasting with MASE metric and improved model selection"
PAGE_LAYOUT = "wide"

# Model Selection Metrics
AVAILABLE_METRICS = ["MAE", "MASE"]
DEFAULT_METRIC = "MAE"

# Grouping Patterns
GROUPING_PATTERNS = [
    "None",
    "Prefix (Before _)",
    "Group ID (SKU_G1.01 → SKU_G1)",
    "First Two Segments",
    "Custom Separator"
]

# Time Frequencies
TIME_FREQUENCIES = {
    'D': 'Daily',
    'W': 'Weekly',
    'M': 'Monthly'
}

# Default Parameters
DEFAULT_SEASONALITY = 12
DEFAULT_HORIZON = 6
DEFAULT_TRAIN_RATIO = 0.8
MIN_DATA_POINTS = 10

# Model Configuration Parameters
AR_MAX_LAGS = 10
MA_WINDOWS = [3, 6, 12]
EWMA_SPANS = [3, 6, 12]
MEDIAN_WINDOWS = [3, 6, 12]
WMA_WINDOWS = [3, 6]
ES_ALPHA_VALUES = [0.1, 0.3, 0.5, 0.7, 0.9]
ES_TREND_ALPHA_VALUES = [0.1, 0.3, 0.5]

# ARIMA Configurations
ARIMA_CONFIGS = [
    (1, 0, 0), (2, 0, 0),  # Pure AR
    (1, 0, 1), (0, 1, 1),  # MA components
    (1, 1, 0), (2, 1, 0),  # With differencing
    (1, 1, 1), (2, 0, 0)   # Mixed
]

# LightGBM Configurations
LIGHTGBM_CONFIGS = [
    {
        'name': 'LightGBM_Balanced',
        'params': {
            'n_estimators': 100,
            'max_depth': 4,
            'learning_rate': 0.05,
            'num_leaves': 15,
            'min_child_samples': 5,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'reg_alpha': 0.1,
            'reg_lambda': 0.1
        }
    },
    {
        'name': 'LightGBM_Shallow',
        'params': {
            'n_estimators': 150,
            'max_depth': 3,
            'learning_rate': 0.03,
            'num_leaves': 7,
            'min_child_samples': 10,
            'subsample': 0.7,
            'colsample_bytree': 0.7,
            'reg_alpha': 0.5,
            'reg_lambda': 0.5
        }
    },
    {
        'name': 'LightGBM_Deep',
        'params': {
            'n_estimators': 75,
            'max_depth': 6,
            'learning_rate': 0.1,
            'num_leaves': 31,
            'min_child_samples': 3,
            'subsample': 0.9,
            'colsample_bytree': 0.9,
            'reg_alpha': 0.01,
            'reg_lambda': 0.01
        }
    },
    {
        'name': 'LightGBM_Conservative',
        'params': {
            'n_estimators': 200,
            'max_depth': 2,
            'learning_rate': 0.02,
            'num_leaves': 4,
            'min_child_samples': 15,
            'subsample': 0.6,
            'colsample_bytree': 0.6,
            'reg_alpha': 1.0,
            'reg_lambda': 1.0,
            'min_gain_to_split': 0.1
        }
    },
    {
        'name': 'LightGBM_Ensemble',
        'params': {
            'n_estimators': 50,
            'max_depth': 4,
            'learning_rate': 0.08,
            'num_leaves': 12,
            'min_child_samples': 8,
            'subsample': 0.75,
            'colsample_bytree': 0.75,
            'reg_alpha': 0.3,
            'reg_lambda': 0.3,
            'feature_fraction_seed': 42,
            'bagging_seed': 42
        }
    }
]

# XGBoost Configurations  
XGBOOST_CONFIGS = [
    {'name': 'XGBoost_Light', 'n_estimators': 50, 'max_depth': 3, 'learning_rate': 0.1},
    {'name': 'XGBoost_Medium', 'n_estimators': 100, 'max_depth': 4, 'learning_rate': 0.05},
    {'name': 'XGBoost_Heavy', 'n_estimators': 150, 'max_depth': 5, 'learning_rate': 0.03}
]

# Feature Engineering Parameters
FEATURE_LAG_RANGE = 12
FEATURE_ROLLING_WINDOWS = [3, 6, 12]
FEATURE_EWM_SPANS = [3, 6]
PREDICTION_SMOOTHING_FACTOR = 0.3

# Visualization Configuration
CHART_HEIGHT = 500
CHART_THEME = "plotly"

def initialize_session_state():
    """Initialize all session state variables"""
    
    if 'past_forecasts' not in st.session_state:
        st.session_state.past_forecasts = []
    
    if 'current_forecast_result' not in st.session_state:
        st.session_state.current_forecast_result = None
    
    if 'current_forecast_metadata' not in st.session_state:
        st.session_state.current_forecast_metadata = None
    
    if 'loaded_data' not in st.session_state:
        st.session_state.loaded_data = None
    
    if 'uploaded_file_name' not in st.session_state:
        st.session_state.uploaded_file_name = None
    
    if 'model_selection_metric' not in st.session_state:
        st.session_state.model_selection_metric = DEFAULT_METRIC
    
    if 'forecast_adjustments' not in st.session_state:
        st.session_state.forecast_adjustments = {}
    
    if 'selected_models' not in st.session_state:
        st.session_state.selected_models = []
    
    if 'model_comparison_results' not in st.session_state:
        st.session_state.model_comparison_results = None

def get_example_data():
    """Get example data for demonstration"""
    return {
        'ItemNumber': ['ITEM001', 'ITEM001', 'SKU_G1.01', 'SKU_G1.02', 'SKU_G1.02', 'SKU_G2.01'],
        'Date': ['2023-01-01', '2023-01-02', '2023-01-01', '2023-01-01', '2023-01-02', '2023-01-01'],
        'Quantity': [23, 18, 27, 15, 20, 12]
    }

def get_models_info():
    """Get information about available models"""
    return {
        'Model': [
            'Naive / Baseline',
            'Moving Average (MA)',
            'Exponential Weighted MA (EWMA)',
            'AutoRegressive (AR)',
            'Exponential Smoothing (ES)',
            'Holt\'s Methods',
            'ARIMA',
            'SARIMAX',
            'ETS',
            'STL + ARIMA',
            'XGBoost',
            'LightGBM (Enhanced)',
            'Hybrid Models'
        ],
        'Best For': [
            'Baseline comparison',
            'Stable, non-seasonal data',
            'Recent trend emphasis',
            'Data with clear patterns',
            'Simple trending data',
            'Linear trends',
            'Complex patterns',
            'Seasonal data with trends',
            'Complex seasonal patterns',
            'Strong seasonality',
            'Non-linear patterns',
            'Fast, accurate predictions',
            'Combining statistical + ML'
        ],
        'Complexity': [
            'Very Low',
            'Low',
            'Low',
            'Medium',
            'Low',
            'Medium',
            'High',
            'High',
            'High',
            'High',
            'High',
            'High',
            'High'
        ],
        'Data Requirements': [
            'Minimal',
            'Low',
            'Low',
            'Medium',
            'Low',
            'Medium',
            'Medium',
            'High (seasonal)',
            'High (seasonal)',
            'Medium',
            'Medium-High',
            'Medium-High',
            'Medium-High'
        ]
    }
