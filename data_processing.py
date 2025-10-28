"""
Data Processing Module for Time Series Forecasting System
Handles data loading, grouping, aggregation, and preprocessing
"""

import pandas as pd
import numpy as np
import streamlit as st
from datetime import datetime, timedelta

def load_csv_file(uploaded_file):
    """
    Load CSV file from uploaded file
    
    Args:
        uploaded_file: Streamlit uploaded file object
    
    Returns:
        DataFrame or None if error
    """
    try:
        df = pd.read_csv(uploaded_file)
        return df
    except Exception as e:
        st.error(f"Error loading CSV file: {str(e)}")
        return None

def extract_group_name(item_name, grouping_pattern, custom_separator=None):
    """
    Extract group name from item name based on pattern
    
    Args:
        item_name: Original item name
        grouping_pattern: Pattern to use for grouping
        custom_separator: Custom separator for splitting (if applicable)
    
    Returns:
        Extracted group name
    """
    if grouping_pattern == "None":
        return item_name
    elif grouping_pattern == "Prefix (Before _)":
        return item_name.split('_')[0] if '_' in item_name else item_name
    elif grouping_pattern == "Group ID (SKU_G1.01 → SKU_G1)":
        # Extract pattern like SKU_G1.01 → SKU_G1
        # This handles: SKU_G1.01, SKU_G1.02, SKU_A5.03, etc.
        if '_' in item_name and '.' in item_name:
            # Split by underscore first
            parts = item_name.split('_')
            if len(parts) >= 2:
                # Take the prefix (e.g., "SKU")
                prefix = parts[0]
                # Take the second part and split by dot (e.g., "G1.01" → "G1")
                group_id = parts[1].split('.')[0] if '.' in parts[1] else parts[1]
                return f"{prefix}_{group_id}"
        return item_name
    elif grouping_pattern == "First Two Segments":
        parts = item_name.split('_')
        return '_'.join(parts[:2]) if len(parts) >= 2 else item_name
    elif grouping_pattern == "Custom Separator":
        if custom_separator:
            return item_name.split(custom_separator)[0] if custom_separator in item_name else item_name
        return item_name
    return item_name

def aggregate_items_by_group(df, grouping_pattern, custom_separator=None):
    """
    Aggregate items by group pattern
    
    Args:
        df: Input DataFrame with ItemNumber, Date, Quantity columns
        grouping_pattern: Pattern to use for grouping
        custom_separator: Custom separator for splitting (if applicable)
    
    Returns:
        Tuple of (aggregated_df, group_mapping_df)
    """
    df_copy = df.copy()
    df_copy['GroupName'] = df_copy['ItemNumber'].apply(
        lambda x: extract_group_name(x, grouping_pattern, custom_separator)
    )
    
    # Aggregate by group and date
    aggregated = df_copy.groupby(['GroupName', 'Date']).agg({
        'Quantity': 'sum',
        'ItemNumber': lambda x: ', '.join(sorted(set(x)))  # Keep track of original items
    }).reset_index()
    
    aggregated = aggregated.rename(columns={'GroupName': 'ItemNumber', 'ItemNumber': 'OriginalItems'})
    
    return aggregated, df_copy[['ItemNumber', 'GroupName']].drop_duplicates()

def prepare_time_series_data(item_data, grouping_parameter='D'):
    """
    Prepare time series data for modeling
    
    Args:
        item_data: DataFrame with Date and Quantity columns
        grouping_parameter: Time frequency ('D', 'W', 'M')
    
    Returns:
        Resampled DataFrame with TransactionQty column
    """
    df = item_data.sort_values('Date')
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.groupby('Date')['Quantity'].sum().reset_index()
    df = df.set_index('Date')
    df.columns = ['TransactionQty']
    
    # Handle missing dates and resample based on grouping parameter
    if grouping_parameter == 'D':
        resampled_df = df.resample('D').sum().fillna(0)
    elif grouping_parameter == 'W':
        resampled_df = df.resample('W').sum().fillna(0)
    elif grouping_parameter == 'M':
        resampled_df = df.resample('ME').sum().fillna(0)
    else:
        resampled_df = df
    
    return resampled_df

def split_data_for_validation(df, train_ratio=0.8, min_train_size=10):
    """
    Split data into training and test sets for validation
    
    Args:
        df: Input DataFrame
        train_ratio: Proportion of data for training
        min_train_size: Minimum training set size
    
    Returns:
        Tuple of (train_data, test_data)
    """
    train_size = max(min_train_size, int(len(df) * train_ratio))
    train_data = df.iloc[:train_size]
    test_data = df.iloc[train_size:]
    
    return train_data, test_data

def create_features(data, lag_range=6):
    """
    Create basic features for machine learning models
    
    Args:
        data: Time series data
        lag_range: Number of lag features to create
    
    Returns:
        DataFrame with features
    """
    df = pd.DataFrame({'y': data.values})
    
    # Lag features
    for i in range(1, lag_range + 1):
        df[f'lag_{i}'] = df['y'].shift(i)
    
    # Rolling statistics
    df['rolling_mean_3'] = df['y'].rolling(window=3).mean()
    df['rolling_std_3'] = df['y'].rolling(window=3).std()
    df['rolling_mean_6'] = df['y'].rolling(window=6).mean()
    
    # Drop NaN rows
    df = df.dropna()
    
    return df

def create_advanced_features(data, lag_range=12):
    """
    Create advanced features for LightGBM with better time series patterns
    
    Args:
        data: Time series data
        lag_range: Number of lag features to create
    
    Returns:
        DataFrame with advanced features
    """
    df = pd.DataFrame({'y': data.values})
    
    # Lag features (more comprehensive)
    for i in range(1, min(lag_range + 1, len(data))):
        df[f'lag_{i}'] = df['y'].shift(i)
    
    # Rolling statistics with different windows
    for window in [3, 6, 12]:
        if len(data) >= window:
            df[f'rolling_mean_{window}'] = df['y'].rolling(window=window).mean()
            df[f'rolling_std_{window}'] = df['y'].rolling(window=window).std()
            df[f'rolling_min_{window}'] = df['y'].rolling(window=window).min()
            df[f'rolling_max_{window}'] = df['y'].rolling(window=window).max()
            df[f'rolling_median_{window}'] = df['y'].rolling(window=window).median()
    
    # Exponential weighted statistics
    for span in [3, 6]:
        if len(data) >= span:
            df[f'ewm_mean_{span}'] = df['y'].ewm(span=span).mean()
    
    # Difference features (to capture trends)
    df['diff_1'] = df['y'].diff(1)
    df['diff_2'] = df['y'].diff(2)
    
    # Percentage changes
    df['pct_change_1'] = df['y'].pct_change(1)
    df['pct_change_2'] = df['y'].pct_change(2)
    
    # Seasonal features if enough data
    if len(data) >= 7:
        df['lag_7'] = df['y'].shift(7)  # Weekly seasonality
    if len(data) >= 30:
        df['lag_30'] = df['y'].shift(30)  # Monthly seasonality
    
    # Trend features
    if len(data) >= 3:
        # Simple linear trend using last N points
        for n in [3, 6]:
            if len(data) >= n:
                trend_values = []
                for i in range(len(df)):
                    if i < n-1:
                        trend_values.append(np.nan)
                    else:
                        y_subset = df['y'].iloc[i-n+1:i+1].values
                        x_subset = np.arange(n)
                        if len(y_subset) == n and not np.isnan(y_subset).any():
                            z = np.polyfit(x_subset, y_subset, 1)
                            trend_values.append(z[0])  # Slope
                        else:
                            trend_values.append(np.nan)
                df[f'trend_{n}'] = trend_values
    
    # Drop rows with NaN (from lag/rolling features)
    df = df.dropna()
    
    return df

def validate_data(df):
    """
    Validate the uploaded data has required columns and format
    
    Args:
        df: DataFrame to validate
    
    Returns:
        Tuple of (is_valid, error_message)
    """
    required_columns = ['ItemNumber', 'Date', 'Quantity']
    
    # Check for required columns
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        return False, f"Missing required columns: {', '.join(missing_columns)}"
    
    # Check data types
    try:
        # Check if Date can be converted to datetime
        pd.to_datetime(df['Date'])
    except Exception as e:
        return False, f"Date column cannot be parsed as datetime: {str(e)}"
    
    # Check if Quantity is numeric
    try:
        pd.to_numeric(df['Quantity'])
    except Exception as e:
        return False, f"Quantity column must be numeric: {str(e)}"
    
    # Check for minimum data points
    if len(df) < 10:
        return False, "Dataset must have at least 10 data points"
    
    # Check for any null values
    if df[required_columns].isnull().any().any():
        return False, "Data contains null values in required columns"
    
    return True, "Data validation successful"

def get_data_summary(df, selected_items=None):
    """
    Get summary statistics for the data
    
    Args:
        df: Input DataFrame
        selected_items: List of selected items (optional)
    
    Returns:
        Dictionary with summary statistics
    """
    if selected_items:
        df_filtered = df[df['ItemNumber'].isin(selected_items)]
    else:
        df_filtered = df
    
    summary = {
        'total_records': len(df_filtered),
        'unique_items': df_filtered['ItemNumber'].nunique(),
        'date_range': {
            'start': df_filtered['Date'].min(),
            'end': df_filtered['Date'].max()
        },
        'quantity_stats': {
            'total': df_filtered['Quantity'].sum(),
            'mean': df_filtered['Quantity'].mean(),
            'median': df_filtered['Quantity'].median(),
            'std': df_filtered['Quantity'].std(),
            'min': df_filtered['Quantity'].min(),
            'max': df_filtered['Quantity'].max()
        }
    }
    
    # Add per-item summary if specific items selected
    if selected_items:
        item_summaries = []
        for item in selected_items:
            item_data = df_filtered[df_filtered['ItemNumber'] == item]
            item_summaries.append({
                'item': item,
                'records': len(item_data),
                'total_quantity': item_data['Quantity'].sum(),
                'avg_quantity': item_data['Quantity'].mean()
            })
        summary['per_item'] = item_summaries
    
    return summary

def generate_forecast_dates(last_date, horizon, freq):
    """
    Generate future dates for forecasting
    
    Args:
        last_date: Last date in the historical data
        horizon: Number of periods to forecast
        freq: Frequency ('D', 'W', 'M')
    
    Returns:
        DatetimeIndex of forecast dates
    """
    # Fix deprecated 'M' frequency - use 'ME' (Month End) instead
    if freq == 'M':
        freq = 'ME'
    
    dates = pd.date_range(start=last_date, periods=horizon + 1, freq=freq)[1:]
    return dates

def prepare_forecast_output(forecast_values, forecast_dates, item_name):
    """
    Prepare forecast data for output
    
    Args:
        forecast_values: Array of forecasted values
        forecast_dates: DatetimeIndex of forecast dates
        item_name: Name of the item being forecasted
    
    Returns:
        DataFrame with forecast output
    """
    forecast_df = pd.DataFrame({
        'Date': forecast_dates,
        'Item': item_name,
        'Forecast': forecast_values,
        'ForecastRounded': np.round(forecast_values).astype(int)
    })
    
    # Add additional columns for analysis
    forecast_df['DayOfWeek'] = forecast_df['Date'].dt.day_name()
    forecast_df['Month'] = forecast_df['Date'].dt.month_name()
    forecast_df['Quarter'] = 'Q' + forecast_df['Date'].dt.quarter.astype(str)
    
    return forecast_df

def prepare_historical_output(historical_df):
    """
    Prepare historical data for output
    
    Args:
        historical_df: DataFrame with historical data
    
    Returns:
        List of dictionaries for JSON output
    """
    historical_output = []
    
    for idx, row in historical_df.iterrows():
        historical_output.append({
            'DateKey': idx.strftime('%Y-%m-%d'),
            'TransactionQty': float(row['TransactionQty'])
        })
    
    return historical_output
