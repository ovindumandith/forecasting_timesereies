#!/usr/bin/env python
"""
Test script for validating individual forecasting models
Use this for debugging or testing specific models with sample data
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Import modules
from config import initialize_session_state
from data_processing import prepare_time_series_data, split_data_for_validation
from models import (
    implement_naive_models,
    implement_moving_average_models,
    implement_autoregressive_models,
    implement_exponential_smoothing_models,
    implement_arima_models,
    implement_seasonal_models,
    implement_lightgbm_models,
    implement_xgboost_models
)
from metrics import safe_accuracy_calculation, format_metrics_display

def generate_sample_data(n_points=50, trend=0.5, seasonality=12, noise_level=5):
    """
    Generate sample time series data for testing
    
    Args:
        n_points: Number of data points
        trend: Trend coefficient
        seasonality: Seasonal period
        noise_level: Noise standard deviation
    
    Returns:
        DataFrame with Date and Quantity columns
    """
    dates = pd.date_range(start='2023-01-01', periods=n_points, freq='D')
    
    # Generate time series components
    t = np.arange(n_points)
    trend_component = trend * t
    seasonal_component = 10 * np.sin(2 * np.pi * t / seasonality)
    noise = np.random.normal(0, noise_level, n_points)
    
    # Combine components
    values = 100 + trend_component + seasonal_component + noise
    values = np.maximum(values, 0)  # Ensure non-negative
    
    return pd.DataFrame({
        'Date': dates,
        'ItemNumber': 'TEST_ITEM',
        'Quantity': values
    })

def test_single_model(model_category, train_data, test_data, seasonality=12):
    """
    Test a single model category
    
    Args:
        model_category: Name of model category to test
        train_data: Training data
        test_data: Test data
        seasonality: Seasonal period
    
    Returns:
        Dictionary of results
    """
    results = {}
    
    if model_category == 'naive':
        results = implement_naive_models(train_data, test_data, results)
    elif model_category == 'moving_average':
        results = implement_moving_average_models(train_data, test_data, results)
    elif model_category == 'autoregressive':
        results = implement_autoregressive_models(train_data, test_data, results)
    elif model_category == 'exponential_smoothing':
        results = implement_exponential_smoothing_models(train_data, test_data, results)
    elif model_category == 'arima':
        results = implement_arima_models(train_data, test_data, results)
    elif model_category == 'seasonal':
        results = implement_seasonal_models(train_data, test_data, seasonality, results)
    elif model_category == 'lightgbm':
        results = implement_lightgbm_models(train_data, test_data, results)
    elif model_category == 'xgboost':
        results = implement_xgboost_models(train_data, test_data, results)
    else:
        print(f"Unknown model category: {model_category}")
    
    return results

def test_all_models(data, train_ratio=0.8, seasonality=12):
    """
    Test all available models
    
    Args:
        data: Input DataFrame
        train_ratio: Train/test split ratio
        seasonality: Seasonal period
    
    Returns:
        Dictionary of all results
    """
    # Prepare data
    resampled_df = prepare_time_series_data(data, 'D')
    train_data, test_data = split_data_for_validation(resampled_df, train_ratio)
    
    print(f"Data split: {len(train_data)} training, {len(test_data)} test points")
    
    all_results = {}
    
    # Test each category
    categories = [
        'naive', 'moving_average', 'autoregressive', 
        'exponential_smoothing', 'arima', 'seasonal',
        'lightgbm', 'xgboost'
    ]
    
    for category in categories:
        print(f"\nTesting {category} models...")
        try:
            results = test_single_model(category, train_data, test_data, seasonality)
            all_results.update(results)
            print(f"  ✅ {len(results)} models tested")
        except Exception as e:
            print(f"  ❌ Error: {e}")
    
    return all_results

def print_results_summary(results):
    """
    Print summary of model results
    
    Args:
        results: Dictionary of model results
    """
    if not results:
        print("No results to display")
        return
    
    # Sort by MAE
    sorted_results = sorted(results.items(), key=lambda x: x[1]['mae'])
    
    print("\n" + "=" * 80)
    print("MODEL PERFORMANCE SUMMARY")
    print("=" * 80)
    print(f"{'Rank':<5} {'Model':<30} {'MAE':<12} {'MASE':<12} {'Accuracy':<12}")
    print("-" * 80)
    
    for rank, (model_name, model_result) in enumerate(sorted_results[:20], 1):
        mae = model_result['mae']
        mase = model_result.get('mase', np.inf)
        accuracy = model_result.get('accuracy', 0)
        
        mase_str = f"{mase:.2f}" if mase != np.inf else "N/A"
        indicator = " ⭐" if rank == 1 else ""
        
        print(f"{rank:<5} {model_name:<30} {mae:>10.2f}  {mase_str:>10}  {accuracy:>10.1f}%{indicator}")
    
    print("=" * 80)

def test_with_real_data(csv_path):
    """
    Test models with real data from CSV file
    
    Args:
        csv_path: Path to CSV file
    """
    try:
        # Load data
        df = pd.read_csv(csv_path)
        print(f"Loaded data from {csv_path}")
        print(f"Shape: {df.shape}")
        
        # Validate columns
        required_cols = ['ItemNumber', 'Date', 'Quantity']
        if not all(col in df.columns for col in required_cols):
            print(f"Error: CSV must have columns: {required_cols}")
            return
        
        # Select first item for testing
        items = df['ItemNumber'].unique()
        test_item = items[0]
        print(f"Testing with item: {test_item}")
        
        item_data = df[df['ItemNumber'] == test_item]
        
        # Test all models
        results = test_all_models(item_data)
        print_results_summary(results)
        
    except Exception as e:
        print(f"Error loading CSV: {e}")

def run_lightgbm_comparison():
    """
    Compare all LightGBM variants on sample data
    """
    print("\n" + "=" * 60)
    print("LIGHTGBM VARIANTS COMPARISON TEST")
    print("=" * 60)
    
    # Generate data with different characteristics
    test_cases = [
        ("Small Dataset", generate_sample_data(25, trend=0.3, seasonality=7, noise_level=3)),
        ("Medium Dataset", generate_sample_data(50, trend=0.5, seasonality=12, noise_level=5)),
        ("Large Dataset", generate_sample_data(100, trend=0.7, seasonality=12, noise_level=8)),
        ("Noisy Data", generate_sample_data(50, trend=0.2, seasonality=12, noise_level=15)),
        ("Strong Trend", generate_sample_data(50, trend=2.0, seasonality=12, noise_level=3))
    ]
    
    for case_name, data in test_cases:
        print(f"\n📊 Testing: {case_name}")
        print("-" * 40)
        
        # Prepare data
        resampled_df = prepare_time_series_data(data, 'D')
        train_data, test_data = split_data_for_validation(resampled_df, 0.8)
        
        # Test LightGBM models only
        results = {}
        results = implement_lightgbm_models(train_data, test_data, results)
        
        if results:
            # Sort by MAE
            sorted_results = sorted(results.items(), key=lambda x: x[1]['mae'])
            
            print(f"{'Model':<25} {'MAE':<10} {'MASE':<10} {'Accuracy':<10}")
            for model_name, model_result in sorted_results:
                mae = model_result['mae']
                mase = model_result.get('mase', np.inf)
                accuracy = model_result.get('accuracy', 0)
                mase_str = f"{mase:.2f}" if mase != np.inf else "N/A"
                print(f"{model_name:<25} {mae:>8.2f}  {mase_str:>8}  {accuracy:>8.1f}%")
        else:
            print("  No LightGBM models could be fitted")

def main():
    """Main test function"""
    import sys
    
    print("=" * 60)
    print("🧪 FORECASTING MODELS TEST SUITE")
    print("=" * 60)
    
    if len(sys.argv) > 1:
        # Test with provided CSV file
        csv_path = sys.argv[1]
        print(f"\nTesting with CSV file: {csv_path}")
        test_with_real_data(csv_path)
    else:
        # Run default tests
        print("\nRunning default tests with synthetic data...")
        
        # Test 1: Basic functionality
        print("\n1️⃣ Basic Functionality Test")
        print("-" * 40)
        sample_data = generate_sample_data(50)
        results = test_all_models(sample_data)
        print_results_summary(results)
        
        # Test 2: LightGBM comparison
        print("\n2️⃣ LightGBM Variants Comparison")
        run_lightgbm_comparison()
        
        # Test 3: Small dataset (similar to user's case)
        print("\n3️⃣ Small Dataset Test (22 points)")
        print("-" * 40)
        small_data = generate_sample_data(28)  # Will split to ~22 training points
        results = test_all_models(small_data, train_ratio=0.8)
        print_results_summary(results)
        
        print("\n" + "=" * 60)
        print("✅ Testing complete!")
        print("\nTo test with your own data, run:")
        print("  python test_models.py your_data.csv")
        print("=" * 60)

if __name__ == "__main__":
    # Initialize session state (needed for some functions)
    import streamlit as st
    if 'model_selection_metric' not in st.session_state:
        st.session_state.model_selection_metric = 'MAE'
    
    main()
