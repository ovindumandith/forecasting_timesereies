"""
Forecasting Module for Time Series Forecasting System
Contains the main forecasting logic and orchestration
"""

import numpy as np
import pandas as pd
import streamlit as st
from datetime import datetime

from config import MIN_DATA_POINTS
from data_processing import (
    prepare_time_series_data, 
    split_data_for_validation,
    generate_forecast_dates,
    prepare_forecast_output,
    prepare_historical_output
)
from metrics import compare_models_metrics
from models import (
    implement_all_models,
    generate_best_model_forecast,
    create_ensemble_forecast
)

def run_forecast(item_data, item, grouping_parameter, seasonality, horizon, train_ratio=0.8):
    """
    Run forecast for a single item with enhanced model selection
    
    Args:
        item_data: DataFrame with Date and Quantity columns for the item
        item: Item name
        grouping_parameter: Time frequency ('D', 'W', 'M')
        seasonality: Seasonal period
        horizon: Forecast horizon
        train_ratio: Train/test split ratio
    
    Returns:
        Dictionary with forecast results or error message
    """
    try:
        # Prepare time series data
        resampled_df = prepare_time_series_data(item_data, grouping_parameter)
        
        # Ensure we have enough data
        if len(resampled_df) < MIN_DATA_POINTS:
            return {"error": f"Insufficient data for {item}. Need at least {MIN_DATA_POINTS} data points."}
        
        # Split data for validation
        train_data, test_data = split_data_for_validation(resampled_df, train_ratio, MIN_DATA_POINTS)
        
        # Implement all models
        results = implement_all_models(train_data, test_data, seasonality)
        
        if not results:
            return {"error": "No models could be fitted successfully. Please check your data."}
        
        # Get the model selection metric from session state
        metric_to_use = st.session_state.get('model_selection_metric', 'MAE')
        
        # Print model performance comparison
        print_model_comparison(results, train_data, test_data, metric_to_use)
        
        # Find best model based on selected metric
        best_model_key = find_best_model(results, metric_to_use)
        best_result = results[best_model_key]
        
        # Generate forecast dates
        forecast_dates = generate_forecast_dates(resampled_df.index[-1], horizon, grouping_parameter)
        
        # Generate forecast using best model
        best_forecast = generate_best_model_forecast(
            best_model_key, 
            best_result, 
            resampled_df, 
            horizon
        )
        
        # Prepare output
        forecast_output = prepare_forecast_output(best_forecast, forecast_dates, item)
        historical_output = prepare_historical_output(resampled_df)
        
        # Prepare result dictionary
        result = {
            'BestModel': [{
                'Best Model': best_model_key,
                'MAE': best_result['mae'],
                'MASE': best_result.get('mase', np.inf),
                'Accuracy': best_result['accuracy'],
                'Selection Metric': metric_to_use
            }],
            'Forecast': forecast_output.to_dict('records'),
            'HistoricalData': historical_output,
            'AllModels': results,  # Include all model results for comparison
            'ForecastDates': forecast_dates.tolist(),
            'ForecastValues': best_forecast.tolist()
        }
        
        return result
        
    except Exception as e:
        return {"error": f"Error during forecasting for {item}: {str(e)}"}

def run_batch_forecast(items_data_dict, grouping_parameter, seasonality, horizon, train_ratio=0.8):
    """
    Run forecast for multiple items
    
    Args:
        items_data_dict: Dictionary of {item_name: item_data}
        grouping_parameter: Time frequency
        seasonality: Seasonal period
        horizon: Forecast horizon
        train_ratio: Train/test split ratio
    
    Returns:
        List of forecast results
    """
    results = []
    
    for item_name, item_data in items_data_dict.items():
        result = run_forecast(
            item_data, 
            item_name, 
            grouping_parameter, 
            seasonality, 
            horizon, 
            train_ratio
        )
        
        if "error" not in result:
            results.append({
                'item': item_name,
                'result': result
            })
        else:
            st.error(result["error"])
    
    return results

def run_ensemble_forecast(item_data, item, grouping_parameter, seasonality, horizon, train_ratio=0.8, top_n=3):
    """
    Run ensemble forecast using top N models
    
    Args:
        item_data: DataFrame with Date and Quantity columns
        item: Item name
        grouping_parameter: Time frequency
        seasonality: Seasonal period
        horizon: Forecast horizon
        train_ratio: Train/test split ratio
        top_n: Number of top models to ensemble
    
    Returns:
        Dictionary with ensemble forecast results
    """
    try:
        # Prepare time series data
        resampled_df = prepare_time_series_data(item_data, grouping_parameter)
        
        # Ensure we have enough data
        if len(resampled_df) < MIN_DATA_POINTS:
            return {"error": f"Insufficient data for {item}. Need at least {MIN_DATA_POINTS} data points."}
        
        # Split data for validation
        train_data, test_data = split_data_for_validation(resampled_df, train_ratio, MIN_DATA_POINTS)
        
        # Implement all models
        results = implement_all_models(train_data, test_data, seasonality)
        
        if not results:
            return {"error": "No models could be fitted successfully."}
        
        # Generate forecast dates
        forecast_dates = generate_forecast_dates(resampled_df.index[-1], horizon, grouping_parameter)
        
        # Create ensemble forecast
        ensemble_forecast = create_ensemble_forecast(resampled_df, results, horizon, top_n)
        
        # Get top N models for reporting
        sorted_models = sorted(results.items(), key=lambda x: x[1]['mae'])[:top_n]
        ensemble_models = [model[0] for model in sorted_models]
        ensemble_weights = calculate_ensemble_weights(sorted_models)
        
        # Prepare output
        forecast_output = prepare_forecast_output(ensemble_forecast, forecast_dates, item)
        historical_output = prepare_historical_output(resampled_df)
        
        # Calculate ensemble metrics (would need validation data)
        ensemble_mae = np.mean([model[1]['mae'] for model in sorted_models])
        ensemble_accuracy = np.mean([model[1]['accuracy'] for model in sorted_models])
        
        result = {
            'BestModel': [{
                'Best Model': f'Ensemble ({", ".join(ensemble_models)})',
                'MAE': ensemble_mae,
                'Accuracy': ensemble_accuracy,
                'Selection Metric': 'Ensemble',
                'Models': ensemble_models,
                'Weights': ensemble_weights
            }],
            'Forecast': forecast_output.to_dict('records'),
            'HistoricalData': historical_output,
            'AllModels': results
        }
        
        return result
        
    except Exception as e:
        return {"error": f"Error during ensemble forecasting: {str(e)}"}

def find_best_model(results, metric='mae'):
    """
    Find the best model based on specified metric
    
    Args:
        results: Dictionary of model results
        metric: Metric to use ('mae', 'mase', 'accuracy')
    
    Returns:
        Name of the best model
    """
    if metric.lower() == 'mase':
        # Filter out models with infinite MASE
        valid_models = {k: v for k, v in results.items() 
                       if 'mase' in v and v['mase'] != np.inf}
        if valid_models:
            return min(valid_models.keys(), key=lambda x: valid_models[x]['mase'])
        else:
            # Fallback to MAE if all MASE values are infinite
            return min(results.keys(), key=lambda x: results[x]['mae'])
    elif metric.lower() == 'accuracy':
        return max(results.keys(), key=lambda x: results[x].get('accuracy', 0))
    else:  # Default to MAE
        return min(results.keys(), key=lambda x: results[x]['mae'])

def print_model_comparison(results, train_data, test_data, metric_to_use):
    """
    Print detailed model comparison to console
    
    Args:
        results: Dictionary of model results
        train_data: Training data
        test_data: Test data
        metric_to_use: Metric being used for selection
    """
    print("\n" + "="*80)
    print("MODEL PERFORMANCE COMPARISON")
    print(f"Selection Metric: {metric_to_use}")
    print("="*80)
    
    # Sort results by selected metric
    if metric_to_use == 'MASE':
        sorted_results = sorted(results.items(), key=lambda x: x[1].get('mase', np.inf))
    elif metric_to_use == 'Accuracy':
        sorted_results = sorted(results.items(), key=lambda x: x[1].get('accuracy', 0), reverse=True)
    else:  # Default to MAE
        sorted_results = sorted(results.items(), key=lambda x: x[1]['mae'])
    
    # Print diagnostic info
    print(f"Training data size: {len(train_data)}, Test data size: {len(test_data)}")
    if len(test_data) > 0:
        print(f"Test data range: {test_data['TransactionQty'].min():.2f} to {test_data['TransactionQty'].max():.2f}")
        print(f"Test data mean: {test_data['TransactionQty'].mean():.2f}")
    print("-"*80)
    
    # Print header
    print(f"{'Rank':<5} {'Model':<25} {'MAE':<12} {'MASE':<12} {'Accuracy':<12}")
    print("-"*80)
    
    for rank, (model_name, model_result) in enumerate(sorted_results, 1):
        mae = model_result['mae']
        mase = model_result.get('mase', np.inf)
        accuracy = model_result.get('accuracy', 0)
        
        # Add indicator for best model
        indicator = " ⭐ BEST" if rank == 1 else ""
        
        # Format MASE (show 'N/A' if infinite)
        mase_str = f"{mase:.2f}" if mase != np.inf else "N/A"
        
        print(f"{rank:<5} {model_name:<25} {mae:>10.2f}  {mase_str:>10}  {accuracy:>10.2f}%{indicator}")
    
    print("="*80)
    
    if metric_to_use == 'MASE':
        print("\nMASE Interpretation:")
        print("  MASE < 1.0: Better than naive forecast")
        print("  MASE = 1.0: Equivalent to naive forecast")
        print("  MASE > 1.0: Worse than naive forecast")
    
    print("="*80 + "\n")

def calculate_ensemble_weights(sorted_models):
    """
    Calculate normalized weights for ensemble models
    
    Args:
        sorted_models: List of (model_name, model_result) tuples sorted by MAE
    
    Returns:
        List of normalized weights
    """
    weights = []
    for _, model_result in sorted_models:
        weight = 1 / (model_result['mae'] + 1e-10)
        weights.append(weight)
    
    # Normalize weights
    weights = np.array(weights)
    weights = weights / weights.sum()
    
    return weights.tolist()

def save_forecast_to_history(forecast_result, metadata):
    """
    Save forecast result to session state history
    
    Args:
        forecast_result: Forecast result dictionary
        metadata: Metadata about the forecast
    """
    forecast_entry = {
        'id': len(st.session_state.past_forecasts) + 1,
        'timestamp': datetime.now(),
        'metadata': metadata,
        'result': forecast_result,
        'adjusted_forecast': None
    }
    st.session_state.past_forecasts.append(forecast_entry)

def update_forecast_adjustments(forecast_id, adjusted_data):
    """
    Update the adjusted forecast data for a specific forecast
    
    Args:
        forecast_id: ID of the forecast to update
        adjusted_data: Adjusted forecast data
    """
    for forecast in st.session_state.past_forecasts:
        if forecast['id'] == forecast_id:
            forecast['adjusted_forecast'] = adjusted_data.to_dict('records')
            break

def compare_forecasts(forecast_results):
    """
    Compare multiple forecast results
    
    Args:
        forecast_results: List of forecast result dictionaries
    
    Returns:
        DataFrame with comparison metrics
    """
    comparison_data = []
    
    for result in forecast_results:
        item = result['item']
        model_info = result['result']['BestModel'][0]
        
        comparison_data.append({
            'Item': item,
            'Model': model_info['Best Model'],
            'MAE': model_info['MAE'],
            'MASE': model_info.get('MASE', np.inf),
            'Accuracy': model_info['Accuracy']
        })
    
    return pd.DataFrame(comparison_data)

def generate_forecast_report(forecast_result, item_name):
    """
    Generate a detailed forecast report
    
    Args:
        forecast_result: Forecast result dictionary
        item_name: Name of the item
    
    Returns:
        Dictionary with report sections
    """
    report = {
        'item': item_name,
        'model_used': forecast_result['BestModel'][0]['Best Model'],
        'metrics': {
            'MAE': forecast_result['BestModel'][0]['MAE'],
            'MASE': forecast_result['BestModel'][0].get('MASE', np.inf),
            'Accuracy': forecast_result['BestModel'][0]['Accuracy']
        },
        'forecast_summary': {
            'horizon': len(forecast_result['ForecastValues']),
            'min_forecast': min(forecast_result['ForecastValues']),
            'max_forecast': max(forecast_result['ForecastValues']),
            'mean_forecast': np.mean(forecast_result['ForecastValues']),
            'total_forecast': sum(forecast_result['ForecastValues'])
        },
        'top_models': [],
        'recommendations': []
    }
    
    # Add top 5 models
    if 'AllModels' in forecast_result:
        sorted_models = sorted(forecast_result['AllModels'].items(), 
                             key=lambda x: x[1]['mae'])[:5]
        for model_name, model_result in sorted_models:
            report['top_models'].append({
                'model': model_name,
                'mae': model_result['mae'],
                'accuracy': model_result['accuracy']
            })
    
    # Generate recommendations
    if report['metrics']['MASE'] < 1 and report['metrics']['MASE'] != np.inf:
        report['recommendations'].append("Model performs better than naive forecast - good choice!")
    
    if report['metrics']['Accuracy'] < 80:
        report['recommendations'].append("Consider ensemble methods for improved accuracy")
    
    if report['metrics']['MAE'] > report['forecast_summary']['mean_forecast'] * 0.2:
        report['recommendations'].append("High error relative to forecast values - review data quality")
    
    return report
