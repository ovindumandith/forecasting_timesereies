"""
Metrics Module for Time Series Forecasting System
Contains all accuracy and error metrics calculations
"""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
import pandas as pd

def calculate_mase(y_true, y_pred, y_train):
    """
    Calculate Mean Absolute Scaled Error (MASE)
    
    MASE = mean(|y_true - y_pred|) / mean(|y_train[i] - y_train[i-1]|)
    
    A MASE < 1 indicates the forecast is better than a naive forecast
    A MASE = 1 indicates the forecast is equivalent to a naive forecast
    A MASE > 1 indicates the forecast is worse than a naive forecast
    
    Args:
        y_true: Actual values
        y_pred: Predicted values
        y_train: Training data used for scaling
    
    Returns:
        MASE value
    """
    try:
        # Convert to numpy arrays
        y_true = np.array(y_true, dtype=float)
        y_pred = np.array(y_pred, dtype=float)
        y_train = np.array(y_train, dtype=float)
        
        # Calculate numerator: mean absolute error of forecast
        mae = np.mean(np.abs(y_true - y_pred))
        
        # Calculate denominator: mean absolute error of naive forecast on training set
        # Naive forecast is y[t] = y[t-1]
        naive_mae = np.mean(np.abs(np.diff(y_train)))
        
        # Avoid division by zero
        if naive_mae < 1e-10:
            return np.inf
        
        mase = mae / naive_mae
        return mase
    except Exception as e:
        print(f"Error calculating MASE: {e}")
        return np.inf

def calculate_mape(y_true, y_pred):
    """
    Calculate Mean Absolute Percentage Error
    
    Args:
        y_true: Actual values
        y_pred: Predicted values
    
    Returns:
        MAPE value as percentage
    """
    try:
        y_true = np.array(y_true, dtype=float)
        y_pred = np.array(y_pred, dtype=float)
        
        # Replace zeros in actual with small number to avoid division by zero
        y_true_safe = np.where(np.abs(y_true) < 1e-10, 1e-10, y_true)
        
        percentage_errors = np.abs((y_true - y_pred) / y_true_safe) * 100
        
        # Cap percentage errors at 200% to avoid outliers skewing the result
        percentage_errors = np.minimum(percentage_errors, 200)
        
        mape = np.mean(percentage_errors)
        
        return mape
    except Exception as e:
        print(f"Error calculating MAPE: {e}")
        return 200.0

def calculate_smape(y_true, y_pred):
    """
    Calculate Symmetric Mean Absolute Percentage Error
    
    Args:
        y_true: Actual values
        y_pred: Predicted values
    
    Returns:
        sMAPE value as percentage
    """
    try:
        y_true = np.array(y_true, dtype=float)
        y_pred = np.array(y_pred, dtype=float)
        
        numerator = np.abs(y_true - y_pred)
        denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
        
        # Avoid division by zero
        mask = denominator > 1e-10
        smape = np.mean(numerator[mask] / denominator[mask]) * 100
        
        return smape
    except Exception as e:
        print(f"Error calculating sMAPE: {e}")
        return 100.0

def calculate_rmse(y_true, y_pred):
    """
    Calculate Root Mean Squared Error
    
    Args:
        y_true: Actual values
        y_pred: Predicted values
    
    Returns:
        RMSE value
    """
    try:
        return np.sqrt(mean_squared_error(y_true, y_pred))
    except Exception as e:
        print(f"Error calculating RMSE: {e}")
        return np.inf

def calculate_mae(y_true, y_pred):
    """
    Calculate Mean Absolute Error
    
    Args:
        y_true: Actual values
        y_pred: Predicted values
    
    Returns:
        MAE value
    """
    try:
        return mean_absolute_error(y_true, y_pred)
    except Exception as e:
        print(f"Error calculating MAE: {e}")
        return np.inf

def safe_accuracy_calculation(actual, forecast, train_data=None):
    """
    Calculate accuracy metrics with error handling
    
    Args:
        actual: Actual values
        forecast: Forecasted values
        train_data: Training data (optional, for MASE calculation)
    
    Returns:
        Tuple of (accuracy, mae, mase)
    """
    try:
        # Convert to numpy arrays to avoid index misalignment issues
        if hasattr(actual, 'values'):
            actual = actual.values
        if hasattr(forecast, 'values'):
            forecast = forecast.values
            
        # Ensure numeric types
        actual = np.array(actual, dtype=float)
        forecast = np.array(forecast, dtype=float)
        
        # Ensure same length
        min_len = min(len(actual), len(forecast))
        actual = actual[:min_len]
        forecast = forecast[:min_len]
        
        # Remove any NaN or infinite values
        mask = ~(np.isnan(actual) | np.isnan(forecast) | np.isinf(actual) | np.isinf(forecast))
        actual = actual[mask]
        forecast = forecast[mask]
        
        # Check if we have enough data
        if len(actual) == 0 or len(forecast) == 0:
            return 0, 999999, np.inf
        
        # Calculate MAE
        mae = calculate_mae(actual, forecast)
        
        # Calculate MASE if training data is provided
        mase = np.inf
        if train_data is not None:
            if hasattr(train_data, 'values'):
                train_data = train_data.values
            mase = calculate_mase(actual, forecast, train_data)
        
        # Calculate MAPE for accuracy
        mape = calculate_mape(actual, forecast)
        
        # Convert MAPE to accuracy (100% - MAPE), but ensure it's between 0 and 100
        accuracy = max(0, min(100, 100 - mape))
        
        return accuracy, mae, mase
        
    except Exception as e:
        print(f"Error in accuracy calculation: {e}")
        return 0, 999999, np.inf

def calculate_all_metrics(actual, forecast, train_data=None):
    """
    Calculate all available metrics
    
    Args:
        actual: Actual values
        forecast: Forecasted values
        train_data: Training data (optional, for MASE calculation)
    
    Returns:
        Dictionary with all metrics
    """
    # Convert to numpy arrays
    if hasattr(actual, 'values'):
        actual = actual.values
    if hasattr(forecast, 'values'):
        forecast = forecast.values
    
    actual = np.array(actual, dtype=float)
    forecast = np.array(forecast, dtype=float)
    
    # Ensure same length
    min_len = min(len(actual), len(forecast))
    actual = actual[:min_len]
    forecast = forecast[:min_len]
    
    # Calculate all metrics
    metrics = {
        'mae': calculate_mae(actual, forecast),
        'rmse': calculate_rmse(actual, forecast),
        'mape': calculate_mape(actual, forecast),
        'smape': calculate_smape(actual, forecast)
    }
    
    # Add MASE if training data provided
    if train_data is not None:
        if hasattr(train_data, 'values'):
            train_data = train_data.values
        metrics['mase'] = calculate_mase(actual, forecast, train_data)
    
    # Add accuracy (100 - MAPE)
    metrics['accuracy'] = max(0, min(100, 100 - metrics['mape']))
    
    return metrics

def calculate_residuals(actual, forecast):
    """
    Calculate forecast residuals for analysis
    
    Args:
        actual: Actual values
        forecast: Forecasted values
    
    Returns:
        Dictionary with residual statistics
    """
    # Convert to numpy arrays
    if hasattr(actual, 'values'):
        actual = actual.values
    if hasattr(forecast, 'values'):
        forecast = forecast.values
    
    actual = np.array(actual, dtype=float)
    forecast = np.array(forecast, dtype=float)
    
    # Calculate residuals
    residuals = actual - forecast
    
    return {
        'residuals': residuals,
        'mean': np.mean(residuals),
        'std': np.std(residuals),
        'min': np.min(residuals),
        'max': np.max(residuals),
        'q25': np.percentile(residuals, 25),
        'q50': np.percentile(residuals, 50),
        'q75': np.percentile(residuals, 75)
    }

def calculate_confidence_interval(forecast, residual_std, confidence_level=0.95):
    """
    Calculate confidence interval for forecast
    
    Args:
        forecast: Forecasted values
        residual_std: Standard deviation of residuals
        confidence_level: Confidence level (default 0.95)
    
    Returns:
        Tuple of (lower_bound, upper_bound)
    """
    from scipy import stats
    
    # Get z-score for confidence level
    z_score = stats.norm.ppf((1 + confidence_level) / 2)
    
    # Calculate bounds
    margin = z_score * residual_std
    lower_bound = forecast - margin
    upper_bound = forecast + margin
    
    return lower_bound, upper_bound

def evaluate_forecast_quality(metrics):
    """
    Evaluate overall forecast quality based on metrics
    
    Args:
        metrics: Dictionary of calculated metrics
    
    Returns:
        Dictionary with quality assessment
    """
    quality = {
        'overall_rating': 'Poor',
        'strengths': [],
        'weaknesses': [],
        'recommendations': []
    }
    
    # Evaluate MASE if available
    if 'mase' in metrics and metrics['mase'] != np.inf:
        if metrics['mase'] < 0.5:
            quality['strengths'].append('Excellent MASE - much better than naive forecast')
            quality['overall_rating'] = 'Excellent'
        elif metrics['mase'] < 1.0:
            quality['strengths'].append('Good MASE - better than naive forecast')
            if quality['overall_rating'] == 'Poor':
                quality['overall_rating'] = 'Good'
        else:
            quality['weaknesses'].append('MASE > 1 - consider simpler models')
    
    # Evaluate accuracy
    if 'accuracy' in metrics:
        if metrics['accuracy'] > 90:
            quality['strengths'].append('Very high accuracy')
            if quality['overall_rating'] in ['Poor', 'Fair']:
                quality['overall_rating'] = 'Very Good'
        elif metrics['accuracy'] > 80:
            quality['strengths'].append('Good accuracy')
            if quality['overall_rating'] == 'Poor':
                quality['overall_rating'] = 'Good'
        elif metrics['accuracy'] < 70:
            quality['weaknesses'].append('Low accuracy - may need better features or different model')
    
    # Evaluate MAE relative to data scale
    if 'mae' in metrics:
        # This would need actual data scale for proper evaluation
        pass
    
    # Generate recommendations
    if quality['weaknesses']:
        if 'MASE > 1' in ' '.join(quality['weaknesses']):
            quality['recommendations'].append('Try simpler baseline models (MA, EWMA)')
        if 'Low accuracy' in ' '.join(quality['weaknesses']):
            quality['recommendations'].append('Consider ensemble methods or hybrid models')
    
    if not quality['strengths']:
        quality['recommendations'].append('Review data quality and consider data transformations')
    
    return quality

def format_metrics_display(metrics):
    """
    Format metrics for display in Streamlit
    
    Args:
        metrics: Dictionary of calculated metrics
    
    Returns:
        Formatted string or DataFrame
    """
    import pandas as pd
    
    display_data = []
    
    if 'mae' in metrics:
        display_data.append(['MAE', f"{metrics['mae']:.2f}"])
    
    if 'rmse' in metrics:
        display_data.append(['RMSE', f"{metrics['rmse']:.2f}"])
    
    if 'mase' in metrics and metrics['mase'] != np.inf:
        display_data.append(['MASE', f"{metrics['mase']:.2f}"])
    elif 'mase' in metrics:
        display_data.append(['MASE', "N/A"])
    
    if 'mape' in metrics:
        display_data.append(['MAPE', f"{metrics['mape']:.1f}%"])
    
    if 'smape' in metrics:
        display_data.append(['sMAPE', f"{metrics['smape']:.1f}%"])
    
    if 'accuracy' in metrics:
        display_data.append(['Accuracy', f"{metrics['accuracy']:.1f}%"])
    
    return pd.DataFrame(display_data, columns=['Metric', 'Value'])

def compare_models_metrics(model_results, metric='mae'):
    """
    Compare multiple models based on specified metric
    
    Args:
        model_results: Dictionary of model results
        metric: Metric to sort by ('mae', 'mase', 'accuracy')
    
    Returns:
        Sorted list of models with rankings
    """
    # Filter and sort models
    if metric == 'mase':
        # Filter out models with infinite MASE
        valid_models = {k: v for k, v in model_results.items() 
                       if metric in v and v[metric] != np.inf}
        if not valid_models:
            # Fallback to MAE if all MASE values are infinite
            metric = 'mae'
            valid_models = model_results
    else:
        valid_models = model_results
    
    # Sort by metric (ascending for errors, descending for accuracy)
    if metric == 'accuracy':
        sorted_models = sorted(valid_models.items(), 
                             key=lambda x: x[1].get(metric, 0), 
                             reverse=True)
    else:
        sorted_models = sorted(valid_models.items(), 
                             key=lambda x: x[1].get(metric, 999999))
    
    # Add rankings
    ranked_models = []
    for rank, (model_name, model_result) in enumerate(sorted_models, 1):
        ranked_result = {
            'rank': rank,
            'model': model_name,
            'mae': model_result.get('mae', np.inf),
            'mase': model_result.get('mase', np.inf),
            'accuracy': model_result.get('accuracy', 0),
            'is_best': rank == 1
        }
        ranked_models.append(ranked_result)
    
    return ranked_models
