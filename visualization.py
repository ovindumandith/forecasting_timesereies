"""
Visualization Module for Time Series Forecasting System
Contains all plotting and visualization functions
"""

import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
import streamlit as st
from datetime import datetime

from config import CHART_HEIGHT, CHART_THEME

def create_forecast_plot(historical_data, forecast_data, item_name, adjusted_forecast=None, show_original=False):
    """
    Create interactive forecast plot
    
    Args:
        historical_data: Historical data points
        forecast_data: Forecasted data points
        item_name: Name of the item
        adjusted_forecast: Optional adjusted forecast data
        show_original: Whether to show original forecast alongside adjusted
    
    Returns:
        Plotly figure object
    """
    fig = go.Figure()
    
    # Add historical data
    if historical_data:
        hist_df = pd.DataFrame(historical_data)
        date_col = 'DateKey' if 'DateKey' in hist_df.columns else 'Date'
        hist_df[date_col] = pd.to_datetime(hist_df[date_col])
        
        fig.add_trace(go.Scatter(
            x=hist_df[date_col],
            y=hist_df['TransactionQty'],
            mode='lines+markers',
            name='Historical',
            line=dict(color='blue', width=2),
            marker=dict(size=5),
            hovertemplate='Date: %{x}<br>Quantity: %{y:.0f}<extra></extra>'
        ))
    
    # Add forecast data
    if isinstance(forecast_data, pd.DataFrame):
        forecast_df = forecast_data
    else:
        forecast_df = pd.DataFrame(forecast_data)
    
    forecast_df['Date'] = pd.to_datetime(forecast_df['Date'])
    
    # Add adjusted forecast if available
    if adjusted_forecast is not None:
        adj_df = pd.DataFrame(adjusted_forecast)
        adj_df['Date'] = pd.to_datetime(adj_df['Date'])
        
        if show_original:
            # Show both original and adjusted
            fig.add_trace(go.Scatter(
                x=forecast_df['Date'],
                y=forecast_df['Forecast'],
                mode='lines+markers',
                name='Original Forecast',
                line=dict(color='green', width=2, dash='dash'),
                marker=dict(size=5),
                opacity=0.6,
                hovertemplate='Date: %{x}<br>Original: %{y:.0f}<extra></extra>'
            ))
        
        fig.add_trace(go.Scatter(
            x=adj_df['Date'],
            y=adj_df['AdjustedForecast'],
            mode='lines+markers',
            name='Operational Forecast',
            line=dict(color='red', width=2),
            marker=dict(size=6, symbol='diamond'),
            hovertemplate='Date: %{x}<br>Adjusted: %{y:.0f}<extra></extra>'
        ))
    else:
        # Just show forecast
        fig.add_trace(go.Scatter(
            x=forecast_df['Date'],
            y=forecast_df['Forecast'],
            mode='lines+markers',
            name='Forecast',
            line=dict(color='green', width=2),
            marker=dict(size=6, symbol='diamond'),
            hovertemplate='Date: %{x}<br>Forecast: %{y:.0f}<extra></extra>'
        ))
    
    # Update layout
    fig.update_layout(
        title=f'Forecast for {item_name}',
        xaxis_title='Date',
        yaxis_title='Quantity',
        height=CHART_HEIGHT,
        hovermode='x unified',
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    
    # Add range slider
    fig.update_xaxes(rangeslider_visible=True)
    
    return fig

def create_model_comparison_chart(model_results, metric='mae'):
    """
    Create bar chart comparing model performance
    
    Args:
        model_results: Dictionary of model results
        metric: Metric to display ('mae', 'mase', 'accuracy')
    
    Returns:
        Plotly figure object
    """
    # Prepare data
    model_names = []
    metric_values = []
    colors = []
    
    # Sort by metric
    if metric == 'accuracy':
        sorted_models = sorted(model_results.items(), 
                             key=lambda x: x[1].get(metric, 0), 
                             reverse=True)
    else:
        sorted_models = sorted(model_results.items(), 
                             key=lambda x: x[1].get(metric, 999999))
    
    # Take top 20 models for visibility
    for i, (model_name, model_result) in enumerate(sorted_models[:20]):
        model_names.append(model_name)
        
        if metric == 'mase' and model_result.get('mase', np.inf) == np.inf:
            metric_values.append(0)  # Show as 0 for infinite MASE
        else:
            metric_values.append(model_result.get(metric, 0))
        
        # Color coding
        if i == 0:
            colors.append('gold')  # Best model
        elif i < 3:
            colors.append('lightgreen')  # Top 3
        elif i < 10:
            colors.append('lightblue')  # Top 10
        else:
            colors.append('lightgray')  # Others
    
    # Create bar chart
    fig = go.Figure(data=[
        go.Bar(
            x=model_names,
            y=metric_values,
            marker_color=colors,
            text=[f'{v:.2f}' for v in metric_values],
            textposition='auto',
            hovertemplate='%{x}<br>%{text}<extra></extra>'
        )
    ])
    
    # Update layout
    metric_label = {
        'mae': 'Mean Absolute Error',
        'mase': 'Mean Absolute Scaled Error',
        'accuracy': 'Accuracy (%)'
    }
    
    fig.update_layout(
        title=f'Model Performance Comparison - {metric_label.get(metric, metric.upper())}',
        xaxis_title='Model',
        yaxis_title=metric_label.get(metric, metric.upper()),
        xaxis_tickangle=-45,
        height=CHART_HEIGHT,
        showlegend=False
    )
    
    return fig

def create_residual_plot(actual, forecast):
    """
    Create residual plot for forecast diagnostics
    
    Args:
        actual: Actual values
        forecast: Forecasted values
    
    Returns:
        Plotly figure object
    """
    residuals = actual - forecast
    
    fig = go.Figure()
    
    # Add residual scatter plot
    fig.add_trace(go.Scatter(
        x=list(range(len(residuals))),
        y=residuals,
        mode='markers',
        name='Residuals',
        marker=dict(
            color=residuals,
            colorscale='RdBu',
            showscale=True,
            size=8,
            colorbar=dict(title="Residual Value")
        ),
        hovertemplate='Index: %{x}<br>Residual: %{y:.2f}<extra></extra>'
    ))
    
    # Add zero line
    fig.add_hline(y=0, line_dash="dash", line_color="black", opacity=0.5)
    
    # Add mean line
    fig.add_hline(y=np.mean(residuals), line_dash="dot", line_color="red", 
                  annotation_text=f"Mean: {np.mean(residuals):.2f}")
    
    # Update layout
    fig.update_layout(
        title='Forecast Residuals Analysis',
        xaxis_title='Time Index',
        yaxis_title='Residual (Actual - Forecast)',
        height=CHART_HEIGHT * 0.7,
        showlegend=True
    )
    
    return fig

def create_accuracy_metrics_chart(metrics):
    """
    Create gauge charts for accuracy metrics
    
    Args:
        metrics: Dictionary of metrics
    
    Returns:
        Plotly figure object
    """
    fig = go.Figure()
    
    # Create subplots for multiple gauges
    if 'accuracy' in metrics:
        fig.add_trace(go.Indicator(
            mode="gauge+number+delta",
            value=metrics['accuracy'],
            domain={'x': [0, 0.3], 'y': [0, 1]},
            title={'text': "Accuracy (%)"},
            delta={'reference': 80},
            gauge={
                'axis': {'range': [None, 100]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [0, 50], 'color': "lightgray"},
                    {'range': [50, 80], 'color': "gray"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 90
                }
            }
        ))
    
    if 'mase' in metrics and metrics['mase'] != np.inf:
        fig.add_trace(go.Indicator(
            mode="gauge+number+delta",
            value=metrics['mase'],
            domain={'x': [0.35, 0.65], 'y': [0, 1]},
            title={'text': "MASE"},
            delta={'reference': 1.0},
            gauge={
                'axis': {'range': [0, 2]},
                'bar': {'color': "green" if metrics['mase'] < 1 else "orange"},
                'steps': [
                    {'range': [0, 0.5], 'color': "lightgreen"},
                    {'range': [0.5, 1], 'color': "yellow"},
                    {'range': [1, 2], 'color': "lightcoral"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 1
                }
            }
        ))
    
    if 'mae' in metrics:
        fig.add_trace(go.Indicator(
            mode="number+delta",
            value=metrics['mae'],
            domain={'x': [0.7, 1], 'y': [0, 1]},
            title={'text': "MAE"},
            delta={'reference': metrics.get('baseline_mae', metrics['mae'] * 1.2)}
        ))
    
    fig.update_layout(
        height=200,
        margin=dict(l=20, r=20, t=40, b=20)
    )
    
    return fig

def create_data_overview_chart(df, item_column='ItemNumber', quantity_column='Quantity'):
    """
    Create overview charts for the loaded data
    
    Args:
        df: Input DataFrame
        item_column: Name of item column
        quantity_column: Name of quantity column
    
    Returns:
        Plotly figure object
    """
    # Aggregate by item
    item_summary = df.groupby(item_column)[quantity_column].agg(['sum', 'mean', 'count']).reset_index()
    item_summary.columns = ['Item', 'Total Quantity', 'Average Quantity', 'Records']
    
    # Sort by total quantity
    item_summary = item_summary.sort_values('Total Quantity', ascending=False).head(20)
    
    # Create bar chart
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=item_summary['Item'],
        y=item_summary['Total Quantity'],
        name='Total Quantity',
        marker_color='lightblue',
        hovertemplate='Item: %{x}<br>Total: %{y:,.0f}<extra></extra>'
    ))
    
    # Add average line on secondary y-axis
    fig.add_trace(go.Scatter(
        x=item_summary['Item'],
        y=item_summary['Average Quantity'],
        name='Average Quantity',
        yaxis='y2',
        line=dict(color='red', width=2),
        marker=dict(size=8),
        hovertemplate='Item: %{x}<br>Average: %{y:.1f}<extra></extra>'
    ))
    
    fig.update_layout(
        title='Top 20 Items by Total Quantity',
        xaxis_title='Item',
        yaxis=dict(title='Total Quantity', side='left'),
        yaxis2=dict(title='Average Quantity', overlaying='y', side='right'),
        xaxis_tickangle=-45,
        height=CHART_HEIGHT,
        hovermode='x unified',
        showlegend=True,
        legend=dict(x=0.01, y=0.99, bgcolor='rgba(255,255,255,0.8)')
    )
    
    return fig

def create_time_series_decomposition_plot(data, item_name):
    """
    Create time series decomposition plot
    
    Args:
        data: Time series data
        item_name: Name of the item
    
    Returns:
        Plotly figure object
    """
    from statsmodels.tsa.seasonal import seasonal_decompose
    
    try:
        # Perform decomposition
        decomposition = seasonal_decompose(data, model='additive', period=12)
        
        # Create subplots
        from plotly.subplots import make_subplots
        
        fig = make_subplots(
            rows=4, cols=1,
            subplot_titles=('Original', 'Trend', 'Seasonal', 'Residual'),
            vertical_spacing=0.05
        )
        
        # Add traces
        fig.add_trace(
            go.Scatter(y=data.values, mode='lines', name='Original', line=dict(color='blue')),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(y=decomposition.trend, mode='lines', name='Trend', line=dict(color='red')),
            row=2, col=1
        )
        
        fig.add_trace(
            go.Scatter(y=decomposition.seasonal, mode='lines', name='Seasonal', line=dict(color='green')),
            row=3, col=1
        )
        
        fig.add_trace(
            go.Scatter(y=decomposition.resid, mode='lines', name='Residual', line=dict(color='purple')),
            row=4, col=1
        )
        
        # Update layout
        fig.update_layout(
            title=f'Time Series Decomposition - {item_name}',
            height=CHART_HEIGHT * 1.5,
            showlegend=False
        )
        
        return fig
        
    except Exception as e:
        st.error(f"Could not perform decomposition: {str(e)}")
        return None

def create_forecast_comparison_plot(forecast_results):
    """
    Create plot comparing forecasts for multiple items
    
    Args:
        forecast_results: List of forecast results
    
    Returns:
        Plotly figure object
    """
    fig = go.Figure()
    
    colors = px.colors.qualitative.Plotly
    
    for i, result in enumerate(forecast_results):
        item_name = result['item']
        forecast_data = pd.DataFrame(result['result']['Forecast'])
        forecast_data['Date'] = pd.to_datetime(forecast_data['Date'])
        
        fig.add_trace(go.Scatter(
            x=forecast_data['Date'],
            y=forecast_data['Forecast'],
            mode='lines+markers',
            name=item_name,
            line=dict(color=colors[i % len(colors)], width=2),
            marker=dict(size=5),
            hovertemplate=f'{item_name}<br>Date: %{{x}}<br>Forecast: %{{y:.0f}}<extra></extra>'
        ))
    
    fig.update_layout(
        title='Forecast Comparison - Multiple Items',
        xaxis_title='Date',
        yaxis_title='Forecasted Quantity',
        height=CHART_HEIGHT,
        hovermode='x unified',
        showlegend=True,
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1,
            xanchor="left",
            x=1.02
        )
    )
    
    return fig

def display_metrics_cards(metrics, col1, col2, col3, col4=None):
    """
    Display metrics in card format
    
    Args:
        metrics: Dictionary of metrics
        col1, col2, col3, col4: Streamlit columns
    """
    with col1:
        st.metric("Best Model", metrics.get('model', 'N/A'))
    
    with col2:
        mae_value = metrics.get('mae', 0)
        st.metric("MAE", f"{mae_value:.2f}")
    
    with col3:
        if 'mase' in metrics and metrics['mase'] != np.inf:
            mase_value = metrics['mase']
            delta_color = "normal" if mase_value < 1 else "inverse"
            st.metric("MASE", f"{mase_value:.2f}", delta="vs naive", delta_color=delta_color)
        else:
            st.metric("MASE", "N/A")
    
    if col4:
        with col4:
            accuracy = metrics.get('accuracy', 0)
            st.metric("Accuracy", f"{accuracy:.1f}%")

def create_forecast_table(forecast_data):
    """
    Create formatted table for forecast data
    
    Args:
        forecast_data: DataFrame with forecast data
    
    Returns:
        Styled DataFrame
    """
    if isinstance(forecast_data, list):
        df = pd.DataFrame(forecast_data)
    else:
        df = forecast_data.copy()
    
    # Format date column
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date']).dt.strftime('%Y-%m-%d')
    
    # Round numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].round(2)
    
    # Apply styling
    styled_df = df.style.format({
        col: '{:.2f}' for col in numeric_cols
    })
    
    return styled_df
