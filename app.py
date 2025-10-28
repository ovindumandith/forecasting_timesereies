"""
Main Application for Enhanced Time Series Forecasting System
Integrates all modules and provides the Streamlit interface
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime

# Import configuration
from config import (
    APP_TITLE, APP_CAPTION, PAGE_LAYOUT,
    AVAILABLE_METRICS, DEFAULT_METRIC,
    GROUPING_PATTERNS, TIME_FREQUENCIES,
    DEFAULT_SEASONALITY, DEFAULT_HORIZON, DEFAULT_TRAIN_RATIO,
    initialize_session_state, get_example_data, get_models_info
)

# Import data processing functions
from data_processing import (
    load_csv_file, aggregate_items_by_group,
    validate_data, get_data_summary
)

# Import forecasting functions
from forecasting import (
    run_forecast, run_batch_forecast, run_ensemble_forecast,
    save_forecast_to_history, update_forecast_adjustments,
    compare_forecasts, generate_forecast_report
)

# Import visualization functions
from visualization import (
    create_forecast_plot, create_model_comparison_chart,
    create_residual_plot, create_accuracy_metrics_chart,
    create_data_overview_chart, create_time_series_decomposition_plot,
    create_forecast_comparison_plot, display_metrics_cards,
    create_forecast_table
)

# Import metrics functions
from metrics import format_metrics_display, evaluate_forecast_quality

def display_past_forecast_details(forecast_entry):
    """Display detailed view of a past forecast"""
    metadata = forecast_entry['metadata']
    result = forecast_entry['result']
    
    st.subheader(f"📊 Forecast Details - ID: {forecast_entry['id']}")
    
    # Forecast metadata
    col1, col2, col3, col4 = st.columns(4)
    
    metrics = {
        'model': result['BestModel'][0]['Best Model'],
        'mae': result['BestModel'][0]['MAE'],
        'mase': result['BestModel'][0].get('MASE', np.inf),
        'accuracy': result['BestModel'][0]['Accuracy']
    }
    
    display_metrics_cards(metrics, col1, col2, col3, col4)
    
    # Additional metadata
    st.write("**Forecast Parameters:**")
    param_col1, param_col2, param_col3 = st.columns(3)
    
    with param_col1:
        st.write(f"- Item: {metadata['item']}")
        st.write(f"- Grouping: {metadata['grouping_parameter']}")
        st.write(f"- Horizon: {metadata['horizon']}")
    
    with param_col2:
        st.write(f"- Seasonality: {metadata['seasonality']}")
        st.write(f"- Train Ratio: {metadata['train_ratio']}")
        st.write(f"- Date Range: {metadata['date_range']}")
    
    with param_col3:
        st.write(f"- Data Points: {metadata['data_points']}")
        st.write(f"- Selection Metric: {metadata.get('metric_used', 'MAE')}")
        st.write(f"- Created: {forecast_entry['timestamp'].strftime('%Y-%m-%d %H:%M')}")
    
    # Add toggle for showing original forecast
    if forecast_entry.get('adjusted_forecast'):
        show_original = st.checkbox(
            "Show Original Forecast alongside Operational Forecast", 
            value=True, 
            key=f"toggle_original_{forecast_entry['id']}",
            help="Toggle to compare the original model forecast with your adjusted operational forecast"
        )
    else:
        show_original = False
    
    # Create visualization
    historical_data = result.get('HistoricalData', [])
    forecast_data = pd.DataFrame(result['Forecast'])
    
    fig = create_forecast_plot(
        historical_data, 
        forecast_data, 
        metadata['item'],
        forecast_entry.get('adjusted_forecast'),
        show_original
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Add tabs for detailed information
    tab1, tab2, tab3, tab4 = st.tabs(["📈 Forecast Data", "📊 Model Comparison", "🔍 Diagnostics", "📥 Downloads"])
    
    with tab1:
        st.subheader("Forecast Values")
        
        # Allow editing of forecast
        if st.checkbox("Enable forecast adjustment", key=f"edit_{forecast_entry['id']}"):
            st.info("📝 Edit the forecast values below and click 'Save Adjustments'")
            
            # Create editable dataframe
            if forecast_entry.get('adjusted_forecast'):
                edit_df = pd.DataFrame(forecast_entry['adjusted_forecast'])
            else:
                edit_df = forecast_data.copy()
                edit_df['AdjustedForecast'] = edit_df['Forecast']
            
            edited_df = st.data_editor(
                edit_df[['Date', 'Forecast', 'AdjustedForecast']],
                key=f"editor_{forecast_entry['id']}",
                use_container_width=True
            )
            
            if st.button("💾 Save Adjustments", key=f"save_{forecast_entry['id']}"):
                update_forecast_adjustments(forecast_entry['id'], edited_df)
                st.success("✅ Forecast adjustments saved!")
                st.rerun()
        else:
            # Display forecast table
            display_df = forecast_data[['Date', 'Forecast', 'ForecastRounded']].copy()
            display_df['Date'] = pd.to_datetime(display_df['Date']).dt.strftime('%Y-%m-%d')
            st.dataframe(display_df, use_container_width=True)
    
    with tab2:
        if 'AllModels' in result:
            st.subheader("Model Performance Comparison")
            
            # Select metric for comparison
            metric_option = st.selectbox(
                "Select metric to visualize",
                ["mae", "mase", "accuracy"],
                key=f"metric_viz_{forecast_entry['id']}"
            )
            
            # Create comparison chart
            fig_comparison = create_model_comparison_chart(result['AllModels'], metric_option)
            st.plotly_chart(fig_comparison, use_container_width=True)
            
            # Show top models table
            st.subheader("Top 10 Models")
            top_models = []
            sorted_models = sorted(result['AllModels'].items(), key=lambda x: x[1]['mae'])[:10]
            
            for rank, (model_name, model_result) in enumerate(sorted_models, 1):
                top_models.append({
                    'Rank': rank,
                    'Model': model_name,
                    'MAE': f"{model_result['mae']:.2f}",
                    'MASE': f"{model_result.get('mase', np.inf):.2f}" if model_result.get('mase', np.inf) != np.inf else "N/A",
                    'Accuracy': f"{model_result['accuracy']:.1f}%"
                })
            
            st.dataframe(pd.DataFrame(top_models), use_container_width=True, hide_index=True)
    
    with tab3:
        st.subheader("Forecast Diagnostics")
        
        # Evaluate forecast quality
        quality = evaluate_forecast_quality({
            'mae': result['BestModel'][0]['MAE'],
            'mase': result['BestModel'][0].get('MASE', np.inf),
            'accuracy': result['BestModel'][0]['Accuracy']
        })
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Overall Rating:**", quality['overall_rating'])
            
            if quality['strengths']:
                st.write("**Strengths:**")
                for strength in quality['strengths']:
                    st.write(f"✅ {strength}")
        
        with col2:
            if quality['weaknesses']:
                st.write("**Areas for Improvement:**")
                for weakness in quality['weaknesses']:
                    st.write(f"⚠️ {weakness}")
            
            if quality['recommendations']:
                st.write("**Recommendations:**")
                for rec in quality['recommendations']:
                    st.write(f"💡 {rec}")
        
        # Show accuracy metrics gauge
        st.subheader("Performance Metrics")
        metrics_fig = create_accuracy_metrics_chart({
            'accuracy': result['BestModel'][0]['Accuracy'],
            'mase': result['BestModel'][0].get('MASE', np.inf),
            'mae': result['BestModel'][0]['MAE']
        })
        st.plotly_chart(metrics_fig, use_container_width=True)
    
    with tab4:
        st.subheader("Download Options")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            # Prepare download data
            if forecast_entry.get('adjusted_forecast'):
                download_df = pd.DataFrame(forecast_entry['adjusted_forecast'])
                download_df['Date'] = pd.to_datetime(download_df['Date']).dt.strftime('%Y-%m-%d')
            else:
                download_df = forecast_data.copy()
                download_df['Date'] = pd.to_datetime(download_df['Date']).dt.strftime('%Y-%m-%d')
            
            csv = download_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Forecast Data",
                data=csv,
                file_name=f"forecast_{metadata['item']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
        
        with col2:
            if historical_data:
                hist_display = pd.DataFrame(historical_data)
                date_col = 'DateKey' if 'DateKey' in hist_display.columns else 'Date'
                hist_display[date_col] = pd.to_datetime(hist_display[date_col]).dt.strftime('%Y-%m-%d')
                hist_display = hist_display.rename(columns={date_col: 'Date'})
                csv_historical = hist_display.to_csv(index=False)
                st.download_button(
                    label="📥 Download Historical Data",
                    data=csv_historical,
                    file_name=f"historical_{metadata['item']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )
        
        with col3:
            # Generate and download report
            report = generate_forecast_report(result, metadata['item'])
            report_text = f"""
Forecast Report - {metadata['item']}
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}

Model Used: {report['model_used']}
MAE: {report['metrics']['MAE']:.2f}
MASE: {report['metrics']['MASE']:.2f if report['metrics']['MASE'] != np.inf else 'N/A'}
Accuracy: {report['metrics']['Accuracy']:.1f}%

Forecast Summary:
- Horizon: {report['forecast_summary']['horizon']} periods
- Total Forecast: {report['forecast_summary']['total_forecast']:.0f}
- Average Forecast: {report['forecast_summary']['mean_forecast']:.1f}
- Range: {report['forecast_summary']['min_forecast']:.0f} to {report['forecast_summary']['max_forecast']:.0f}

Recommendations:
{chr(10).join(['- ' + rec for rec in report['recommendations']])}
            """
            st.download_button(
                label="📄 Download Report",
                data=report_text,
                file_name=f"report_{metadata['item']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain"
            )

def main():
    """Main application function"""
    
    # Page configuration
    st.set_page_config(page_title=APP_TITLE, layout=PAGE_LAYOUT)
    
    # Initialize session state
    initialize_session_state()
    
    # Title and caption
    st.title(APP_TITLE)
    st.caption(APP_CAPTION)
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("📁 Data Upload")
        uploaded_file = st.file_uploader(
            "Choose CSV file",
            type="csv",
            help="Upload a CSV file with columns: ItemNumber, Date, Quantity"
        )
        
        if uploaded_file is not None:
            if (st.session_state.uploaded_file_name != uploaded_file.name or 
                st.session_state.loaded_data is None):
                df = load_csv_file(uploaded_file)
                if df is not None:
                    # Validate data
                    is_valid, message = validate_data(df)
                    if is_valid:
                        st.session_state.loaded_data = df
                        st.session_state.uploaded_file_name = uploaded_file.name
                        st.success(f"✅ {message}")
                        st.write(f"📊 Shape: {df.shape}")
                        st.write(f"📅 Date range: {df['Date'].min()} to {df['Date'].max()}")
                    else:
                        st.error(f"❌ {message}")
        
        st.markdown("---")
        
        # Model Selection Metric
        st.header("🎯 Model Selection")
        metric_option = st.radio(
            "Select best model based on:",
            AVAILABLE_METRICS,
            index=AVAILABLE_METRICS.index(st.session_state.model_selection_metric),
            help="""
            **MAE (Mean Absolute Error)**: Average of absolute differences between predicted and actual values.
            Lower is better.
            
            **MASE (Mean Absolute Scaled Error)**: Scaled error compared to naive forecast.
            MASE < 1 means better than naive, MASE = 1 means equal to naive, MASE > 1 means worse than naive.
            """
        )
        st.session_state.model_selection_metric = metric_option
        
        if metric_option == "MASE":
            st.info("📊 MASE provides scale-independent comparison across different time series")
        else:
            st.info("📊 MAE provides absolute error in original units")
        
        st.markdown("---")
        
        # Grouping Options
        st.header("🔗 Item Grouping")
        use_grouping = st.checkbox(
            "Enable Item Grouping",
            value=False,
            help="Group similar items before forecasting (e.g., SKU_G1.01, SKU_G1.02 → SKU_G1)"
        )
        
        grouping_pattern = None
        custom_separator = None
        
        if use_grouping:
            grouping_pattern = st.selectbox(
                "Grouping Pattern",
                GROUPING_PATTERNS,
                index=2
            )
            
            if grouping_pattern == "Custom Separator":
                custom_separator = st.text_input("Enter separator character", value="_")
        
        st.markdown("---")
        
        # Forecast Parameters
        st.header("⚙️ Forecast Parameters")
        
        grouping_parameter = st.selectbox(
            "Time Frequency",
            list(TIME_FREQUENCIES.keys()),
            index=2,
            format_func=lambda x: TIME_FREQUENCIES[x]
        )
        
        seasonality = st.slider(
            "Seasonality",
            min_value=2,
            max_value=24,
            value=DEFAULT_SEASONALITY,
            help="Number of periods in seasonal cycle"
        )
        
        horizon = st.slider(
            "Forecast Horizon",
            min_value=1,
            max_value=24,
            value=DEFAULT_HORIZON,
            help="Number of periods to forecast"
        )
        
        train_ratio = st.slider(
            "Training Data Ratio",
            min_value=0.6,
            max_value=0.9,
            value=DEFAULT_TRAIN_RATIO,
            step=0.05,
            help="Proportion of data used for training vs validation"
        )
        
        st.markdown("---")
        
        # Advanced Options
        with st.expander("🔧 Advanced Options"):
            ensemble_option = st.checkbox(
                "Use Ensemble Forecasting",
                value=False,
                help="Combine top N models for improved accuracy"
            )
            
            if ensemble_option:
                ensemble_top_n = st.slider(
                    "Number of models to ensemble",
                    min_value=2,
                    max_value=5,
                    value=3
                )
            
            show_decomposition = st.checkbox(
                "Show Time Series Decomposition",
                value=False,
                help="Display trend, seasonal, and residual components"
            )
    
    # Main content area
    main_tab1, main_tab2, main_tab3 = st.tabs(["📊 Forecasting", "📚 Past Forecasts", "📈 Data Overview"])
    
    with main_tab1:
        if st.session_state.loaded_data is not None:
            df = st.session_state.loaded_data
            
            # Process the data
            df['Date'] = pd.to_datetime(df['Date'])
            
            # Apply grouping if enabled
            if use_grouping and grouping_pattern:
                df, group_mapping = aggregate_items_by_group(
                    df, 
                    grouping_pattern, 
                    custom_separator
                )
                st.info(f"✅ Items aggregated using pattern: {grouping_pattern}")
            
            # Item selection
            available_items = sorted(df['ItemNumber'].unique())
            
            forecast_mode = st.radio(
                "Forecast Mode",
                ["Single Item", "Multiple Items", "All Items"],
                horizontal=True
            )
            
            if forecast_mode == "Single Item":
                selected_items = [st.selectbox("Select Item", available_items)]
            elif forecast_mode == "Multiple Items":
                selected_items = st.multiselect(
                    "Select Items",
                    available_items,
                    default=available_items[:min(3, len(available_items))]
                )
            else:  # All Items
                selected_items = available_items
                st.info(f"Forecasting all {len(available_items)} items")
            
            if selected_items:
                # Display data summary
                summary = get_data_summary(df, selected_items)
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Items Selected", len(selected_items))
                with col2:
                    st.metric("Total Records", summary['total_records'])
                with col3:
                    st.metric("Date Range", f"{summary['date_range']['start'].date()} to {summary['date_range']['end'].date()}")
                with col4:
                    st.metric("Total Quantity", f"{summary['quantity_stats']['total']:,.0f}")
                
                st.markdown("---")
                
                # Run forecast button
                col1, col2, col3 = st.columns([2, 1, 1])
                with col1:
                    if st.button("🚀 Run Forecast", type="primary", use_container_width=True):
                        with st.spinner("Running forecasts..."):
                            progress_bar = st.progress(0)
                            status_text = st.empty()
                            
                            # Prepare data for each item
                            items_data_dict = {}
                            for item in selected_items:
                                items_data_dict[item] = df[df['ItemNumber'] == item]
                            
                            forecast_results = []
                            
                            for idx, (item, item_data) in enumerate(items_data_dict.items()):
                                status_text.text(f"Processing {item}... ({idx+1}/{len(selected_items)})")
                                
                                # Run appropriate forecast
                                if ensemble_option and 'ensemble_top_n' in locals():
                                    result = run_ensemble_forecast(
                                        item_data, 
                                        item, 
                                        grouping_parameter, 
                                        seasonality, 
                                        horizon,
                                        train_ratio,
                                        ensemble_top_n
                                    )
                                else:
                                    result = run_forecast(
                                        item_data, 
                                        item, 
                                        grouping_parameter, 
                                        seasonality, 
                                        horizon,
                                        train_ratio
                                    )
                                
                                if "error" not in result:
                                    forecast_results.append({
                                        'item': item,
                                        'result': result
                                    })
                                    
                                    # Save to history
                                    metadata = {
                                        'item': item,
                                        'grouping_parameter': grouping_parameter,
                                        'seasonality': seasonality,
                                        'horizon': horizon,
                                        'train_ratio': train_ratio,
                                        'date_range': f"{df['Date'].min().date()} to {df['Date'].max().date()}",
                                        'data_points': len(item_data),
                                        'metric_used': st.session_state.model_selection_metric
                                    }
                                    save_forecast_to_history(result, metadata)
                                else:
                                    st.error(result["error"])
                                
                                progress_bar.progress((idx + 1) / len(selected_items))
                            
                            status_text.text("✅ Forecasting complete!")
                            
                            # Display results
                            if forecast_results:
                                st.success(f"Successfully forecasted {len(forecast_results)} item(s)")
                                
                                # Display comparison if multiple items
                                if len(forecast_results) > 1:
                                    st.subheader("📊 Forecast Comparison")
                                    comparison_df = compare_forecasts(forecast_results)
                                    st.dataframe(comparison_df, use_container_width=True)
                                    
                                    # Create comparison plot
                                    comparison_fig = create_forecast_comparison_plot(forecast_results)
                                    st.plotly_chart(comparison_fig, use_container_width=True)
                                
                                # Display individual forecasts
                                for forecast_item in forecast_results:
                                    with st.expander(f"📈 {forecast_item['item']} Forecast", expanded=(len(forecast_results) == 1)):
                                        result = forecast_item['result']
                                        
                                        # Display metrics
                                        metrics = {
                                            'model': result['BestModel'][0]['Best Model'],
                                            'mae': result['BestModel'][0]['MAE'],
                                            'mase': result['BestModel'][0].get('MASE', np.inf),
                                            'accuracy': result['BestModel'][0]['Accuracy']
                                        }
                                        
                                        col1, col2, col3, col4 = st.columns(4)
                                        display_metrics_cards(metrics, col1, col2, col3, col4)
                                        
                                        # Create visualization
                                        fig = create_forecast_plot(
                                            result['HistoricalData'],
                                            pd.DataFrame(result['Forecast']),
                                            forecast_item['item']
                                        )
                                        st.plotly_chart(fig, use_container_width=True)
                                        
                                        # Show decomposition if requested
                                        if show_decomposition and 'show_decomposition' in locals():
                                            item_data_ts = items_data_dict[forecast_item['item']]
                                            ts_data = item_data_ts.groupby('Date')['Quantity'].sum()
                                            decomp_fig = create_time_series_decomposition_plot(
                                                ts_data,
                                                forecast_item['item']
                                            )
                                            if decomp_fig:
                                                st.plotly_chart(decomp_fig, use_container_width=True)
                
                with col2:
                    if st.button("📊 Show Model Details"):
                        if st.session_state.current_forecast_result:
                            with st.expander("Model Performance Details", expanded=True):
                                all_models = st.session_state.current_forecast_result.get('AllModels', {})
                                if all_models:
                                    metrics_df = format_metrics_display(all_models)
                                    st.dataframe(metrics_df, use_container_width=True)
                
                with col3:
                    if st.button("🔄 Clear Results"):
                        st.session_state.current_forecast_result = None
                        st.session_state.current_forecast_metadata = None
                        st.rerun()
        else:
            st.info("👈 Please upload a CSV file from the sidebar to get started")
            
            st.subheader("📝 Expected CSV Format")
            st.write("Your CSV file should contain the following columns:")
            
            example_df = pd.DataFrame(get_example_data())
            st.dataframe(example_df, use_container_width=True)
            
            st.write("**Column Requirements:**")
            st.write("- **ItemNumber**: Unique identifier for each item/product")
            st.write("- **Date**: Date in YYYY-MM-DD format")
            st.write("- **Quantity**: Numeric value representing sales quantity")
            
            st.info("💡 **Grouping Feature**: Enable 'Item Grouping' in the sidebar to aggregate similar SKUs before forecasting")
            
            st.subheader("🤖 Available Forecasting Models")
            models_df = pd.DataFrame(get_models_info())
            st.dataframe(models_df, use_container_width=True)
    
    with main_tab2:
        st.header("📚 Past Forecasts History")
        
        if len(st.session_state.past_forecasts) == 0:
            st.info("No past forecasts available. Run a forecast first to see history.")
        else:
            past_forecasts_summary = []
            for forecast in st.session_state.past_forecasts:
                summary = {
                    'ID': forecast['id'],
                    'Item': forecast['metadata']['item'],
                    'Model': forecast['result']['BestModel'][0]['Best Model'],
                    'Accuracy': f"{forecast['result']['BestModel'][0]['Accuracy']:.1f}%",
                    'MAE': f"{forecast['result']['BestModel'][0]['MAE']:.2f}",
                    'MASE': f"{forecast['result']['BestModel'][0].get('MASE', np.inf):.2f}" if forecast['result']['BestModel'][0].get('MASE', np.inf) != np.inf else "N/A",
                    'Metric': forecast['metadata'].get('metric_used', 'MAE'),
                    'Horizon': forecast['metadata']['horizon'],
                    'Created': forecast['timestamp'].strftime('%Y-%m-%d %H:%M'),
                    'Adjusted': '✅' if forecast.get('adjusted_forecast') else '❌'
                }
                past_forecasts_summary.append(summary)
            
            summary_df = pd.DataFrame(past_forecasts_summary)
            
            st.subheader(f"📊 Forecast History ({len(st.session_state.past_forecasts)} forecasts)")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                item_filter = st.selectbox("Filter by Item", ["All"] + list(summary_df['Item'].unique()))
            with col2:
                model_filter = st.selectbox("Filter by Model", ["All"] + list(summary_df['Model'].unique()))
            with col3:
                if st.button("🗑️ Clear All History"):
                    if st.checkbox("Confirm deletion"):
                        st.session_state.past_forecasts = []
                        st.rerun()
            
            filtered_summary = summary_df.copy()
            if item_filter != "All":
                filtered_summary = filtered_summary[filtered_summary['Item'] == item_filter]
            if model_filter != "All":
                filtered_summary = filtered_summary[filtered_summary['Model'] == model_filter]
            
            st.write(f"Showing {len(filtered_summary)} of {len(summary_df)} forecasts")
            
            if len(filtered_summary) > 0:
                selection = st.dataframe(
                    filtered_summary,
                    use_container_width=True,
                    on_select="rerun",
                    selection_mode="single-row",
                    hide_index=True
                )
                
                if selection.selection.rows:
                    selected_row_index = selection.selection.rows[0]
                    selected_forecast_id = filtered_summary.iloc[selected_row_index]['ID']
                    
                    selected_forecast = next((f for f in st.session_state.past_forecasts if f['id'] == selected_forecast_id), None)
                    
                    if selected_forecast:
                        st.markdown("---")
                        display_past_forecast_details(selected_forecast)
                        
                        col1, col2 = st.columns([3, 1])
                        with col2:
                            if st.button(f"🗑️ Delete Forecast ID: {selected_forecast_id}"):
                                st.session_state.past_forecasts = [f for f in st.session_state.past_forecasts if f['id'] != selected_forecast_id]
                                st.success(f"Forecast ID {selected_forecast_id} deleted successfully!")
                                st.rerun()
                
                st.info("💡 Click on any row above to view detailed forecast results, charts, and metrics.")
            else:
                st.warning("No forecasts match the selected filters.")
    
    with main_tab3:
        st.header("📈 Data Overview")
        
        if st.session_state.loaded_data is not None:
            df = st.session_state.loaded_data
            
            # Overall statistics
            st.subheader("📊 Overall Statistics")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Records", f"{len(df):,}")
            with col2:
                st.metric("Unique Items", df['ItemNumber'].nunique())
            with col3:
                st.metric("Date Range", f"{(pd.to_datetime(df['Date'].max()) - pd.to_datetime(df['Date'].min())).days} days")
            with col4:
                st.metric("Total Quantity", f"{df['Quantity'].sum():,.0f}")
            
            # Create overview chart
            st.subheader("📊 Top Items by Quantity")
            overview_fig = create_data_overview_chart(df)
            st.plotly_chart(overview_fig, use_container_width=True)
            
            # Time series overview
            st.subheader("📅 Time Series Overview")
            df['Date'] = pd.to_datetime(df['Date'])
            daily_totals = df.groupby('Date')['Quantity'].sum().reset_index()
            
            fig_ts = go.Figure()
            fig_ts.add_trace(go.Scatter(
                x=daily_totals['Date'],
                y=daily_totals['Quantity'],
                mode='lines',
                name='Daily Total',
                line=dict(color='blue', width=1)
            ))
            
            # Add 7-day moving average
            daily_totals['MA7'] = daily_totals['Quantity'].rolling(window=7, min_periods=1).mean()
            fig_ts.add_trace(go.Scatter(
                x=daily_totals['Date'],
                y=daily_totals['MA7'],
                mode='lines',
                name='7-Day Average',
                line=dict(color='red', width=2)
            ))
            
            fig_ts.update_layout(
                title='Total Quantity Over Time',
                xaxis_title='Date',
                yaxis_title='Quantity',
                height=400,
                hovermode='x unified'
            )
            
            st.plotly_chart(fig_ts, use_container_width=True)
            
            # Data quality check
            st.subheader("🔍 Data Quality Check")
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Missing Values:**")
                missing = df.isnull().sum()
                if missing.sum() == 0:
                    st.success("✅ No missing values found")
                else:
                    st.warning("⚠️ Missing values detected:")
                    st.write(missing[missing > 0])
            
            with col2:
                st.write("**Data Distribution:**")
                st.write(f"- Mean Quantity: {df['Quantity'].mean():.2f}")
                st.write(f"- Median Quantity: {df['Quantity'].median():.2f}")
                st.write(f"- Std Dev: {df['Quantity'].std():.2f}")
                st.write(f"- Min: {df['Quantity'].min():.0f}")
                st.write(f"- Max: {df['Quantity'].max():.0f}")
        else:
            st.info("👈 Please upload a CSV file from the sidebar to see data overview")

if __name__ == "__main__":
    main()
