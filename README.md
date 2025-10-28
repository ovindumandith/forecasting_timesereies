# 🔮 Enhanced Time Series Forecasting System

A comprehensive, modular time series forecasting application with advanced model selection, MASE metrics, and enhanced LightGBM implementations.

## ✨ Key Features

### 🎯 Advanced Metrics
- **MAE (Mean Absolute Error)** - Traditional error metric
- **MASE (Mean Absolute Scaled Error)** - Scale-independent comparison
- **Dynamic Model Selection** - Choose best model based on MAE or MASE
- **Accuracy Metrics** - Comprehensive accuracy calculations

### 🤖 Enhanced Models
- **43+ Forecasting Models** including:
  - Naive and Baseline models
  - Moving Averages (Simple, Weighted, Exponential)
  - AutoRegressive (AR) models
  - Exponential Smoothing variants
  - ARIMA, SARIMAX, ETS
  - **5 LightGBM Variants** (Balanced, Shallow, Deep, Conservative, Ensemble)
  - **Hybrid Models** (LightGBM + Statistical)
  - XGBoost variations

### 📊 Features
- **Item Grouping** - Aggregate similar SKUs before forecasting
- **Batch Forecasting** - Process multiple items simultaneously
- **Ensemble Forecasting** - Combine top N models
- **Forecast Adjustments** - Manual editing of forecasts
- **Historical Tracking** - Complete forecast history
- **Interactive Visualizations** - Plotly-based charts
- **Export Options** - CSV, reports, and analysis

## 🚀 Quick Start

### Installation

1. **Clone or download all files** to a directory

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Run the application:**
```bash
streamlit run app.py
```

Or use the launcher:
```bash
python run.py
```

### Data Format

Your CSV file should have three columns:
- `ItemNumber` - Product/SKU identifier
- `Date` - Date in YYYY-MM-DD format
- `Quantity` - Numeric quantity value

Example:
```csv
ItemNumber,Date,Quantity
ITEM001,2023-01-01,23
ITEM001,2023-01-02,18
SKU_G1.01,2023-01-01,27
```

## 📁 Project Structure

```
forecasting-system/
│
├── app.py                 # Main Streamlit application
├── config.py             # Configuration and constants
├── data_processing.py    # Data loading and preprocessing
├── metrics.py           # Accuracy metrics and MASE
├── models.py            # All forecasting model implementations
├── forecasting.py       # Forecasting orchestration logic
├── visualization.py     # Plotting and charts
├── requirements.txt     # Python dependencies
├── run.py              # Application launcher
└── README.md           # This file
```

## 🎮 Usage Guide

### 1. Upload Data
- Click on the file uploader in the sidebar
- Select your CSV file
- System validates data automatically

### 2. Configure Settings
- **Model Selection Metric**: Choose MAE or MASE
- **Item Grouping**: Enable to aggregate similar SKUs
- **Time Frequency**: Daily, Weekly, or Monthly
- **Forecast Horizon**: Number of periods to forecast
- **Training Ratio**: Split between training and validation

### 3. Run Forecast
- Select single item, multiple items, or all items
- Click "Run Forecast" button
- View results with interactive charts

### 4. Analyze Results
- Compare model performance
- View detailed metrics (MAE, MASE, Accuracy)
- Adjust forecasts manually if needed
- Export results as CSV or reports

## 🔧 Advanced Features

### MASE Metric
MASE compares your forecast to a naive baseline:
- **MASE < 1.0**: Better than naive forecast ✅
- **MASE = 1.0**: Equivalent to naive forecast
- **MASE > 1.0**: Worse than naive forecast ⚠️

### LightGBM Variants

1. **Balanced**: General purpose, good starting point
2. **Shallow**: Best for small datasets (<50 points)
3. **Deep**: Complex patterns, large datasets
4. **Conservative**: High regularization, noisy data
5. **Hybrid**: Combines statistical baseline with ML

### Ensemble Forecasting
- Combines top 3-5 models
- Weighted by inverse MAE
- More stable predictions
- Reduced overfitting risk

## 📈 Performance Tips

### For Small Datasets (<30 points)
- Use `LightGBM_Shallow` or `LightGBM_Conservative`
- Enable MASE metric for better model selection
- Consider ensemble of simple models (MA, EWMA)

### For Noisy Data
- Use `LightGBM_Conservative` or `LightGBM_Hybrid_MA`
- Increase training ratio to 0.85
- Enable ensemble forecasting

### For Seasonal Data
- Set appropriate seasonality parameter
- Use SARIMAX or ETS models
- Consider STL+ARIMA decomposition

## 🐛 Troubleshooting

### LightGBM produces straight lines
- Solution: Use `LightGBM_Hybrid_MA` variant
- Increase smoothing factor in config.py
- Check if data has sufficient variation

### MASE shows infinity
- Cause: Training data has no variation
- Solution: Use MAE metric instead
- Check data quality

### Low accuracy across all models
- Check for outliers in data
- Consider data transformation
- Use ensemble methods
- Review seasonality settings

## 📊 Model Selection Guide

| Dataset Size | Best Models | Metric |
|-------------|-------------|---------|
| < 20 points | EWMA, MA, LightGBM_Shallow | MASE |
| 20-50 points | AR, LightGBM_Conservative, ARIMA | MASE |
| 50-100 points | LightGBM_Balanced, SARIMAX | MAE |
| > 100 points | LightGBM_Deep, Ensemble | MAE |

## 🎯 Expected Performance

Based on testing with 22 training points:
- **Top Models**: EWMA_12, MA_12, LightGBM_Hybrid_MA
- **Accuracy Range**: 75-88%
- **MASE Range**: 0.5-1.2 for good models

## 📝 Version History

- **v2.0** - Enhanced version with MASE, improved LightGBM
- **v1.0** - Original implementation

## 🤝 Support

For issues or questions:
1. Check the troubleshooting section
2. Review model performance in console output
3. Examine the metrics comparison chart
4. Try different model selection metrics (MAE vs MASE)

## 📄 License

This forecasting system is provided as-is for business forecasting purposes.

---
**Built with Streamlit, Statsmodels, and LightGBM**
