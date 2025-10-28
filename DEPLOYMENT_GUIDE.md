# 📦 Deployment Guide - Enhanced Forecasting System

## 🚀 Quick Start (3 Minutes)

### Step 1: Download All Files
Download these 11 files to a single folder:
- `app.py` - Main application
- `config.py` - Configuration
- `data_processing.py` - Data handling
- `metrics.py` - Metrics calculations
- `models.py` - Forecasting models
- `forecasting.py` - Orchestration
- `visualization.py` - Charts
- `requirements.txt` - Dependencies
- `run.py` - Launcher
- `test_models.py` - Testing utility
- `sample_data.csv` - Sample data

### Step 2: Install Dependencies
Open terminal/command prompt in the folder and run:
```bash
pip install -r requirements.txt
```

### Step 3: Launch Application
Option A - Using launcher:
```bash
python run.py
```

Option B - Direct Streamlit:
```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

## 🧪 Testing Your Setup

### Test with Sample Data
1. Launch the application
2. Upload `sample_data.csv` using the sidebar
3. Select "SKU_G1.01" from the dropdown
4. Click "Run Forecast"
5. You should see forecast results with charts

### Test Models Independently
Run the test script to verify all models work:
```bash
python test_models.py
```

Or test with your own data:
```bash
python test_models.py your_data.csv
```

## 🔧 Configuration Adjustments

### For Your Specific Case (Small Dataset with Straight-Line LightGBM)

Edit `config.py` and adjust these parameters:

```python
# Line 89 - Increase smoothing for less jumpy predictions
PREDICTION_SMOOTHING_FACTOR = 0.5  # (was 0.3)

# Line 45 - Adjust for small datasets
DEFAULT_TRAIN_RATIO = 0.85  # (was 0.8)

# Lines 52-85 - Optimize LightGBM for small data
LIGHTGBM_CONFIGS = [
    {
        'name': 'LightGBM_Conservative',  # Move this to first
        'params': {
            'n_estimators': 200,
            'max_depth': 2,  # Very shallow for small data
            'learning_rate': 0.01,  # Slower learning
            # ... rest of params
        }
    },
    # ... other configs
]
```

## 📊 Debugging Common Issues

### Issue: "No module named 'lightgbm'"
**Solution:**
```bash
pip install lightgbm
# On Mac, might need:
brew install libomp
pip install lightgbm
```

### Issue: Straight-line forecasts from LightGBM
**Solution:**
1. Use MASE metric instead of MAE (select in sidebar)
2. Enable "Use Ensemble Forecasting" in Advanced Options
3. The `LightGBM_Hybrid_MA` should automatically avoid straight lines

### Issue: MASE shows "N/A" or infinity
**Cause:** Training data has no variation (all same values)
**Solution:** Use MAE metric instead

### Issue: Low accuracy across all models
**Solutions:**
1. Check data quality - remove outliers
2. Adjust seasonality parameter to match your data pattern
3. Increase training ratio to 0.85-0.9
4. Use ensemble of top 3 models

## 🎯 Recommended Settings for Your Data

Based on your results (22 training points, EWMA_12 best):

### Sidebar Settings:
- **Model Selection**: MASE
- **Item Grouping**: Enable if you have SKU variants
- **Grouping Pattern**: "Group ID (SKU_G1.01 → SKU_G1)"
- **Time Frequency**: Monthly
- **Seasonality**: 12
- **Forecast Horizon**: 6
- **Training Ratio**: 0.85

### Advanced Options:
- ✅ Use Ensemble Forecasting
- Number of models: 3
- ❌ Show Time Series Decomposition (not enough data)

## 📈 Expected Performance

With these settings on your data:
1. **EWMA_12** - MAE ~700, Accuracy ~88%
2. **LightGBM_Hybrid_MA** - MAE ~850, Accuracy ~85%
3. **LightGBM_Conservative** - MAE ~900, Accuracy ~84%

## 🌐 Production Deployment

### Option 1: Local Network
```bash
streamlit run app.py --server.address 0.0.0.0 --server.port 8080
```
Access from other computers: `http://YOUR_IP:8080`

### Option 2: Cloud Deployment (Streamlit Cloud)
1. Push files to GitHub repository
2. Go to share.streamlit.io
3. Connect your GitHub repo
4. Deploy (free tier available)

### Option 3: Docker Container
Create `Dockerfile`:
```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY . /app
RUN pip install -r requirements.txt
EXPOSE 8501
CMD ["streamlit", "run", "app.py"]
```

Build and run:
```bash
docker build -t forecasting-app .
docker run -p 8501:8501 forecasting-app
```

## 💾 Data Persistence

To keep forecast history between sessions:

1. Create a `data` folder in your app directory
2. Modify `app.py` line ~15, add:
```python
import pickle
import os

def save_state():
    with open('data/session_state.pkl', 'wb') as f:
        pickle.dump(st.session_state.past_forecasts, f)

def load_state():
    if os.path.exists('data/session_state.pkl'):
        with open('data/session_state.pkl', 'rb') as f:
            st.session_state.past_forecasts = pickle.load(f)
```

## 📞 Support Checklist

If forecasts aren't working as expected:

1. ✅ Check console output (terminal) for detailed model comparison
2. ✅ Verify data has no missing values
3. ✅ Ensure dates are in correct format
4. ✅ Try different model selection metrics (MAE vs MASE)
5. ✅ Test with sample_data.csv first
6. ✅ Run test_models.py to verify installation
7. ✅ Enable ensemble forecasting for stability
8. ✅ Check that training data has at least 10 points

## 🎉 Success Indicators

You'll know the system is working when:
- ✅ Multiple models appear in the comparison chart
- ✅ MASE values show < 1.0 for good models
- ✅ LightGBM variants produce different results
- ✅ Forecasts show realistic variation (not straight lines)
- ✅ Console shows detailed performance comparison
- ✅ Export buttons generate valid CSV files

## 📋 Final Checklist

Before presenting to client:
- [ ] Test with actual client data
- [ ] Verify no straight-line predictions
- [ ] Confirm accuracy > 80% for top model
- [ ] Enable ensemble for final forecasts
- [ ] Export results as CSV
- [ ] Generate forecast report
- [ ] Save forecast history
- [ ] Test manual forecast adjustments

---
**Ready to forecast! 🚀**
