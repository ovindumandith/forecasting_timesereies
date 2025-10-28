#!/usr/bin/env python
"""
Simple launcher script for the Enhanced Time Series Forecasting System
Run with: python run.py
"""

import subprocess
import sys
import os

def check_dependencies():
    """Check if required packages are installed"""
    required_packages = [
        'streamlit',
        'pandas',
        'numpy',
        'plotly',
        'statsmodels',
        'sklearn',
        'lightgbm'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("⚠️  Missing required packages:")
        for package in missing_packages:
            print(f"   - {package}")
        print("\n📦 Please install missing packages with:")
        print("   pip install -r requirements.txt")
        return False
    
    return True

def main():
    """Launch the Streamlit application"""
    
    print("=" * 60)
    print("🔮 Enhanced Time Series Forecasting System")
    print("=" * 60)
    
    # Check dependencies
    print("\n📋 Checking dependencies...")
    if not check_dependencies():
        sys.exit(1)
    
    print("✅ All dependencies satisfied")
    
    # Launch Streamlit
    print("\n🚀 Launching application...")
    print("   Opening in your default browser...")
    print("   Press Ctrl+C to stop the server\n")
    print("=" * 60)
    
    try:
        # Run streamlit
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", "app.py",
            "--server.port", "8501",
            "--server.address", "localhost"
        ])
    except KeyboardInterrupt:
        print("\n\n👋 Shutting down server...")
        print("   Thank you for using the Forecasting System!")
    except Exception as e:
        print(f"\n❌ Error launching application: {e}")
        print("   Please try running directly with: streamlit run app.py")
        sys.exit(1)

if __name__ == "__main__":
    main()
