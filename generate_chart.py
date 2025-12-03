import yfinance as yf
import mplfinance as mpf
import os
import pandas as pd

print("--- Running Script 1: generate_chart.py ---")

# --- Configuration ---
TICKER = 'AAPL'
PERIOD = '120d'
CHART_FILE = os.path.join('charts', 'aapl_chart_color.png')

def setup_directories():
    """Ensures the 'charts' directory exists."""
    if not os.path.exists('charts'):
        os.makedirs('charts')
        print("Created 'charts' directory.")

def get_stock_data(ticker, period):
    """Downloads and prepares stock data."""
    print(f"Fetching {period} of data for {ticker}...")
    data = yf.download(tickers=ticker, period=period, interval='1d')
    
    if data.empty:
        raise ValueError("No data downloaded. Check ticker or internet connection.")
    
    # Flatten MultiIndex columns (e.g., ('Open', 'AAPL') -> 'Open')
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.droplevel(1)
    
    print("Data fetched successfully.")
    return data

def save_chart_image(data, filename):
    """Generates and saves a color-coded candlestick chart."""
    print(f"Generating color-coded chart and saving to {filename}...")
    
    # Define custom colors: Green up, Red down, Black wicks
    mc = mpf.make_marketcolors(
        up='g',          
        down='r',        
        edge='inherit',  
        wick='k',        
        volume='in'
    )
    # Create the custom style
    s = mpf.make_mpf_style(marketcolors=mc)
    
    # Plot and save the figure
    mpf.plot(
        data,
        type='candle',
        style=s,         # Use our custom style
        axisoff=True,    # Turn off all axes for a clean image
        savefig=filename # Save the file
    )
    print(f"--- Chart successfully saved to {filename} ---")

# --- Main execution ---
if __name__ == "__main__":
    try:
        setup_directories()
        stock_data = get_stock_data(TICKER, PERIOD)
        save_chart_image(stock_data, CHART_FILE)
    except Exception as e:
        print(f"\n--- AN ERROR OCCURRED ---")
        print(f"Error details: {e}")