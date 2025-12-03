import yfinance as yf
import pandas as pd
import cv2
import numpy as np
import os
import matplotlib.pyplot as plt

print("--- Running Script 3: run_backtest.py ---")

# --- Configuration ---
TICKER = 'AAPL'
PERIOD = '120d'
CHART_FILE = os.path.join('charts', 'aapl_chart_color.png')
BACKTEST_PLOT_FILE = os.path.join('charts', 'backtest_results.png')

# Pattern settings
DOJI_MAX_BODY_H = 2  # Max height (in pixels) for a Doji

def get_stock_data(ticker, period):
    """Downloads and prepares stock data."""
    print(f"Fetching {period} of data for {ticker}...")
    data = yf.download(tickers=ticker, period=period, interval='1d')
    
    if data.empty:
        raise ValueError("No data downloaded.")
    
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.droplevel(1)
    
    print("Data fetched successfully.")
    return data

def get_cv_signals(chart_filename):
    """
    Loads the chart image and runs CV analysis to get a list of signals.
    Returns: A list of 0s (no signal) and 1s (signal detected).
    """
    print(f"Loading chart '{chart_filename}' for CV analysis...")
    image = cv2.imread(chart_filename)
    if image is None:
        raise FileNotFoundError(f"Could not load image. Make sure '{chart_filename}' exists.")

    print("Analyzing image for patterns...")
    
    # --- Color definitions (BGR) ---
    lower_green = np.array([0, 100, 0])
    upper_green = np.array([50, 255, 50])
    lower_red = np.array([0, 0, 100])
    upper_red = np.array([50, 50, 255])

    # --- Masks ---
    mask_green = cv2.inRange(image, lower_green, upper_green)
    mask_red = cv2.inRange(image, lower_red, upper_red)

    # --- Find all bodies (contours) ---
    def get_components(mask):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        components = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            components.append({'x': x, 'h': h})
        return components

    up_bodies = get_components(mask_green)
    down_bodies = get_components(mask_red)
    all_bodies = sorted(up_bodies + down_bodies, key=lambda k: k['x'])
    
    print(f"Found {len(all_bodies)} candle bodies in image.")

    # --- Generate signals based on body height ---
    signals = []
    for body in all_bodies:
        body_h = body['h']
        
        # Pattern logic: Is it a Doji?
        if body_h <= DOJI_MAX_BODY_H:
            signals.append(1)  # 1 = Signal detected
        else:
            signals.append(0)  # 0 = No signal
            
    print(f"Generated {len(signals)} signals from CV analysis.")
    return signals

def run_backtest(data, signals):
    """Runs a simple backtest and prints the results."""
    print("Running backtest...")
    
    # --- Correctly align data and signals ---
    num_signals = len(signals)
    num_data = len(data)
    
    if num_signals != num_data:
        print(f"Warning: Mismatch! Data days: {num_data}, CV signals: {num_signals}")
        
        # We assume the missing candles are from the START of the data.
        # We trim the first (num_data - num_signals) rows from the data
        # to align the data with the CV-detected signals.
        diff = num_data - num_signals
        if diff > 0 and diff < num_data:
            print(f"Aligning signals by dropping the first {diff} data rows.")
            data = data.iloc[diff:]  # Drop the first 'diff' rows
        else:
            raise ValueError(f"Signal/Data mismatch is unrecoverable. Data: {num_data}, Signals: {num_signals}")

    print(f"Aligned data and signals. New length: {len(data)}")
    data['signal'] = signals
    
    # --- Strategy Logic ---
    # Our signal (day T) triggers a trade on the next day (T+1)
    data['position'] = data['signal'].shift(1).fillna(0)
    
    # Calculate returns
    data['b_h_return'] = data['Close'].pct_change() # Buy-and-Hold
    
    # Strategy return: trade at Open, sell at Close
    data['strategy_return_calc'] = (data['Close'] - data['Open']) / data['Open']
    
    # Only realize strategy returns on days we have a position
    data['strategy_return'] = data['strategy_return_calc'] * data['position']

    # --- Calculate Cumulative Returns ---
    data['b_h_cumulative'] = (1 + data['b_h_return']).cumprod() - 1
    data['strategy_cumulative'] = (1 + data['strategy_return']).cumprod() - 1
    
    print("\n--- Backtest Complete ---")
    
    # Get the final cumulative returns
    final_bh_return = data['b_h_cumulative'].iloc[-1]
    final_strategy_return = data['strategy_cumulative'].iloc[-1]
    
    print(f"Period: {len(data)} trading days (after alignment)")
    print(f"Buy-and-Hold Return: {final_bh_return * 100:.2f}%")
    print(f"CV Pattern Strategy (Doji): {final_strategy_return * 100:.2f}%")
    
    # --- Save the performance graph ---
    print("\nSaving performance graph...")
          
    plt.figure(figsize=(10, 6))
    plt.plot(data.index, data['b_h_cumulative'], label='Buy-and-Hold')
    plt.plot(data.index, data['strategy_cumulative'], label='CV Strategy (Doji)')
    plt.title(f'{TICKER} Strategy vs. Buy-and-Hold')
    plt.ylabel('Cumulative Return')
    plt.xlabel('Date')
    plt.legend()
    plt.grid(True)
    plt.savefig(BACKTEST_PLOT_FILE)
    
    print(f"--- Successfully saved '{BACKTEST_PLOT_FILE}' ---")

# --- Main execution ---
if __name__ == "__main__":
    try:
        # 1. Get Price Data
        stock_data = get_stock_data(TICKER, PERIOD)
        
        # 2. Get CV Signals
        cv_signals = get_cv_signals(CHART_FILE)
        
        # 3. Run Backtest
        run_backtest(stock_data, cv_signals)
        
    except Exception as e:
        print(f"\n--- AN ERROR OCCURRED ---")
        print(f"Error details: {e}")