import yfinance as yf
import pandas as pd
import os
import matplotlib.pyplot as plt

print("--- Running Script 4: run_backtest_data_only.py (Data-Only Benchmark) ---")

# --- Configuration ---
TICKER = 'AAPL'
PERIOD = '120d'
BACKTEST_PLOT_FILE = os.path.join('charts', 'backtest_results_data_only.png')

# Data-Only Pattern settings
# A Doji is when Open and Close are very close.
# We'll define "close" as a percentage of the day's range.
DOJI_THRESHOLD = 0.05  # Body is 5% or less of the total (High-Low) range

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

def get_data_signals(data):
    """
    Analyzes the raw OHLC data to get a list of signals.
    Returns: A pandas Series of 0s (no signal) and 1s (signal detected).
    """
    print("Analyzing raw OHLC data for Doji patterns...")
    
    # Calculate the size of the body and the total range
    body_size = (data['Close'] - data['Open']).abs()
    total_range = data['High'] - data['Low']
    
    # Avoid division by zero on flat days (range = 0)
    total_range[total_range == 0] = np.nan
    
    # The signal: body is less than 5% of the total range
    is_doji = (body_size / total_range) < DOJI_THRESHOLD
    
    # Convert boolean (True/False) to integer (1/0)
    signals = is_doji.astype(int)
    
    print(f"Generated {signals.sum()} signals from {len(signals)} data rows.")
    return signals

def run_backtest(data, signals):
    """Runs a simple backtest and prints the results."""
    print("Running backtest...")
    
    # --- No alignment needed, as signals are derived from data ---
    data['signal'] = signals
    
    # --- Strategy Logic ---
    data['position'] = data['signal'].shift(1).fillna(0)
    data['b_h_return'] = data['Close'].pct_change() # Buy-and-Hold
    data['strategy_return_calc'] = (data['Close'] - data['Open']) / data['Open']
    data['strategy_return'] = data['strategy_return_calc'] * data['position']

    # --- Calculate Cumulative Returns ---
    data['b_h_cumulative'] = (1 + data['b_h_return']).cumprod() - 1
    data['strategy_cumulative'] = (1 + data['strategy_return']).cumprod() - 1
    
    print("\n--- Backtest Complete ---")
    
    final_bh_return = data['b_h_cumulative'].iloc[-1]
    final_strategy_return = data['strategy_cumulative'].iloc[-1]
    
    print(f"Period: {len(data)} trading days")
    print(f"Buy-and-Hold Return: {final_bh_return * 100:.2f}%")
    print(f"Data-Only Strategy (Doji): {final_strategy_return * 100:.2f}%")
    
    # --- Save the performance graph ---
    print("\nSaving performance graph...")
          
    plt.figure(figsize=(10, 6))
    plt.plot(data.index, data['b_h_cumulative'], label='Buy-and-Hold')
    plt.plot(data.index, data['strategy_cumulative'], label='Data-Only Strategy (Doji)')
    plt.title(f'{TICKER} Data-Only Strategy vs. Buy-and-Hold')
    plt.ylabel('Cumulative Return')
    plt.xlabel('Date')
    plt.legend()
    plt.grid(True)
    plt.savefig(BACKTEST_PLOT_FILE)
    
    print(f"--- Successfully saved '{BACKTEST_PLOT_FILE}' ---")

# --- Main execution ---
if __name__ == "__main__":
    try:
        # Import numpy for calculations, needed in get_data_signals
        import numpy as np
        
        # 1. Get Price Data
        stock_data = get_stock_data(TICKER, PERIOD)
        
        # 2. Get Data Signals
        data_signals = get_data_signals(stock_data)
        
        # 3. Run Backtest
        run_backtest(stock_data, data_signals)
        
    except Exception as e:
        print(f"\n--- AN ERROR OCCURRED ---")
        print(f"Error details: {e}")