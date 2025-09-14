import pandas as pd
import numpy as np
import joblib
import MetaTrader5 as mt5
import talib
from datetime import datetime, timedelta
import time
import os

# --- Configuration for Live Trading Bot ---
BOT_CONFIG = {
    # --- MT5 Connection & Account ---
    "mt5_path": "C:\\Program Files\\MetaTrader 5\\terminal64.exe", # ‼️ CHANGE TO YOUR MT5 PATH
    "symbol": "GBPUSD",
    "lot_size": 0.01,

    # --- Core Strategy Parameters ---
    "stop_loss_pips": 7,
    "take_profit_pips": 15,
    "signal_threshold": 0.60,
    # ‼️ NEW: Dominance Filter to ensure high conviction
    "dominance_threshold": 0.20, # 20% difference required between buy/sell probability
    "magic_number": 12345,

    # --- File Paths for SIMPLIFIED models ---
    "buy_model_path": "forex_lgbm_buy_model_m5_simple.pkl",
    "sell_model_path": "forex_lgbm_sell_model_m5_simple.pkl",
    "buy_scaler_path": "forex_scaler_buy_m5_simple.pkl",
    "sell_scaler_path": "forex_scaler_sell_m5_simple.pkl",
    
    # --- ENHANCED Logging Configuration ---
    "trade_log_path": "live_trades_log.csv", # For executed trades
    "operational_log_path": "live_operational_log.csv", # For all signals and features

    # --- Operational Parameters ---
    "warmup_bars": 200,
    "check_interval_seconds": 60
}

class LiveTradingBot:
    """
    A professional-grade live trading bot that uses a simplified, robust AI model,
    maintains detailed logs, and uses a dominance filter for trade entries.
    This version allows multiple concurrent trades.
    """
    def __init__(self, config):
        self.config = config
        self.buy_model = None
        self.sell_model = None
        self.buy_scaler = None
        self.sell_scaler = None
        self.feature_columns = []
        self.point = 0.00001

    def initialize(self):
        """Connect to MT5 and load all necessary components."""
        print("--- 🤖 Initializing Professional Live Trading Bot ---")
        if not mt5.initialize(path=self.config["mt5_path"]):
            print(f"🚨 FATAL: MT5 initialize() failed, code = {mt5.last_error()}"); return False
        print("✅ SUCCESS: MT5 initialized.")

        try:
            self.buy_model = joblib.load(self.config["buy_model_path"])
            self.sell_model = joblib.load(self.config["sell_model_path"])
            self.buy_scaler = joblib.load(self.config["buy_scaler_path"])
            self.sell_scaler = joblib.load(self.config["sell_scaler_path"])
            self.feature_columns = self.buy_model.feature_name_
            print("✅ SUCCESS: Simplified models and scalers loaded.")
        except FileNotFoundError as e:
            print(f"🚨 FATAL: Could not load a model/scaler file. {e}"); return False

        symbol_info = mt5.symbol_info(self.config["symbol"])
        if symbol_info is None:
            print(f"🚨 FATAL: Symbol {self.config['symbol']} not found."); return False
        self.point = symbol_info.point
        print(f"✅ SUCCESS: Symbol details retrieved. Point size: {self.point}")
        
        self._setup_log_files()
        return True

    def _setup_log_files(self):
        """Creates both the trade and operational log files with headers if they don't exist."""
        # Trade Log
        if not os.path.exists(self.config['trade_log_path']):
            headers = "ticket,entry_time,type,entry_price,sl_price,tp_price,commission,exit_time,exit_price,exit_reason,pnl\n"
            with open(self.config['trade_log_path'], 'w') as f:
                f.write(headers)
            print(f"✅ SUCCESS: Trade log file created at '{self.config['trade_log_path']}'")
        
        # Operational Log
        if not os.path.exists(self.config['operational_log_path']):
            feature_headers = ",".join(self.feature_columns)
            headers = f"timestamp,buy_probability,sell_probability,{feature_headers}\n"
            with open(self.config['operational_log_path'], 'w') as f:
                f.write(headers)
            print(f"✅ SUCCESS: Operational log file created at '{self.config['operational_log_path']}'")

    def _get_data(self):
        def fetch(tf, num_bars):
            rates = mt5.copy_rates_from_pos(self.config['symbol'], tf, 0, num_bars)
            if rates is None or len(rates) == 0: return pd.DataFrame()
            df = pd.DataFrame(rates); df['time'] = pd.to_datetime(df['time'], unit='s'); df.set_index('time', inplace=True)
            return df
        df_m5 = fetch(mt5.TIMEFRAME_M5, self.config['warmup_bars'])
        df_m15 = fetch(mt5.TIMEFRAME_M15, self.config['warmup_bars'])
        df_h1 = fetch(mt5.TIMEFRAME_H1, self.config['warmup_bars'])
        if df_m5.empty or df_m15.empty or df_h1.empty:
            print("⚠️ WARNING: Could not fetch sufficient data."); return None
        return df_m5, df_m15, df_h1

    def _engineer_features(self, df_m5, df_m15, df_h1):
        df = df_m5.copy()
        df['hour_of_day'] = df.index.hour
        df['RSI'] = talib.RSI(df['close'], timeperiod=14); df['MACD'], _, _ = talib.MACD(df['close'], 12, 26, 9)
        upper, _, lower = talib.BBANDS(df['close'], timeperiod=20); df['BB_Width'] = (upper - lower) / df['close']
        df['ATR'] = talib.ATR(df['high'], df['low'], df['close'], 14); df['ADX'] = talib.ADX(df['high'], df['low'], df['close'], 14)
        df['STOCHk'], _ = talib.STOCH(df['high'], df['low'], df['close'], 14, 3, 0, 3, 0)
        df['open_close_diff'] = df['open'] - df['close']; df['close_rolling_mean_20'] = df['close'].rolling(window=20).mean()
        df['close_lag1'] = df['close'].shift(1); df['tick_volume_lag1'] = df['tick_volume'].shift(1)
        df['RSI_MACD_Interaction'] = df['RSI'] * df['MACD']
        def create_mtf_features(main_df, tf_df, suffix):
            tf_indicators = pd.DataFrame(index=tf_df.index)
            tf_indicators['RSI'] = talib.RSI(tf_df['close'], 14); tf_indicators['ATR'] = talib.ATR(tf_df['high'], df['low'], df['close'], 14)
            tf_indicators = tf_indicators.add_suffix(f'_{suffix}')
            merged = pd.merge_asof(main_df, tf_indicators, left_index=True, right_index=True)
            tf_reindexed = tf_df.reindex(main_df.index, method='ffill')
            merged[f'close_vs_TF_close_{suffix}'] = main_df['close'] - tf_reindexed['close']
            return merged
        df = create_mtf_features(df, df_m15, "15min"); df = create_mtf_features(df, df_h1, "1H")
        df.dropna(inplace=True)
        return df

    def _check_for_signal(self):
        """
        Gets data, creates features, generates a signal, and applies filters.
        """
        df_m5, df_m15, df_h1 = self._get_data()
        if df_m5 is None: return None, None, None
        df_features = self._engineer_features(df_m5, df_m15, df_h1)
        if df_features.empty: return None, None, None
        last_bar = df_features.iloc[-1:]
        if not set(self.feature_columns).issubset(df_features.columns):
            print("🚨 ERROR: Feature mismatch."); return None, None, None
            
        features_for_model = last_bar[self.feature_columns]
        
        buy_features_np = self.buy_scaler.transform(features_for_model)
        sell_features_np = self.sell_scaler.transform(features_for_model)
        buy_features_df = pd.DataFrame(buy_features_np, index=features_for_model.index, columns=self.feature_columns)
        sell_features_df = pd.DataFrame(sell_features_np, index=features_for_model.index, columns=self.feature_columns)

        buy_prob = self.buy_model.predict_proba(buy_features_df)[0][1]
        sell_prob = self.sell_model.predict_proba(sell_features_df)[0][1]
        current_price = last_bar['close'].iloc[0]
        
        self._log_operation(last_bar.index[0], buy_prob, sell_prob, features_for_model.iloc[0])
        
        print(f"Signal Check @ {last_bar.index[0]}: Close={current_price:.5f} | Buy Prob={buy_prob:.2%} | Sell Prob={sell_prob:.2%}", end='\r')
        
        # --- Dominance Filter Logic ---
        signal_type = None
        if buy_prob > self.config['signal_threshold'] and (buy_prob - sell_prob) > self.config['dominance_threshold']:
            signal_type = "BUY"
        elif sell_prob > self.config['signal_threshold'] and (sell_prob - buy_prob) > self.config['dominance_threshold']:
            signal_type = "SELL"

        if signal_type:
            return signal_type, current_price, last_bar.index[0]
            
        return None, None, None

    def _log_operation(self, timestamp, buy_prob, sell_prob, features):
        """Appends the latest operational data to the operational log file."""
        try:
            feature_values = ",".join(map(str, features.values))
            log_entry = f"{timestamp},{buy_prob},{sell_prob},{feature_values}\n"
            with open(self.config['operational_log_path'], 'a') as f:
                f.write(log_entry)
        except Exception as e:
            print(f"\n🚨 Error writing to operational log: {e}")

    def _execute_trade(self, signal, price):
        """Places a trade and logs the entry to the CSV file."""
        trade_type = mt5.ORDER_TYPE_BUY if signal == "BUY" else mt5.ORDER_TYPE_SELL
        sl = price - self.config['stop_loss_pips'] * 10 * self.point if signal == "BUY" else price + self.config['stop_loss_pips'] * 10 * self.point
        tp = price + self.config['take_profit_pips'] * 10 * self.point if signal == "BUY" else price - self.config['take_profit_pips'] * 10 * self.point
        
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": self.config["symbol"],
            "volume": self.config["lot_size"],
            "type": trade_type,
            "price": price,
            "sl": sl,
            "tp": tp,
            "magic": self.config["magic_number"],
            "comment": "Simple AI Bot v2.3",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_FOK,
        }
        
        result = mt5.order_send(request)
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            print(f"\n🚨 ORDER SEND FAILED: retcode={result.retcode}, comment={result.comment}")
        else:
            print(f"\n✅ TRADE EXECUTED: {signal} @ {price:.5f} | Ticket: {result.order}")
            log_entry = f"{result.order},{datetime.now()},{signal},{result.price},{sl},{tp},0.0,,,,,\n"
            with open(self.config['trade_log_path'], 'a') as f:
                f.write(log_entry)

    def _monitor_closed_trades(self):
        """Checks history for closed trades and updates the log file."""
        try:
            log_df = pd.read_csv(self.config['trade_log_path'])
            open_trades_in_log = log_df[log_df['exit_time'].isnull()]
            if open_trades_in_log.empty: return

            history_deals = mt5.history_deals_get(datetime.now() - timedelta(days=7), datetime.now())
            if history_deals is None or len(history_deals) == 0: return
            
            history_df = pd.DataFrame(list(history_deals), columns=history_deals[0]._asdict().keys())
            closed_positions = history_df[history_df['magic'] == self.config['magic_number']]

            for index, trade in open_trades_in_log.iterrows():
                position_id = trade['ticket']
                position_deals = closed_positions[closed_positions['position_id'] == position_id]
                
                if not position_deals.empty and np.isclose(position_deals['volume'].sum(), 0):
                    last_deal = position_deals.sort_values(by='time').iloc[-1]
                    
                    log_df.loc[index, 'exit_time'] = pd.to_datetime(last_deal['time'], unit='s')
                    log_df.loc[index, 'exit_price'] = last_deal['price']
                    
                    total_profit = position_deals['profit'].sum()
                    total_commission = position_deals['commission'].sum()
                    log_df.loc[index, 'pnl'] = total_profit
                    log_df.loc[index, 'commission'] = total_commission
                    
                    reason = "Closed"
                    if any('sl' in str(d['comment']).lower() for d in position_deals.to_dict('records')): reason = "Stop Loss"
                    elif any('tp' in str(d['comment']).lower() for d in position_deals.to_dict('records')): reason = "Take Profit"
                    log_df.loc[index, 'exit_reason'] = reason

                    print(f"\n📝 TRADE CLOSED & LOGGED: Ticket {position_id} | Reason: {reason} | PnL: ${total_profit:.2f} | Commission: ${total_commission:.2f}")

            log_df.to_csv(self.config['trade_log_path'], index=False)

        except Exception as e:
            print(f"\n🚨 Error during trade monitoring: {e}")

    def run(self):
        """The main loop of the trading bot."""
        print(f"\n🚀 Bot is now live for {self.config['symbol']}.")
        last_signal_bar_time = None
        
        while True:
            try:
                self._monitor_closed_trades()
                
                signal, price, bar_time = self._check_for_signal()
                
                # Only act on a new bar to prevent opening multiple trades on the same bar tick
                if bar_time and bar_time != last_signal_bar_time:
                    if signal:
                        print(f"\n🔥 New Signal Detected: {signal} on bar {bar_time}")
                        self._execute_trade(signal, price)
                        # Record the bar time we just acted on to prevent immediate re-entry
                        last_signal_bar_time = bar_time
                
                positions = mt5.positions_get(symbol=self.config['symbol'])
                my_positions = [p for p in positions if p.magic == self.config['magic_number']]
                if my_positions:
                    print(f"Position(s) open ({len(my_positions)}). Monitoring...", end='\r')


                time.sleep(self.config['check_interval_seconds'])
                
            except KeyboardInterrupt:
                print("\n-- 🛑 User interrupted. Shutting down. --"); break
            except Exception as e:
                print(f"\n🚨 An error occurred in the main loop: {e}"); time.sleep(30)
                
        mt5.shutdown()
        print("--- Bot has been shut down. ---")


if __name__ == '__main__':
    bot = LiveTradingBot(BOT_CONFIG)
    if bot.initialize():
        bot.run()
