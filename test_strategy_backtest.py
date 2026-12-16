import unittest
import numpy as np
import pandas as pd

from strategy_backtest import run_breakout_pullback_backtest


class StrategyBacktestTests(unittest.TestCase):
    def make_data(self):
        dates = pd.bdate_range("2021-01-01", periods=900)
        symbols = ["AAA", "BBB"]
        blocks = {}
        for j, sym in enumerate(symbols):
            # Deterministic rising series with periodic pullbacks and breakout volume.
            t = np.arange(len(dates), dtype=float)
            close = 20 + j*8 + 0.035*t + 0.8*np.sin(t/13) + 0.25*np.sin(t/3)
            open_ = close * (1 + 0.001*np.sin(t/5))
            high = np.maximum(open_, close) * 1.012
            low = np.minimum(open_, close) * 0.988
            volume = np.full(len(dates), 900000.0)
            volume[(np.arange(len(dates)) % 23) == 0] *= 1.8
            blocks[sym] = pd.DataFrame({
                "Open": open_, "High": high, "Low": low,
                "Close": close, "Volume": volume
            }, index=dates)
        raw = pd.concat(blocks, axis=1)
        spy = pd.Series(400 + np.arange(len(dates))*0.18, index=dates, name="Close")
        return raw, spy, symbols

    def test_full_coverage_and_metrics(self):
        raw, spy, symbols = self.make_data()
        result = run_breakout_pullback_backtest(raw, spy, symbols)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["dataSymbolsCount"], result["universeSize"])
        self.assertIn("maxDrawdownPct", result)
        self.assertIn("tradeCount", result)
        self.assertEqual(result["targetR"], 4)

    def test_missing_symbol_fails_closed(self):
        raw, spy, symbols = self.make_data()
        raw = raw.drop(columns="BBB", level=0)
        with self.assertRaisesRegex(ValueError, "Full coverage required"):
            run_breakout_pullback_backtest(raw, spy, symbols)


if __name__ == "__main__":
    unittest.main()
