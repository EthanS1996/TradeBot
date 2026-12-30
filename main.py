
import os
import logging
from datetime import datetime, timedelta, timezone

import pandas as pd

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import (
    GetAssetsRequest,
    MarketOrderRequest,
    GetOrdersRequest,
)
from alpaca.trading.enums import (
    AssetClass,
    AssetStatus,
    OrderSide,
    TimeInForce,
    QueryOrderStatus,
)

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed


# =====================================================
# TRADEBOT 4.0
# ALPACA AUTOMATED PAPER TRADING
# =====================================================

VERSION = "4.0"

MAX_POSITIONS = 5
MAX_ASSET_WEIGHT = 0.20
MAX_GROSS_EXPOSURE = 0.90
RISK_OFF_EXPOSURE = 0.20

MIN_DOLLAR_VOLUME = 5_000_000
MAX_DAILY_LOSS = 0.04

MOMENTUM_FAST = 63
MOMENTUM_SLOW = 126

FAST_TREND = 50
SLOW_TREND = 200

BATCH_SIZE = 200
MIN_ORDER_VALUE = 50

BENCHMARK = "SPY"

# Paper trading is permanently selected here.
PAPER_TRADING = True


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

log = logging.getLogger("TRADEBOT")


# =====================================================
# CREDENTIALS
# =====================================================

def get_credentials():

    key = os.environ.get("ALPACA_API_KEY")
    secret = os.environ.get("ALPACA_SECRET_KEY")

    if not key or not secret:
        raise RuntimeError(
            "Missing Alpaca API credentials. "
            "Configure GitHub repository secrets."
        )

    return key, secret


# =====================================================
# CONNECT TO ALPACA PAPER ACCOUNT
# =====================================================

def connect():

    key, secret = get_credentials()

    trading = TradingClient(
        key,
        secret,
        paper=True
    )

    data = StockHistoricalDataClient(
        key,
        secret
    )

    account = trading.get_account()

    if account.trading_blocked:
        raise RuntimeError("Alpaca account is trading blocked.")

    if account.status != "ACTIVE":
        raise RuntimeError(
            f"Account is not active: {account.status}"
        )

    log.info("Connected to Alpaca PAPER account")
    log.info("Account equity: $%s", account.equity)

    return trading, data, account


# =====================================================
# DISCOVER ALL AVAILABLE TRADABLE US EQUITIES
# =====================================================

def discover_stocks(client):

    request = GetAssetsRequest(
        status=AssetStatus.ACTIVE,
        asset_class=AssetClass.US_EQUITY
    )

    assets = client.get_all_assets(request)

    symbols = sorted({
        asset.symbol
        for asset in assets
        if asset.tradable
        and asset.status == AssetStatus.ACTIVE
        and asset.symbol
    })

    if BENCHMARK not in symbols:
        symbols.append(BENCHMARK)

    log.info(
        "Discovered %s tradable US equities",
        len(symbols)
    )

    return symbols


# =====================================================
# DOWNLOAD DAILY MARKET DATA IN BATCHES
# =====================================================

def download_market_data(client, symbols):

    end = datetime.now(timezone.utc)
    start = end - timedelta(days=420)

    results = {}

    batches = [
        symbols[i:i + BATCH_SIZE]
        for i in range(0, len(symbols), BATCH_SIZE)
    ]

    for number, batch in enumerate(batches, 1):

        log.info(
            "Downloading batch %s/%s",
            number,
            len(batches)
        )

        request = StockBarsRequest(
            symbol_or_symbols=batch,
            timeframe=TimeFrame.Day,
            start=start,
            end=end,
            feed=DataFeed.IEX
        )

        bars = client.get_stock_bars(request).df

        if bars.empty:
            continue

        bars = bars.reset_index()

        for symbol in batch:

            frame = bars[
                bars["symbol"] == symbol
            ].copy()

            if frame.empty:
                continue

            frame = frame.sort_values("timestamp")

            results[symbol] = frame

    log.info(
        "Received usable market history for %s symbols",
        len(results)
    )

    return results


# =====================================================
# ANALYZE STOCKS
# =====================================================

def analyze_stock(symbol, frame):

    if len(frame) < 210:
        return None

    close = frame["close"].astype(float)
    volume = frame["volume"].astype(float)

    if (close <= 0).any():
        return None

    current = float(close.iloc[-1])

    sma50 = float(close.tail(50).mean())
    sma200 = float(close.tail(200).mean())

    momentum63 = current / float(close.iloc[-64]) - 1
    momentum126 = current / float(close.iloc[-127]) - 1

    returns = close.pct_change().dropna()

    volatility = float(
        returns.tail(20).std() * (252 ** 0.5)
    )

    dollar_volume = float(
        (close * volume).tail(20).mean()
    )

    if volatility <= 0:
        return None

    if dollar_volume < MIN_DOLLAR_VOLUME:
        return None

    if not (
        current > sma50 > sma200
        and momentum63 > 0
        and momentum126 > 0
    ):
        return None

    score = (
        (0.4 * momentum63 + 0.6 * momentum126)
        / volatility
    )

    return {
        "symbol": symbol,
        "price": current,
        "volatility": volatility,
        "score": score,
        "dollar_volume": dollar_volume
    }


# =====================================================
# MARKET REGIME
# =====================================================

def market_regime(market_data):

    spy = market_data.get(BENCHMARK)

    if spy is None or len(spy) < 200:
        raise RuntimeError(
            "Insufficient SPY history. Refusing to trade."
        )

    close = spy["close"].astype(float)

    bullish = (
        float(close.iloc[-1])
        > float(close.tail(200).mean())
    )

    if bullish:
        log.info("Market regime: RISK ON")
        return MAX_GROSS_EXPOSURE

    log.warning("Market regime: RISK OFF")
    return RISK_OFF_EXPOSURE


# =====================================================
# RANK STOCKS
# =====================================================

def select_stocks(market_data):

    candidates = []

    for symbol, frame in market_data.items():

        if symbol == BENCHMARK:
            continue

        try:
            result = analyze_stock(symbol, frame)

            if result:
                candidates.append(result)

        except Exception:
            log.exception("Analysis failed for %s", symbol)

    candidates.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    selected = candidates[:MAX_POSITIONS]

    log.info(
        "Selected %s stocks from %s qualifying candidates",
        len(selected),
        len(candidates)
    )

    for stock in selected:
        log.info(
            "%s | Score %.3f | Price %.2f",
            stock["symbol"],
            stock["score"],
            stock["price"]
        )

    return selected


# =====================================================
# CHECK ACCOUNT DAILY LOSS
# =====================================================

def daily_loss_exceeded(account):

    try:
        equity = float(account.equity)
        previous = float(account.last_equity)

        if previous <= 0:
            return True

        loss = (previous - equity) / previous

        log.info("Account daily loss: %.2f%%", loss * 100)

        return loss >= MAX_DAILY_LOSS

    except (TypeError, ValueError):
        raise RuntimeError(
            "Could not verify daily account loss. "
            "Trading disabled."
        )


# =====================================================
# CHECK OPEN ORDERS
# =====================================================

def check_open_orders(client):

    request = GetOrdersRequest(
        status=QueryOrderStatus.OPEN
    )

    orders = client.get_orders(filter=request)

    if orders:
        raise RuntimeError(
            "Open orders already exist. "
            "Skipping this run to prevent duplicate orders."
        )


# =====================================================
# EXECUTE PORTFOLIO REBALANCE
# =====================================================

def rebalance(client, account, selected, exposure):

    equity = float(account.equity)

    positions = client.get_all_positions()

    current_positions = {
        position.symbol: position
        for position in positions
    }

    if not selected:
        targets = {}
    else:
        weight = min(
            MAX_ASSET_WEIGHT,
            exposure / len(selected)
        )

        targets = {
            stock["symbol"]: stock
            for stock in selected
        }

    # Sell positions that no longer qualify.
    for symbol, position in current_positions.items():

        if symbol not in targets:

            quantity = abs(float(position.qty))

            if quantity <= 0:
                continue

            log.info("Selling unqualified position: %s", symbol)

            order = MarketOrderRequest(
                symbol=symbol,
                qty=round(quantity, 6),
                side=OrderSide.SELL,
                time_in_force=TimeInForce.DAY
            )

            client.submit_order(order_data=order)

    # Do not buy against proceeds from unfilled sell orders.
    if any(s not in targets for s in current_positions):
        log.info(
            "Exit orders submitted. New purchases deferred "
            "until the next run."
        )
        return

    # Adjust selected positions.
    for symbol, stock in targets.items():

        target_value = equity * weight

        position = current_positions.get(symbol)

        current_value = (
            float(position.market_value)
            if position else 0.0
        )

        difference = target_value - current_value

        if abs(difference) < MIN_ORDER_VALUE:
            continue

        if difference > 0:

            log.info(
                "Buying %s: approximately $%.2f",
                symbol,
                difference
            )

            order = MarketOrderRequest(
                symbol=symbol,
                notional=round(difference, 2),
                side=OrderSide.BUY,
                time_in_force=TimeInForce.DAY
            )

        else:

            if not position:
                continue

            price = float(stock["price"])

            quantity = min(
                abs(difference) / price,
                abs(float(position.qty))
            )

            quantity = round(quantity, 6)

            if quantity <= 0:
                continue

            log.info(
                "Reducing %s by %.6f shares",
                symbol,
                quantity
            )

            order = MarketOrderRequest(
                symbol=symbol,
                qty=quantity,
                side=OrderSide.SELL,
                time_in_force=TimeInForce.DAY
            )

        client.submit_order(order_data=order)

    log.info("Portfolio rebalance completed.")


# =====================================================
# MAIN ENGINE
# =====================================================

def main():

    log.info("=" * 50)
    log.info("TRADEBOT %s STARTING", VERSION)
    log.info("PAPER TRADING ONLY")
    log.info("=" * 50)

    trading, data, account = connect()

    check_open_orders(trading)

    if daily_loss_exceeded(account):

        log.critical(
            "DAILY LOSS LIMIT REACHED. "
            "All new trading disabled."
        )

        return

    symbols = discover_stocks(trading)

    market_data = download_market_data(
        data,
        symbols
    )

    if BENCHMARK not in market_data:
        raise RuntimeError("SPY data unavailable.")

    exposure = market_regime(market_data)

    selected = select_stocks(market_data)

    rebalance(
        trading,
        account,
        selected,
        exposure
    )

    log.info("=" * 50)
    log.info("TRADEBOT RUN FINISHED")
    log.info("=" * 50)


if __name__ == "__main__":

    try:
        main()

    except Exception:

        log.exception("TRADEBOT ERROR")

        raise
