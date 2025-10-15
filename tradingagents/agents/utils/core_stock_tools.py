from langchain_core.tools import tool
from typing import Annotated
from tradingagents.dataflows.interface import route_to_vendor


@tool
def get_stock_data(
    symbol: Annotated[str, "ticker symbol of the company"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    end_date: Annotated[str, "End date in yyyy-mm-dd format"],
) -> str:
    """
    Retrieve OHLCV market data for a given symbol (supports crypto pairs).
    Uses the configured core_stock_apis vendor.
    Args:
        symbol (str): Asset symbol, e.g. BTC-USD, ETH-USD
        start_date (str): Start date in yyyy-mm-dd format
        end_date (str): End date in yyyy-mm-dd format
    Returns:
        str: A formatted dataframe containing the price data for the specified symbol.
    """
    return route_to_vendor("get_stock_data", symbol, start_date, end_date)
