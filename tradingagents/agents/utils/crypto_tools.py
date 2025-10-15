from langchain_core.tools import tool
from typing import Annotated

from tradingagents.dataflows.interface import route_to_vendor


@tool
def get_crypto_market_profile(
    symbol: Annotated[str, "Crypto symbol or pair, e.g. BTC-USD"],
    end_date: Annotated[str, "End date in yyyy-mm-dd format"],
    look_back_days: Annotated[int, "Number of days to analyse"],
    interval: Annotated[str, "YFinance interval, e.g. 1h, 4h, 1d"] = "1h",
) -> str:
    """Retrieve an engineered summary of the crypto market structure."""

    return route_to_vendor(
        "get_crypto_market_profile", symbol, end_date, look_back_days, interval
    )
