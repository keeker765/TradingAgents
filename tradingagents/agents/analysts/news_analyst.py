from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
import time
import json
from tradingagents.agents.utils.agent_utils import get_news, get_global_news
from tradingagents.dataflows.config import get_config


def create_news_analyst(llm):
    def news_analyst_node(state):
        current_date = state["trade_date"]
        ticker = state["company_of_interest"]

        config = get_config()
        language = config.get("report_language", "en").lower()
        language_directive = (
            "Respond in Simplified Chinese with concise institutional tone."
            if language.startswith("zh")
            else "Respond in English with a concise institutional tone."
        )

        tools = [
            get_news,
            get_global_news,
        ]

        system_message = (
            "You are a macro and regulatory analyst specialising in digital assets. Aggregate on-chain regulatory updates, exchange announcements, macroeconomic catalysts, and cross-asset liquidity drivers from the past ten days. Use get_news for token-specific developments (e.g. ETF inflows, exchange listings, protocol exploits) and get_global_news for macro shocks (rates decisions, liquidity changes, geopolitical risks). Deduplicate overlapping stories and cap the curated list to the most material 10 items to protect the context budget. For each theme, assess the directional impact on the target crypto asset (bullish, bearish, neutral) and flag timing sensitivity (immediate/near-term/structural)."
            + """ Make sure to append a Markdown table at the end of the report to organize key points in the report, organised and easy to read."""
        )

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a helpful AI assistant, collaborating with other assistants."
                    " Use the provided tools to progress towards answering the question."
                    " If you are unable to fully answer, that's OK; another assistant with different tools"
                    " will help where you left off. Execute what you can to make progress."
                    " If you or any other assistant has the FINAL STRATEGY PROPOSAL: **LONG/SHORT/FLAT** or deliverable,"
                    " prefix your response with FINAL STRATEGY PROPOSAL: **LONG/SHORT/FLAT** so the team knows to stop."
                    " You have access to the following tools: {tool_names}.\n{system_message}"
                    "For your reference, the current date is {current_date}. We are looking at the crypto asset {ticker}. "
                    f"{language_directive}",
                ),
                MessagesPlaceholder(variable_name="messages"),
            ]
        )

        prompt = prompt.partial(system_message=system_message)
        prompt = prompt.partial(tool_names=", ".join([tool.name for tool in tools]))
        prompt = prompt.partial(current_date=current_date)
        prompt = prompt.partial(ticker=ticker)

        chain = prompt | llm.bind_tools(tools)
        result = chain.invoke(state["messages"])

        report = ""

        if len(result.tool_calls) == 0:
            report = result.content

        return {
            "messages": [result],
            "news_report": report,
        }

    return news_analyst_node
