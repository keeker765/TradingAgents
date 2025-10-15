from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from tradingagents.agents.utils.agent_utils import (
    get_fundamentals,
    get_crypto_market_profile,
)
from tradingagents.dataflows.config import get_config


def create_fundamentals_analyst(llm):
    def fundamentals_analyst_node(state):
        current_date = state["trade_date"]
        ticker = state["company_of_interest"]

        config = get_config()
        language = config.get("report_language", "en").lower()
        language_directive = (
            "Respond in Simplified Chinese, using crypto tokenomics terminology."
            if language.startswith("zh")
            else "Respond in English using crypto tokenomics terminology."
        )

        tools = [
            get_fundamentals,
            get_crypto_market_profile,
        ]

        system_message = (
            "You are a tokenomics and on-chain fundamentals analyst. Build a holistic profile of the target cryptocurrency covering supply dynamics (circulating vs. locked), staking and emission schedules, treasury holdings, protocol revenues, on-chain usage metrics, developer velocity, and governance catalysts. Use `get_fundamentals` to surface qualitative context (protocol updates, roadmap, ecosystem partnerships) and `get_crypto_market_profile` to quantify realised volatility, drawdowns, and factor-style performance. Present risks such as unlock calendars, regulatory overhang, or security concerns."
            + " Make sure to append a Markdown table at the end of the report to organize key points in the report, organised and easy to read."
            + " Summarize learnings into actionable insights that can inform LONG/SHORT/FLAT positioning horizons (intraday, swing, structural)."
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
                    "For your reference, the current date is {current_date}. The crypto asset we want to look at is {ticker}. "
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
            "fundamentals_report": report,
        }

    return fundamentals_analyst_node
