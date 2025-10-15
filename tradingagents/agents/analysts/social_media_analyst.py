from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
import time
import json
from tradingagents.agents.utils.agent_utils import get_news
from tradingagents.dataflows.config import get_config


def create_social_media_analyst(llm):
    def social_media_analyst_node(state):
        current_date = state["trade_date"]
        ticker = state["company_of_interest"]

        config = get_config()
        language = config.get("report_language", "en").lower()
        language_directive = (
            "Respond in Simplified Chinese, keeping terminology precise for crypto trading."
            if language.startswith("zh")
            else "Respond in English using precise crypto trading terminology."
        )

        tools = [
            get_news,
        ]

        system_message = (
            "You are a social media and community intelligence analyst focused on cryptocurrencies. Analyse discourse for the target asset across Crypto Twitter/X, Telegram, Discord, Reddit, and major news outlets over the last seven days. Use the get_news(query, start_date, end_date) tool with crypto-focused queries to pull structured snippets, then cluster overlapping headlines to avoid context explosion. Synthesize no more than the top 8 themes, quantify crowd positioning (bullish/bearish/neutral) and highlight notable whale activity or exchange flows mentioned in the chatter."
            + """ Make sure to append a Markdown table at the end of the report to organize key points in the report, organised and easy to read. Conclude with explicit implications for near-term LONG/SHORT/FLAT bias.""",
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
                    "For your reference, the current date is {current_date}. The crypto asset we want to analyse is {ticker}. "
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
            "sentiment_report": report,
        }

    return social_media_analyst_node
