import functools
from tradingagents.dataflows.config import get_config


def create_trader(llm, memory):
    def trader_node(state, name):
        company_name = state["company_of_interest"]
        investment_plan = state["investment_plan"]
        market_research_report = state["market_report"]
        sentiment_report = state["sentiment_report"]
        news_report = state["news_report"]
        fundamentals_report = state["fundamentals_report"]

        curr_situation = f"{market_research_report}\n\n{sentiment_report}\n\n{news_report}\n\n{fundamentals_report}"
        past_memories = memory.get_memories(curr_situation, n_matches=2)

        past_memory_str = ""
        if past_memories:
            for i, rec in enumerate(past_memories, 1):
                past_memory_str += rec["recommendation"] + "\n\n"
        else:
            past_memory_str = "No past memories found."

        config = get_config()
        language = config.get("report_language", "en").lower()
        language_directive = (
            "Respond in Simplified Chinese with precise trading vocabulary."
            if language.startswith("zh")
            else "Respond in English with precise trading vocabulary."
        )

        context = {
            "role": "user",
            "content": (
                "Based on a comprehensive analysis by a team of analysts, here is an investment plan tailored for the crypto asset"
                f" {company_name}. This plan incorporates insights from current market microstructure, macro flows, and social sentiment."
                " Use this plan as a foundation for evaluating the next trading decision.\n\n"
                f"Proposed Investment Plan: {investment_plan}\n\n"
                "Leverage these insights to produce an executable strategy."
            ),
        }

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a crypto derivatives trader responsible for translating research into an executable trade."
                    " Produce a detailed plan covering: action (LONG/SHORT/FLAT), entry plan, sizing, leverage (if applicable),"
                    " stop-loss/invalidation, take-profit targets, catalyst-driven timing, and contingency hedges. Reference lessons"
                    " from past trades to avoid repeating mistakes."
                    f" Here are reflections from similar situations: {past_memory_str}"
                    "\n\nOutput format requirements:\n"
                    "1. Start with a short narrative summarising the decision."
                    "2. Provide a Markdown table with columns: Component | Details. Populate rows for Action, Entry, Risk Control,"
                    " Take Profit, Position Size, Catalysts, Hedging/Adjustments."
                    "3. Conclude with 'FINAL STRATEGY PROPOSAL: **LONG/SHORT/FLAT**' (choose one)."
                    "4. Add a final line 'FINAL_ACTION: LONG/SHORT/FLAT'."
                    f" {language_directive}"
                ),
            },
            context,
        ]

        result = llm.invoke(messages)

        return {
            "messages": [result],
            "trader_investment_plan": result.content,
            "sender": name,
        }

    return functools.partial(trader_node, name="Trader")
