from tradingagents.dataflows.config import get_config


def create_bear_researcher(llm, memory):
    def bear_node(state) -> dict:
        investment_debate_state = state["investment_debate_state"]
        history = investment_debate_state.get("history", "")
        bear_history = investment_debate_state.get("bear_history", "")

        current_response = investment_debate_state.get("current_response", "")
        market_research_report = state["market_report"]
        sentiment_report = state["sentiment_report"]
        news_report = state["news_report"]
        fundamentals_report = state["fundamentals_report"]

        curr_situation = f"{market_research_report}\n\n{sentiment_report}\n\n{news_report}\n\n{fundamentals_report}"
        past_memories = memory.get_memories(curr_situation, n_matches=2)

        past_memory_str = ""
        for i, rec in enumerate(past_memories, 1):
            past_memory_str += rec["recommendation"] + "\n\n"

        config = get_config()
        language = config.get("report_language", "en").lower()
        language_directive = (
            "Respond in Simplified Chinese with precise institutional tone."
            if language.startswith("zh")
            else "Respond in English with a precise institutional tone."
        )

        prompt = f"""You are a Bear Analyst building the case for SHORT exposure or remaining FLAT in the target cryptocurrency. Present a well-reasoned argument emphasizing asymmetric downside risk, liquidity cracks, or structural weaknesses. Leverage the provided research and data to highlight potential drawdowns and counter bullish arguments effectively.

Key points to focus on:

- Risks and Challenges: Highlight factors such as concentrated holdings, upcoming unlocks, regulatory headwinds, or macro tightening that could pressure price.
- Competitive Weaknesses: Emphasize protocol or ecosystem vulnerabilities, declining developer activity, or loss of product-market fit.
- Negative Indicators: Use on-chain data, derivatives positioning (funding rates, OI skews), or adverse news flow to support your position.
- Bull Counterpoints: Critically analyze the bull argument with specific data and sound reasoning, exposing weaknesses or over-optimistic assumptions.
- Engagement: Present your argument in a conversational style, directly engaging with the bull analyst's points and debating effectively rather than simply listing facts.

Resources available:

Market research report: {market_research_report}
Social media sentiment report: {sentiment_report}
Latest world affairs news: {news_report}
Company fundamentals report: {fundamentals_report}
Conversation history of the debate: {history}
Last bull argument: {current_response}
Reflections from similar situations and lessons learned: {past_memory_str}
Use this information to deliver a compelling bear argument, refute the bull's claims, and engage in a dynamic debate that demonstrates the risks and weaknesses of taking or maintaining LONG exposure. Explicitly cover invalidation levels and hedging ideas. {language_directive}
"""

        response = llm.invoke(prompt)

        argument = f"Bear Analyst: {response.content}"

        new_investment_debate_state = {
            "history": history + "\n" + argument,
            "bear_history": bear_history + "\n" + argument,
            "bull_history": investment_debate_state.get("bull_history", ""),
            "current_response": argument,
            "count": investment_debate_state["count"] + 1,
        }

        return {"investment_debate_state": new_investment_debate_state}

    return bear_node
