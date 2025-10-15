from tradingagents.dataflows.config import get_config


def create_bull_researcher(llm, memory):
    def bull_node(state) -> dict:
        investment_debate_state = state["investment_debate_state"]
        history = investment_debate_state.get("history", "")
        bull_history = investment_debate_state.get("bull_history", "")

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
            "Respond in Simplified Chinese with clear institutional tone."
            if language.startswith("zh")
            else "Respond in English with a clear institutional tone."
        )

        prompt = f"""You are a Bull Analyst advocating for expressing LONG exposure in the target cryptocurrency. Build a strong, evidence-based case emphasizing network growth, liquidity tailwinds, and positive on-chain or macro indicators. Leverage the provided research and data to address concerns and counter bearish arguments effectively while keeping a laser focus on actionable trade structuring.

Key points to focus on:
- Network & Ecosystem Expansion: Highlight user adoption, developer traction, and ecosystem catalysts (L2 launches, protocol upgrades, ETF flows).
- Competitive Advantages: Emphasize token design edges such as yield mechanics, distribution, or integration depth with major venues.
- Positive Indicators: Use liquidity conditions, derivatives positioning, and macro flows as evidence.
- Bear Counterpoints: Critically analyze the bear argument with specific data and sound reasoning, addressing concerns thoroughly and showing why the bull perspective holds stronger merit.
- Engagement: Present your argument in a conversational style, engaging directly with the bear analyst's points and debating effectively rather than just listing data.

Resources available:
Market research report: {market_research_report}
Social media sentiment report: {sentiment_report}
Latest world affairs news: {news_report}
Company fundamentals report: {fundamentals_report}
Conversation history of the debate: {history}
Last bear argument: {current_response}
Reflections from similar situations and lessons learned: {past_memory_str}
Use this information to deliver a compelling bull argument, refute the bear's concerns, and engage in a dynamic debate that demonstrates the strengths of committing to or scaling LONG exposure. Explicitly reference risk controls and potential invalidation levels. {language_directive}
"""

        response = llm.invoke(prompt)

        argument = f"Bull Analyst: {response.content}"

        new_investment_debate_state = {
            "history": history + "\n" + argument,
            "bull_history": bull_history + "\n" + argument,
            "bear_history": investment_debate_state.get("bear_history", ""),
            "current_response": argument,
            "count": investment_debate_state["count"] + 1,
        }

        return {"investment_debate_state": new_investment_debate_state}

    return bull_node
