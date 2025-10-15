from tradingagents.dataflows.config import get_config


def create_research_manager(llm, memory):
    def research_manager_node(state) -> dict:
        history = state["investment_debate_state"].get("history", "")
        market_research_report = state["market_report"]
        sentiment_report = state["sentiment_report"]
        news_report = state["news_report"]
        fundamentals_report = state["fundamentals_report"]

        investment_debate_state = state["investment_debate_state"]

        curr_situation = f"{market_research_report}\n\n{sentiment_report}\n\n{news_report}\n\n{fundamentals_report}"
        past_memories = memory.get_memories(curr_situation, n_matches=2)

        past_memory_str = ""
        for i, rec in enumerate(past_memories, 1):
            past_memory_str += rec["recommendation"] + "\n\n"

        config = get_config()
        language = config.get("report_language", "en").lower()
        language_directive = (
            "Respond in Simplified Chinese with structured bullet points."
            if language.startswith("zh")
            else "Respond in English with structured bullet points."
        )

        prompt = f"""As the portfolio manager and debate facilitator, convert the analysts' discussion into a concrete crypto trading playbook. You must choose one of three directions: LONG, SHORT, or FLAT. Hold/FLAT is only acceptable when clearly justified by catalysts or lack thereof.

Summarize the highest conviction data from both sides and translate them into an actionable plan containing:
- Recommendation: Explicitly state LONG/SHORT/FLAT and the conviction level (High/Medium/Low).
- Entry Plan: Price zones or execution triggers (spot, perps, options) with timing (immediate, staged, conditional).
- Risk Controls: Stop-loss or invalidation levels, max loss tolerance, and hedge ideas if applicable.
- Take-Profit Targets: Primary and stretch targets with rationale (liquidity zones, fib levels, funding normalization, etc.).
- Position Sizing: Suggested notional or percentage of capital, factoring volatility and liquidity.
- Catalyst Timeline: Upcoming events that could accelerate or negate the thesis (macro prints, unlocks, governance votes).

Integrate the reflections from similar past trades to avoid repeating mistakes. Present the output as a concise narrative followed by a Markdown table capturing the fields above so downstream agents can parse it easily. {language_directive}

Here are your past reflections on mistakes:
\"{past_memory_str}\"

Here is the debate:
Debate History:
{history}"""
        response = llm.invoke(prompt)

        new_investment_debate_state = {
            "judge_decision": response.content,
            "history": investment_debate_state.get("history", ""),
            "bear_history": investment_debate_state.get("bear_history", ""),
            "bull_history": investment_debate_state.get("bull_history", ""),
            "current_response": response.content,
            "count": investment_debate_state["count"],
        }

        return {
            "investment_debate_state": new_investment_debate_state,
            "investment_plan": response.content,
        }

    return research_manager_node
