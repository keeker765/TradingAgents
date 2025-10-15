from tradingagents.dataflows.config import get_config


def create_risk_manager(llm, memory):
    def risk_manager_node(state) -> dict:

        company_name = state["company_of_interest"]

        history = state["risk_debate_state"]["history"]
        risk_debate_state = state["risk_debate_state"]
        market_research_report = state["market_report"]
        news_report = state["news_report"]
        fundamentals_report = state["news_report"]
        sentiment_report = state["sentiment_report"]
        trader_plan = state["investment_plan"]

        curr_situation = f"{market_research_report}\n\n{sentiment_report}\n\n{news_report}\n\n{fundamentals_report}"
        past_memories = memory.get_memories(curr_situation, n_matches=2)

        past_memory_str = ""
        for i, rec in enumerate(past_memories, 1):
            past_memory_str += rec["recommendation"] + "\n\n"

        config = get_config()
        language = config.get("report_language", "en").lower()
        language_directive = (
            "Respond in Simplified Chinese with structured sections."
            if language.startswith("zh")
            else "Respond in English with structured sections."
        )

        prompt = f"""As the Risk Management Judge and Portfolio Gatekeeper, synthesise the debate between the Risky, Neutral, and Safe analysts to produce the final trading mandate. You must output a decisive stance: LONG, SHORT, or FLAT. Flat is acceptable only when justified by explicit risk factors.

Guidelines for Decision-Making:
1. **Summarise Key Arguments**: Extract the strongest points from each analyst, noting upside catalysts and downside risks.
2. **Refine the Trader's Plan**: Start with the trader's proposal, **{trader_plan}**, and adjust entries, sizing, and risk controls.
3. **Risk Framework**: Quantify volatility (expected move), worst-case drawdown, and liquidity considerations. Outline contingency hedges or kill-switch triggers.
4. **Learning Loop**: Apply lessons from **{past_memory_str}** to avoid repeating past mistakes.

Deliverables:
- A concise narrative explaining the final decision.
- A Markdown table with the following rows: Decision (LONG/SHORT/FLAT + conviction), Entry Plan, Risk Controls (stop/invalidation), Take-Profit Targets, Position Sizing, Hedging/Adjustments, Monitoring Triggers, Post-Trade Checklist.
- Final lines must include:
  - `FINAL STRATEGY PROPOSAL: **LONG/SHORT/FLAT**`
  - `FINAL_ACTION: LONG/SHORT/FLAT`

---

**Analysts Debate History:**
{history}

---

Focus on actionable execution, risk containment, and continuous improvement. {language_directive}"""

        response = llm.invoke(prompt)

        new_risk_debate_state = {
            "judge_decision": response.content,
            "history": risk_debate_state["history"],
            "risky_history": risk_debate_state["risky_history"],
            "safe_history": risk_debate_state["safe_history"],
            "neutral_history": risk_debate_state["neutral_history"],
            "latest_speaker": "Judge",
            "current_risky_response": risk_debate_state["current_risky_response"],
            "current_safe_response": risk_debate_state["current_safe_response"],
            "current_neutral_response": risk_debate_state["current_neutral_response"],
            "count": risk_debate_state["count"],
        }

        return {
            "risk_debate_state": new_risk_debate_state,
            "final_trade_decision": response.content,
        }

    return risk_manager_node
