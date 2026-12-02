"""Free Multi-Backend AI Stock Analyst (Local Ollama, Free Cloud APIs, or Built-in Quant Synthesizer)."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import requests


def detect_ollama_models(base_url: str = "http://localhost:11434") -> List[str]:
    """Return list of installed Ollama model names if local Ollama daemon is reachable."""
    try:
        r = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=1.5)
        r.raise_for_status()
        models = r.json().get("models", [])
        return [str(m.get("name")) for m in models if m.get("name")]
    except Exception:
        return []


def get_available_ai_backends() -> Dict[str, Any]:
    """Discover zero-cost / free-tier LLM options available on the system."""
    ollama_models = detect_ollama_models()
    return {
        "ollama_running": len(ollama_models) > 0,
        "ollama_models": ollama_models,
        "has_gemini_env": bool(os.environ.get("GEMINI_API_KEY")),
        "has_groq_env": bool(os.environ.get("GROQ_API_KEY")),
        "has_openrouter_env": bool(os.environ.get("OPENROUTER_API_KEY")),
    }


def _build_stock_prompt(
    detail: Dict[str, Any],
    trade_plan: Dict[str, Any],
    news_summary: Dict[str, Any],
    ml_summary: Optional[Dict[str, Any]] = None,
    beginner_mode: bool = True,
    user_question: str = "",
) -> str:
    headlines = [
        f"- [{it.get('sentiment_label')}] {it.get('title')} ({it.get('publisher')}, {it.get('age_days')}d ago)"
        for it in (news_summary.get("scored_items") or [])[:6]
    ]
    news_block = "\n".join(headlines) if headlines else "- No major recent headlines fetched."

    ml_block = "Not run yet."
    if ml_summary:
        ml_block = (
            f"{ml_summary.get('horizon')}D Forecast: ₹{ml_summary.get('predicted_price')} "
            f"({ml_summary.get('predicted_return_pct'):+.2f}%), Prob(Up)={ml_summary.get('prob_up_pct')}%, "
            f"OOS Dir Acc={ml_summary.get('dir_acc_pct')}%, Signal={ml_summary.get('signal_label')}"
        )

    audience = (
        "Explain in clear, beginner-friendly language avoiding unexplained jargon, highlighting risks first."
        if beginner_mode
        else "Write as a concise institutional Indian equity quant & swing-desk analyst."
    )

    extra_q = f"\nUser's Specific Question: {user_question}" if user_question.strip() else ""

    return f"""You are an expert Indian Stock Market (NSE) Research Analyst. {audience}
Use ONLY the verified facts below — never invent numbers, targets, or news events.

Stock: {detail.get('Symbol')} ({detail.get('Company')}) | Sector: {detail.get('Sector')}
Price: ₹{detail.get('Price')} | 1D: {detail.get('1D %')}% | 1W: {detail.get('1W %')}% | 1M: {detail.get('1M %')}% | 3M: {detail.get('3M %')}%
Overall Quant Score: {detail.get('Quant Score')}/100 ({detail.get('Rating')})
Pillar Scores -> Trend: {detail.get('Trend')}, Timing: {detail.get('Timing')}, Volume/Flow: {detail.get('Volume/Flow')}, Fundamentals: {detail.get('Fundamentals')}, Patterns: {detail.get('Patterns')}, News: {detail.get('News')}
Technicals -> RSI(14): {detail.get('RSI(14)')}, ADX(14): {detail.get('ADX(14)')}, RVOL: {detail.get('RVOL')}x, ATR%: {detail.get('ATR %')}%, SuperTrend: {detail.get('SuperTrend')}, Weekly Trend: {detail.get('Weekly Trend')}, Above 200DMA: {detail.get('Above 200DMA')}
Fundamentals -> P/E: {detail.get('P/E')}, ROE%: {detail.get('ROE %')}, Analyst Upside%: {detail.get('Target Upside %')}, Delivery%: {detail.get('Delivery %')}
Active Bullish Signals: {detail.get('Bullish Signals')}
Risk / Red-Flag Alerts: {detail.get('Bearish Alerts')} | Beginner Warnings: {detail.get('Red Flags')}
Trade Plan -> Entry: {trade_plan.get('entry_zone')}, Stop-Loss: ₹{trade_plan.get('stop_loss')} ({trade_plan.get('stop_loss_pct')}%), T1: ₹{trade_plan.get('target_1')} ({trade_plan.get('rr_t1')}R), T2: ₹{trade_plan.get('target_2')} ({trade_plan.get('rr_t2')}R), Qty: {trade_plan.get('suggested_shares')}
ML Ensemble -> {ml_block}

Recent News Headlines ({news_summary.get('sentiment_label')} | Catalysts: {', '.join(news_summary.get('catalysts', [])) or 'None'}):
{news_block}
{extra_q}

Provide a structured analysis with:
1. **Bottom-Line Verdict** (Bullish / Wait for Pullback / Avoid + why)
2. **Chart & Momentum Setup**
3. **News & Fundamental Catalyst Check**
4. **Key Risks & Beginner Mistake Check**
5. **Actionable Plan** (exact entry, stop-loss, and discipline rule)"""


def synthesize_builtin_analysis(
    detail: Dict[str, Any],
    trade_plan: Dict[str, Any],
    news_summary: Dict[str, Any],
    ml_summary: Optional[Dict[str, Any]] = None,
    beginner_mode: bool = True,
    user_question: str = "",
) -> str:
    """Deterministic zero-cost AI Research Synthesizer (works offline with zero API keys)."""
    sym = detail.get("Symbol", "")
    rating = detail.get("Rating", "WATCH / HOLD")
    score = float(detail.get("Quant Score", 50.0))
    rsi = float(detail.get("RSI(14)", 50.0))
    rvol = float(detail.get("RVOL", 1.0))
    above_200 = bool(detail.get("Above 200DMA", False))
    wk_trend = detail.get("Weekly Trend", "NEUTRAL")
    red_flags = detail.get("Red Flags", "None")
    catalysts = news_summary.get("catalysts", [])
    sent_label = news_summary.get("sentiment_label", "NEUTRAL")

    # 1. Verdict
    if rating in ("STRONG BUY", "BUY") and red_flags == "None":
        verdict = f"**Constructive {rating} ({score:.1f}/100)** — Multiple independent signals align positively with manageable risk."
    elif rating in ("STRONG BUY", "BUY") and red_flags != "None":
        verdict = f"**Bullish Trend, Caution on Entry ({score:.1f}/100)** — Trend is strong, but warnings ({red_flags}) suggest waiting for a calmer pullback rather than chasing."
    elif rating == "WATCH / HOLD":
        verdict = f"**Watchlist / Hold ({score:.1f}/100)** — Mixed signals right now; wait for either a breakout confirmation or oversold support bounce."
    else:
        verdict = f"**Avoid / Wait ({score:.1f}/100)** — Trend and money flow are weak; capital is better protected elsewhere."

    # 2. Technical narrative
    trend_txt = (
        f"Price (₹{detail.get('Price'):,.2f}) is in a primary uptrend above its 200-day average and Weekly trend is **{wk_trend}**."
        if above_200
        else f"Price (₹{detail.get('Price'):,.2f}) is below its 200-day average (Weekly: **{wk_trend}**), meaning long-term resistance remains overhead."
    )
    if rsi >= 72:
        timing_txt = f"RSI is elevated at **{rsi:.1f}** (short-term stretched — pullback risk is higher)."
    elif 40 <= rsi <= 58 and above_200:
        timing_txt = f"RSI is in a healthy sweet-spot (**{rsi:.1f}**) inside an uptrend, offering favorable risk-reward."
    elif rsi < 35:
        timing_txt = f"RSI is oversold at **{rsi:.1f}**; look for a reversal candle before entering."
    else:
        timing_txt = f"RSI is neutral at **{rsi:.1f}** with Relative Volume at **{rvol:.2f}x**."

    # 3. News & Fundamentals
    cat_str = ", ".join(catalysts) if catalysts else "no major catalyst tags"
    news_txt = (
        f"News sentiment is **{sent_label}** (News Score {detail.get('News', 50.0)}/100; {news_summary.get('article_count', 0)} headlines, {cat_str})."
    )
    pe = detail.get("P/E")
    roe = detail.get("ROE %")
    fund_bits = []
    if pe is not None and str(pe) != "nan":
        fund_bits.append(f"P/E {pe}")
    if roe is not None and str(roe) != "nan":
        fund_bits.append(f"ROE {roe}%")
    fund_txt = f"Fundamentals score **{detail.get('Fundamentals', 50.0)}/100** ({', '.join(fund_bits) if fund_bits else 'sector-neutral baseline'})."

    # 4. ML context
    ml_txt = ""
    if ml_summary:
        ml_txt = (
            f"\n- **ML Ensemble ({ml_summary.get('horizon')}D)**: Projects **₹{ml_summary.get('predicted_price'):,.2f}** "
            f"({ml_summary.get('predicted_return_pct'):+.2f}%, Prob Up **{ml_summary.get('prob_up_pct')}%**, "
            f"historical OOS accuracy **{ml_summary.get('dir_acc_pct')}%**)."
        )

    # 5. Actionable discipline
    plan_txt = (
        f"Suggested Entry Zone **{trade_plan.get('entry_zone')}** with strict Stop-Loss at **₹{trade_plan.get('stop_loss'):,.2f}** "
        f"({trade_plan.get('stop_loss_pct'):+.2f}%). Target 1 is **₹{trade_plan.get('target_1'):,.2f}** ({trade_plan.get('rr_t1')}R) "
        f"and Target 2 is **₹{trade_plan.get('target_2'):,.2f}** ({trade_plan.get('rr_t2')}R). "
        f"Suggested size: **{trade_plan.get('suggested_shares')} shares**."
    )

    q_note = f"\n> **Addressing your question** (*\"{user_question.strip()}\"*): Based on the live metrics above, focus on whether {sym} respects ₹{trade_plan.get('stop_loss'):,.2f} support and maintains volume (>1.2x RVOL) before committing full size.\n" if user_question.strip() else ""

    mode_tip = (
        "\n\n*Beginner Tip: Place a GTT Stop-Loss order immediately after buying, and never risk more than 1% of your total capital on one trade.*"
        if beginner_mode
        else ""
    )

    return (
        f"### AI Research Brief — {sym}\n"
        f"{q_note}\n"
        f"- **Verdict**: {verdict}\n"
        f"- **Chart & Timing**: {trend_txt} {timing_txt}\n"
        f"- **News & Fundamentals**: {news_txt} {fund_txt}"
        f"{ml_txt}\n"
        f"- **Risk & Alerts**: Red Flags = `{red_flags}` | Bearish Signals = `{detail.get('Bearish Alerts', '-')}`\n"
        f"- **Execution Plan**: {plan_txt}"
        f"{mode_tip}"
    )


def _discover_gemini_models(headers: Dict[str, str], preferred: str = "") -> tuple[List[str], Optional[int]]:
    """Query Google AI Studio /v1beta/models to find active generateContent text models."""
    try:
        r = requests.get("https://generativelanguage.googleapis.com/v1beta/models", headers=headers, timeout=10)
        if r.status_code != 200:
            return [], r.status_code
        models = r.json().get("models", [])
        usable: List[str] = []
        for m in models:
            methods = m.get("supportedGenerationMethods") or []
            if "generateContent" not in methods:
                continue
            name = str(m.get("name", "")).replace("models/", "").strip()
            low = name.lower()
            if not name or any(bad in low for bad in ("embedding", "tts", "imagen", "veo", "audio", "robotics", "aqa")):
                continue
            usable.append(name)

        # Rank: user preferred -> newest flash -> flash-latest -> any gemini
        def _rank(n: str) -> tuple:
            low = n.lower()
            is_pref = 0 if (preferred and preferred.lower() != "auto" and low == preferred.lower()) else 1
            is_flash = 0 if "flash" in low else 1
            is_exp = 1 if ("exp" in low or "preview" in low) else 0
            return (is_pref, is_flash, is_exp, -len(n), n)

        # Sort newest flash candidates first
        flash_first = sorted(usable, key=_rank)
        # Keep preferred first even if not in list (will naturally 404 and move to discovered ones)
        ordered: List[str] = []
        if preferred and preferred.lower() != "auto":
            ordered.append(preferred)
        for cand in flash_first:
            if cand not in ordered:
                ordered.append(cand)
        return ordered[:6], 200
    except Exception:
        return [], None


def generate_ai_stock_analysis(
    backend: str,
    detail: Dict[str, Any],
    trade_plan: Dict[str, Any],
    news_summary: Dict[str, Any],
    ml_summary: Optional[Dict[str, Any]] = None,
    beginner_mode: bool = True,
    user_question: str = "",
    model_name: str = "",
    api_key: str = "",
) -> tuple[str, str]:
    """Run AI analysis using chosen free LLM backend with guaranteed deterministic fallback.

    Returns:
        (markdown_text, backend_used_label)
    """
    prompt = _build_stock_prompt(
        detail=detail,
        trade_plan=trade_plan,
        news_summary=news_summary,
        ml_summary=ml_summary,
        beginner_mode=beginner_mode,
        user_question=user_question,
    )

    if backend == "Ollama (Local Free LLM)":
        chosen_model = model_name or "llama3.2"
        try:
            resp = requests.post(
                "http://localhost:11434/api/generate",
                json={"model": chosen_model, "prompt": prompt, "stream": False},
                timeout=35,
            )
            resp.raise_for_status()
            text = resp.json().get("response", "").strip()
            if text:
                return text, f"Ollama ({chosen_model})"
        except Exception as exc:
            fallback = synthesize_builtin_analysis(detail, trade_plan, news_summary, ml_summary, beginner_mode, user_question)
            return f"*Ollama unavailable ({exc}) — showing Built-in Synthesizer:*\n\n{fallback}", "Built-in Fallback"

    if backend == "Google Gemini (Free Tier API)":
        key = api_key.strip() or os.environ.get("GEMINI_API_KEY", "") or os.environ.get("GOOGLE_API_KEY", "")
        if key:
            headers = {"Content-Type": "application/json", "x-goog-api-key": key}
            pref = model_name.strip()
            discovered, list_status = _discover_gemini_models(headers, preferred=pref)

            # Fallback static candidates if model listing wasn't allowed
            defaults = ["gemini-3.5-flash-lite", "gemini-3-flash-preview", "gemini-flash-latest", "gemini-2.5-flash"]
            candidate_models: List[str] = list(discovered)
            if not candidate_models:
                for m in ([pref] if (pref and pref.lower() != "auto") else []) + defaults:
                    if m not in candidate_models:
                        candidate_models.append(m)

            # Use AI Studio unless /v1beta/models explicitly rejected key with 401/403 (Vertex Express)
            use_vertex_first = list_status in (401, 403) and key.startswith("AQ.")
            last_err = ""

            for mod in candidate_models:
                if use_vertex_first:
                    url = f"https://aiplatform.googleapis.com/v1/publishers/google/models/{mod}:generateContent"
                    payload = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
                    mode_lbl = "Vertex Express"
                else:
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{mod}:generateContent"
                    payload = {"contents": [{"parts": [{"text": prompt}]}]}
                    mode_lbl = "Gemini Free"

                try:
                    resp = requests.post(url, headers=headers, json=payload, timeout=25)
                    if resp.status_code in (404, 400):
                        last_err = f"{resp.status_code} for '{mod}'"
                        continue
                    if not resp.ok:
                        err_msg = ""
                        try:
                            err_msg = resp.json().get("error", {}).get("message", "")
                        except Exception:
                            pass
                        last_err = f"HTTP {resp.status_code}: {err_msg or resp.reason}"
                        if resp.status_code in (401, 403):
                            break
                        continue
                    cands = resp.json().get("candidates", [])
                    if cands:
                        parts = cands[0].get("content", {}).get("parts", [])
                        text = "".join(p.get("text", "") for p in parts).strip()
                        if text:
                            return text, f"{mode_lbl} ({mod})"
                except Exception as exc:
                    last_err = str(exc).split("?")[0]
                    continue

            fallback = synthesize_builtin_analysis(detail, trade_plan, news_summary, ml_summary, beginner_mode, user_question)
            return f"*Gemini API error ({last_err or 'No model responded'}) — showing Built-in Synthesizer:*\n\n{fallback}", "Built-in Fallback"

    if backend in ("Groq (Free Tier API)", "OpenRouter (Free Models)"):
        is_groq = backend.startswith("Groq")
        key = api_key.strip() or os.environ.get("GROQ_API_KEY" if is_groq else "OPENROUTER_API_KEY", "")
        endpoint = (
            "https://api.groq.com/openai/v1/chat/completions"
            if is_groq
            else "https://openrouter.ai/api/v1/chat/completions"
        )
        default_mod = "llama-3.3-70b-versatile" if is_groq else "meta-llama/llama-3.3-70b-instruct:free"
        chosen_model = model_name or default_mod
        if key:
            try:
                resp = requests.post(
                    endpoint,
                    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                    json={
                        "model": chosen_model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.25,
                    },
                    timeout=25,
                )
                resp.raise_for_status()
                choices = resp.json().get("choices", [])
                if choices:
                    text = choices[0].get("message", {}).get("content", "").strip()
                    if text:
                        return text, f"{backend.split()[0]} ({chosen_model})"
            except Exception as exc:
                fallback = synthesize_builtin_analysis(detail, trade_plan, news_summary, ml_summary, beginner_mode, user_question)
                return f"*API error ({exc}) — showing Built-in Synthesizer:*\n\n{fallback}", "Built-in Fallback"

    text = synthesize_builtin_analysis(detail, trade_plan, news_summary, ml_summary, beginner_mode, user_question)
    return text, "Built-in Quant & News AI Synthesizer (Free)"
