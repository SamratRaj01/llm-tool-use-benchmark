"""Tool definitions for the tool-calling experiment.

Each tool has two parts:
  1. a Python function   -> what YOUR code actually runs
  2. a JSON schema        -> what the MODEL sees (as text, via the chat template
                             in native mode, or via our system prompt in prompted mode)

The model never touches the functions. It only sees the schemas and emits a
name + arguments; agent.py looks the name up in REGISTRY and runs it.

All tools return deterministic fake data so runs are reproducible.
"""

from __future__ import annotations

import json
from typing import Any, Callable

# --------------------------------------------------------------------------
# Core tools (the ones the test set expects to be used)
# --------------------------------------------------------------------------

_WEATHER = {
    "tokyo": (21, "sunny"),
    "paris": (14, "cloudy"),
    "london": (11, "rainy"),
    "new york": (18, "windy"),
    "mumbai": (31, "humid"),
    "oslo": (-2, "snowing"),
}

_CONTACTS = {
    "alice": "alice@example.com",
    "bob": "bob@example.com",
    "priya": "priya@example.com",
}

_RATES_TO_USD = {"USD": 1.0, "EUR": 1.08, "GBP": 1.27, "INR": 0.012, "JPY": 0.0067}

_TZ_TIME = {
    "Asia/Tokyo": "2026-12-12T18:30:00+09:00",
    "Europe/London": "2026-12-12T09:30:00+00:00",
    "America/New_York": "2026-12-12T04:30:00-05:00",
    "Asia/Kolkata": "2026-12-12T15:00:00+05:30",
}


def get_weather(city: str, unit: str = "celsius") -> str:
    key = str(city).strip().lower()
    if key not in _WEATHER:
        return json.dumps({"error": f"no weather data for '{city}'"})
    temp_c, condition = _WEATHER[key]
    temp = temp_c if unit == "celsius" else round(temp_c * 9 / 5 + 32, 1)
    return json.dumps({"city": city, "temperature": temp, "unit": unit, "condition": condition})


def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    f, t = str(from_currency).upper(), str(to_currency).upper()
    if f not in _RATES_TO_USD or t not in _RATES_TO_USD:
        return json.dumps({"error": f"unsupported currency pair {f}->{t}"})
    value = float(amount) * _RATES_TO_USD[f] / _RATES_TO_USD[t]
    return json.dumps({"amount": float(amount), "from": f, "to": t, "result": round(value, 2)})


def calculator(expression: str) -> str:
    # Only digits, operators, dots, parens and spaces: safe to eval.
    allowed = set("0123456789+-*/(). ")
    if not set(str(expression)) <= allowed:
        return json.dumps({"error": "expression contains unsupported characters"})
    if "**" in str(expression):  # 9**9**9 would hang the run
        return json.dumps({"error": "powers are not supported"})
    try:
        return json.dumps({"expression": expression, "result": eval(expression, {"__builtins__": {}})})
    except Exception as e:  # noqa: BLE001
        return json.dumps({"error": str(e)})


def search_contacts(name: str) -> str:
    key = str(name).strip().lower()
    if key not in _CONTACTS:
        return json.dumps({"error": f"no contact named '{name}'"})
    return json.dumps({"name": name, "email": _CONTACTS[key]})


def send_email(to: str, subject: str, body: str) -> str:
    # Fake: nothing is sent. The call itself (and its arguments) is what we score.
    return json.dumps({"status": "sent", "to": to, "subject": subject})


def get_time(timezone: str) -> str:
    if timezone not in _TZ_TIME:
        return json.dumps({"error": f"unknown timezone '{timezone}'"})
    return json.dumps({"timezone": timezone, "time": _TZ_TIME[timezone]})


# --------------------------------------------------------------------------
# Distractor tools: plausible but never needed by the test set.
# Used to test "does accuracy drop when there are more tools to choose from?"
# --------------------------------------------------------------------------

def _distractor(name: str) -> Callable[..., str]:
    def fn(**kwargs: Any) -> str:
        return json.dumps({"tool": name, "status": "ok", "note": "distractor tool"})
    fn.__name__ = name
    return fn


def _fn_schema(name: str, description: str, props: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": props, "required": required},
        },
    }


def _s(desc: str, enum: list[str] | None = None, typ: str = "string") -> dict:
    d: dict[str, Any] = {"type": typ, "description": desc}
    if enum:
        d["enum"] = enum
    return d


CORE_SCHEMAS = [
    _fn_schema("get_weather", "Get the current weather for a city.",
               {"city": _s("City name, e.g. 'Paris'"),
                "unit": _s("Temperature unit", ["celsius", "fahrenheit"])},
               ["city"]),
    _fn_schema("convert_currency", "Convert an amount of money between currencies.",
               {"amount": _s("Amount to convert", typ="number"),
                "from_currency": _s("ISO code of the source currency, e.g. 'USD'"),
                "to_currency": _s("ISO code of the target currency, e.g. 'EUR'")},
               ["amount", "from_currency", "to_currency"]),
    _fn_schema("calculator", "Evaluate an arithmetic expression with + - * / and parentheses.",
               {"expression": _s("Arithmetic expression, e.g. '(3 + 4) * 2'")},
               ["expression"]),
    _fn_schema("search_contacts", "Look up a person's email address by their name.",
               {"name": _s("The person's name")},
               ["name"]),
    _fn_schema("send_email", "Send an email to an email address.",
               {"to": _s("Recipient email address"),
                "subject": _s("Email subject"),
                "body": _s("Email body text")},
               ["to", "subject", "body"]),
    _fn_schema("get_time", "Get the current local time in an IANA timezone.",
               {"timezone": _s("IANA timezone, e.g. 'Asia/Tokyo'")},
               ["timezone"]),
]

DISTRACTOR_SCHEMAS = [
    _fn_schema("get_stock_price", "Get the latest price for a stock ticker.",
               {"ticker": _s("Stock ticker, e.g. 'AAPL'")}, ["ticker"]),
    _fn_schema("book_flight", "Book a flight between two cities on a date.",
               {"origin": _s("Origin city"), "destination": _s("Destination city"),
                "date": _s("Date, YYYY-MM-DD")}, ["origin", "destination", "date"]),
    _fn_schema("translate_text", "Translate text into another language.",
               {"text": _s("Text to translate"), "target_language": _s("Target language")},
               ["text", "target_language"]),
    _fn_schema("set_reminder", "Create a reminder at a given time.",
               {"message": _s("Reminder text"), "time": _s("ISO datetime")}, ["message", "time"]),
    _fn_schema("get_news", "Get top news headlines for a topic.",
               {"topic": _s("News topic")}, ["topic"]),
    _fn_schema("search_web", "Search the web and return result snippets.",
               {"query": _s("Search query")}, ["query"]),
    _fn_schema("create_calendar_event", "Create a calendar event.",
               {"title": _s("Event title"), "start": _s("ISO datetime"), "end": _s("ISO datetime")},
               ["title", "start", "end"]),
    _fn_schema("get_air_quality", "Get the air-quality index for a city.",
               {"city": _s("City name")}, ["city"]),
    _fn_schema("get_exchange_history", "Get historical exchange rates for a currency pair.",
               {"pair": _s("Currency pair, e.g. 'USD/EUR'"), "days": _s("Number of days", typ="integer")},
               ["pair"]),
    _fn_schema("lookup_word", "Get the dictionary definition of an English word.",
               {"word": _s("The word")}, ["word"]),
    _fn_schema("play_music", "Play a song or artist on the speaker.",
               {"query": _s("Song or artist")}, ["query"]),
    _fn_schema("send_sms", "Send an SMS text message to a phone number.",
               {"phone": _s("Phone number"), "message": _s("Message text")}, ["phone", "message"]),
]

REGISTRY: dict[str, Callable[..., str]] = {
    "get_weather": get_weather,
    "convert_currency": convert_currency,
    "calculator": calculator,
    "search_contacts": search_contacts,
    "send_email": send_email,
    "get_time": get_time,
    **{s["function"]["name"]: _distractor(s["function"]["name"]) for s in DISTRACTOR_SCHEMAS},
}


def get_toolset(n_distractors: int = 0) -> list[dict]:
    """Core tools plus the first n distractor tools (fixed order, so runs are comparable)."""
    if not 0 <= n_distractors <= len(DISTRACTOR_SCHEMAS):
        raise ValueError(f"n_distractors must be between 0 and {len(DISTRACTOR_SCHEMAS)}")
    return CORE_SCHEMAS + DISTRACTOR_SCHEMAS[:n_distractors]


def execute(name: str, arguments: dict, available: set[str]) -> tuple[str, str | None]:
    """Run a tool the model asked for. Returns (result_text, error_kind or None).

    This is the moment a string from the model becomes a real function call:
        REGISTRY["get_weather"](**{"city": "Tokyo"})
    """
    if name not in available or name not in REGISTRY:
        return f"Error: unknown tool '{name}'. Available tools: {sorted(available)}", "unknown_tool"
    try:
        return REGISTRY[name](**arguments), None
    except TypeError as e:  # wrong / missing argument names
        return f"Error: bad arguments for {name}: {e}", "bad_arguments"
    except Exception as e:  # noqa: BLE001
        return f"Error while running {name}: {e}", "tool_exception"
