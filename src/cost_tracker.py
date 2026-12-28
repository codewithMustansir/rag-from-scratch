#estimate the cost of using a language model based on the number of input and output tokens, and log the usage data to a JSON Lines file for tracking purposes.
from datetime import datetime, timezone
import json
from pathlib import Path

# USD per million tokens; Gemini 3.5 Flash-Lite standard global text rates.
DEFAULT_INPUT_USD_PER_MILLION = 0.30
DEFAULT_OUTPUT_USD_PER_MILLION = 2.50

#function to calculate the cost in USD based on the number of input and output tokens, using specified rates per million tokens.
def calculate_cost_usd(input_tokens: int, output_tokens: int,
                       input_rate: float = DEFAULT_INPUT_USD_PER_MILLION,
                       output_rate: float = DEFAULT_OUTPUT_USD_PER_MILLION) -> float:
    """Calculate token cost in USD using per-million-token rates."""
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts cannot be negative.")
    return (input_tokens * input_rate + output_tokens * output_rate) / 1_000_000

#function to log usage data to a JSON Lines file, creating the parent directory if it doesn't exist, and adding a timestamp in UTC for when the record was logged.
def log_usage(record: dict, log_path: Path) -> None:
    """Append one usage/cost record to a JSON Lines file."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    entry = dict(record)
    entry.setdefault("logged_at_utc", datetime.now(timezone.utc).isoformat())
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
