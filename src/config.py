from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


FEATURE_COLUMNS: list[str] = [
    "recency",
    "log_history",
    "raw_history",
    "spend_velocity",
    "bought_mens_past",
    "bought_womens_past",
    "bought_both_categories",
    "is_newbie",
    "channel_web",
    "channel_phone",
    "channel_multichannel",
    "zip_urban",
    "zip_suburban",
    "zip_rural",
    "history_tier",
]
