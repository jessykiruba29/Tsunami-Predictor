import pandas as pd
def extract_features(date_str: str, district: str):
    date = pd.to_datetime(date_str)
    return {
        "Day": date.day,
        "Month": date.month,
        "Year": date.year,
        "Weekday": date.dayofweek,
        "District": district  # Raw district name — will be label encoded later
    }
