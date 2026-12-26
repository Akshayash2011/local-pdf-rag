"""Adds "(1 year 6 months)" after dates like "March 2022 - August 2023".

The model often gets date maths wrong, so we do it here.
"""
import re
from datetime import date

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

MONTH = "(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*"   # Jan or January
YEAR = r"(\d{4})"
DATE_RANGE = rf"{MONTH}\s+{YEAR}\s*(?:-|–|to)\s*(?:{MONTH}\s+{YEAR}|Present)"


def add_durations(text, today=None):
    today = today or date.today()

    def add_length(match):
        start_month, start_year, end_month, end_year = match.groups()

        if end_month is None:                      # the range ends with "Present"
            end_month = MONTHS[today.month - 1]
            end_year = today.year

        total = (int(end_year) - int(start_year)) * 12
        total += MONTHS.index(end_month) - MONTHS.index(start_month)
        total += 1                                 # count the first month too
        if total <= 0:
            return match.group()

        years = total // 12
        months = total % 12
        parts = []
        if years:
            parts.append(f"{years} year" if years == 1 else f"{years} years")
        if months:
            parts.append(f"{months} month" if months == 1 else f"{months} months")

        return f"{match.group()} ({' '.join(parts)})"

    return re.sub(DATE_RANGE, add_length, text)
