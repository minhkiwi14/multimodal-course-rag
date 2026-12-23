"""Shared parsing of numeric citation labels."""

import re


def citation_numbers(text):
    """Return numbers in labels such as [1], [1, 3], and [1][3]."""
    labels = re.findall(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]", text)
    return {int(number) for label in labels for number in re.findall(r"\d+", label)}
