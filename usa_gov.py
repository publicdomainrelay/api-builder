#!/usr/bin/env -S python -m uv run --quiet --script
# /// script
# dependencies = [
#   "requests",
#   "snoop",
#   "beautifulsoup4",
# ]
# ///

import json

import requests
from bs4 import BeautifulSoup

USA_GOV_LOCAL_GOVERNMENTS_URL = "https://www.usa.gov/local-governments"


def get_state_government_urls() -> dict:
    global USA_GOV_LOCAL_GOVERNMENTS_URL

    response = requests.get(url, timeout=10)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    # Locate all list items that represent state options
    # Based on the provided HTML, they use the class 'usa-combo-box__list-option'
    state_items = soup.find_all("a", class_="url")

    state_map = {}

    for item in state_items:
        state_id = item.get("id")
        state_url = item.get("href")
        # The state name is the text content (e.g., "Alabama (AL)")
        state_name = item.get_text(strip=True)

        if f" ({state_id})" not in state_name:
            continue

        state_name = state_name[: -len(f" ({state_id})")]

        state_slug = state_name.replace(" ", "-").lower()

        if state_name and state_url:
            state_map[state_slug] = state_url

    return state_map


def main():
    data = get_state_government_urls()

    print(json.dumps(data))


if __name__ == "__main__":
    main()
