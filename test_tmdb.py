
import os

import requests
from dotenv import load_dotenv


# STEP 1: Load our private API token
load_dotenv()

token = os.getenv("TMDB_READ_ACCESS_TOKEN")

if not token:
    raise SystemExit(
        "TMDB token missing. Check your .env file."
    )


# STEP 2: Configure the API request
base_url = "https://api.themoviedb.org/3"

headers = {
    "Authorization": f"Bearer {token}",
    "accept": "application/json"
}


# STEP 3: Ask the user for an actor
actor_name = input("Enter an actor's name: ").strip()

if not actor_name:
    raise SystemExit("Please enter an actor's name.")


try:
    # STEP 4: Search TMDB for the actor
    response = requests.get(
        f"{base_url}/search/person",
        headers=headers,
        params={"query": actor_name},
        timeout=20
    )

    response.raise_for_status()

    people = response.json().get("results", [])

    matches = [
        person for person in people
        if person.get("name", "").casefold()
        == actor_name.casefold()
    ]

    if not matches:
        raise SystemExit(
            "No exact name match was found in TMDB."
        )

    actor = max(
        matches,
        key=lambda person: person.get(
            "popularity", 0
        )
    )

    print("\nActor found:", actor["name"])
    print("TMDB Person ID:", actor["id"])


    # STEP 5: Retrieve their acting credits
    response = requests.get(
        f"{base_url}/person/{actor['id']}/combined_credits",
        headers=headers,
        timeout=20
    )

    response.raise_for_status()

    credits = response.json().get("cast", [])


    # STEP 6: Display filmography
    print("\n========== VERIFIED ACTING CREDITS ==========")

    seen = set()

    for credit in credits:
        media_type = credit.get("media_type")

        if media_type == "movie":
            title = credit.get("title")
            date = credit.get("release_date", "")

        elif media_type == "tv":
            title = credit.get("name")
            date = credit.get("first_air_date", "")

        else:
            continue

        if not title:
            continue

        identity = (media_type, credit.get("id"))

        if identity in seen:
            continue

        seen.add(identity)

        year = date[:4] if date else "Unknown year"

        print(f"{title} ({year}) [{media_type}]")

    if not seen:
        print("No acting credits found.")


except requests.exceptions.RequestException as error:
    print("\nTMDB API request failed.")
    print("Error:", error)
