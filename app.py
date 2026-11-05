
"""LazyMovie: LLM-powered movie and TV recommendations."""

import json
import os
from typing import Literal

import requests
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from ollama import ResponseError
from pydantic import BaseModel, Field, ValidationError


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

load_dotenv(override=True)

TMDB_BASE_URL = "https://api.themoviedb.org/3"
TMDB_TOKEN = os.getenv("TMDB_READ_ACCESS_TOKEN")

MODEL_NAME = "qwen3:4b"
MAX_CANDIDATES = 15
MAX_RECOMMENDATIONS = 3


# ------------------------------------------------------------
# Data models
# ------------------------------------------------------------

class UserPreferences(BaseModel):
    """Structured preferences extracted from a user request."""

    mood: list[str] = Field(default_factory=list)

    energy_level: Literal[
        "low", "medium", "high", "unknown"
    ] = "unknown"

    genres: list[str] = Field(default_factory=list)
    actors: list[str] = Field(default_factory=list)

    content_type: Literal[
        "movie", "tv_show", "either"
    ] = "either"

    tone: str = "unknown"
    exclusions: list[str] = Field(default_factory=list)


class RankedRecommendation(BaseModel):
    """A recommendation referencing a catalogue entry."""

    tmdb_id: int
    media_type: Literal["movie", "tv"]
    reason: str = Field(min_length=1)


class RecommendationResults(BaseModel):
    """Validated recommendation results."""

    recommendations: list[RankedRecommendation] = Field(
        default_factory=list,
        max_length=MAX_RECOMMENDATIONS,
    )


# ------------------------------------------------------------
# Language model and prompt templates
# ------------------------------------------------------------

llm = ChatOllama(
    model=MODEL_NAME,
    temperature=0.5,
    format="json",
    reasoning=False,
    num_predict=450,
    repeat_penalty=1.2,
)

preference_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You extract entertainment preferences from natural language.

Return a JSON object with these fields:
mood, energy_level, genres, actors, content_type,
tone, exclusions.

Guidelines:
- Extract only information supported by the request.
- Preserve named actors accurately.
- Represent genre preferences as a list.
- Distinguish the viewer's mood from the desired tone.
- Treat negative requirements as exclusions.
- Use "movie" for films and "tv_show" for series.
- Use "either" if no content type is specified.
- Energy level must be low, medium, high, or unknown.
- Use empty lists for unspecified list fields.
- Use "unknown" for unspecified scalar preferences.
- Do not generate recommendations.
- Return JSON only."""
    ),
    ("human", "{user_input}"),
])

ranking_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You rank entertainment titles using catalogue data.

Select at most three suitable candidates.

Rules:
- Choose only from the supplied catalogue.
- Return the exact tmdb_id and media_type of each choice.
- Consider the user's preferences and original request.
- Base explanations on the supplied metadata.
- Do not invent titles, cast information, or plot details.
- Do not claim that content or streaming restrictions
  have been verified.
- Return an empty list if no candidate is suitable.
- Return JSON only.

Your response must contain a "recommendations" list.
Each item must contain:
tmdb_id, media_type, reason."""
    ),
    (
        "human",
        """User request:
{user_input}

Extracted preferences:
{preferences}

Available candidates:
{candidates}

Select the best matching candidates."""
    ),
])

preference_chain = preference_prompt | llm
ranking_chain = ranking_prompt | llm


# ------------------------------------------------------------
# TMDB API client
# ------------------------------------------------------------

def tmdb_get(endpoint: str, params: dict | None = None) -> dict:
    """Send an authenticated GET request to the TMDB API."""

    if not TMDB_TOKEN:
        raise ValueError(
            "TMDB_READ_ACCESS_TOKEN is missing from .env"
        )

    headers = {
        "Authorization": f"Bearer {TMDB_TOKEN}",
        "accept": "application/json",
    }

    response = requests.get(
        f"{TMDB_BASE_URL}{endpoint}",
        headers=headers,
        params=params,
        timeout=20,
    )

    response.raise_for_status()
    return response.json()


def search_actor(name: str) -> dict | None:
    """Find a person whose name matches the request."""

    data = tmdb_get(
        "/search/person",
        {"query": name},
    )

    matches = [
        person
        for person in data.get("results", [])
        if person.get("name", "").casefold()
        == name.casefold()
    ]

    if not matches:
        return None

    return max(
        matches,
        key=lambda person: person.get("popularity", 0),
    )


def get_acting_credits(
    person_id: int,
    content_type: str,
) -> list[dict]:
    """Retrieve movie and TV acting credits for a person."""

    data = tmdb_get(
        f"/person/{person_id}/combined_credits"
    )

    candidates = []
    seen = set()

    for credit in data.get("cast", []):
        media_type = credit.get("media_type")
        tmdb_id = credit.get("id")

        if media_type not in ("movie", "tv"):
            continue

        if not isinstance(tmdb_id, int):
            continue

        if content_type == "movie" and media_type != "movie":
            continue

        if content_type == "tv_show" and media_type != "tv":
            continue

        # Exclude talk shows and reality programmes.
        genre_ids = credit.get("genre_ids") or []

        if media_type == "tv" and any(
            genre_id in genre_ids
            for genre_id in (10767, 10764)
        ):
            continue

        title = (
            credit.get("title")
            if media_type == "movie"
            else credit.get("name")
        )

        if not title:
            continue

        key = (tmdb_id, media_type)

        if key in seen:
            continue

        seen.add(key)

        release_date = (
            credit.get("release_date")
            if media_type == "movie"
            else credit.get("first_air_date")
        ) or ""

        candidates.append({
            "tmdb_id": tmdb_id,
            "media_type": media_type,
            "title": title,
            "release_date": release_date,
            "overview": (credit.get("overview") or "")[:300],
            "character": credit.get("character") or "",
        })

    candidates.sort(
        key=lambda item: item["release_date"],
        reverse=True,
    )

    return candidates


# ------------------------------------------------------------
# Preference extraction and recommendation ranking
# ------------------------------------------------------------

def extract_preferences(user_input: str) -> UserPreferences:
    """Use the LLM to interpret the user's request."""

    response = preference_chain.invoke({
        "user_input": user_input,
    })

    return UserPreferences.model_validate(
        json.loads(response.content)
    )


def rank_candidates(
    user_input: str,
    preferences: UserPreferences,
    candidates: list[dict],
) -> list[dict]:
    """Rank candidates and reject invented catalogue IDs."""

    response = ranking_chain.invoke({
        "user_input": user_input,
        "preferences": preferences.model_dump_json(),
        "candidates": json.dumps(
            candidates,
            ensure_ascii=False,
        ),
    })

    results = RecommendationResults.model_validate(
        json.loads(response.content)
    )

    allowed = {
        (item["tmdb_id"], item["media_type"]): item
        for item in candidates
    }

    recommendations = []
    seen = set()

    for result in results.recommendations:
        key = (result.tmdb_id, result.media_type)

        if key not in allowed or key in seen:
            continue

        seen.add(key)

        recommendations.append({
            **allowed[key],
            "reason": result.reason,
        })

    return recommendations


# ------------------------------------------------------------
# Application interface
# ------------------------------------------------------------

def display_preferences(preferences: UserPreferences) -> None:
    """Display the extracted preferences."""

    print("\n--- Extracted Preferences ---")

    print(
        json.dumps(
            preferences.model_dump(),
            indent=2,
        )
    )


def display_recommendations(
    recommendations: list[dict],
) -> None:
    """Display catalogue-backed recommendations."""

    print("\n--- LazyMovie Recommendations ---")

    if not recommendations:
        print("No suitable candidates were selected.")
        return

    for index, item in enumerate(recommendations, start=1):
        year = item["release_date"][:4] or "Unknown"

        print(f"\n{index}. {item['title']} ({year})")
        print(f"   {item['reason']}")

        print(
            "   TMDB: "
            f"https://www.themoviedb.org/"
            f"{item['media_type']}/{item['tmdb_id']}"
        )


def main() -> None:
    """Run the LazyMovie recommendation workflow."""

    user_input = input(
        "What would you like to watch? "
    ).strip()

    if not user_input:
        print("Please enter a viewing request.")
        return

    preferences = extract_preferences(user_input)
    display_preferences(preferences)

    if not preferences.actors:
        print(
            "\nActor-based search is currently supported. "
            "General catalogue search will be added next."
        )
        return

    if len(preferences.actors) != 1:
        print(
            "\nPlease specify one actor for now."
        )
        return

    actor = search_actor(preferences.actors[0])

    if actor is None:
        print("\nActor not found in TMDB.")
        return

    candidates = get_acting_credits(
        actor["id"],
        preferences.content_type,
    )

    if not candidates:
        print("\nNo matching acting credits were found.")
        return

    print(
        f"\nFound {len(candidates)} catalogue credits "
        f"for {actor['name']}."
    )

    # Content exclusions require additional verification.
    if preferences.exclusions:
        print(
            "\nContent restrictions detected: "
            + ", ".join(preferences.exclusions)
        )
        print(
            "These restrictions cannot yet be verified "
            "using the available catalogue data."
        )
        print(
            "No recommendations will be presented "
            "as confirmed matches."
        )
        return

    ranking_candidates = candidates[:MAX_CANDIDATES]

    recommendations = rank_candidates(
        user_input,
        preferences,
        ranking_candidates,
    )

    display_recommendations(recommendations)


if __name__ == "__main__":
    try:
        main()

    except requests.RequestException as error:
        print(f"\nTMDB API error: {error}")

    except ResponseError as error:
        print(f"\nOllama error: {error}")

    except (
        ValidationError,
        ValueError,
        TypeError,
    ) as error:
        print(f"\nProcessing error: {error}")
