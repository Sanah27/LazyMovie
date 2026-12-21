
"""LazyMovie: Catalogue-grounded movie and TV recommendations."""

import json
import os
import re
from pathlib import Path
from time import perf_counter
from typing import Literal

import requests
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from ollama import ResponseError
from pydantic import BaseModel, Field, ValidationError, field_validator


# Configuration

load_dotenv(override=True)

TMDB_URL = "https://api.themoviedb.org/3"
TMDB_TOKEN = os.getenv("TMDB_READ_ACCESS_TOKEN")
CHARACTER_FILE = Path(__file__).with_name("character_profiles.json")

MODEL_NAME = "qwen3:4b"
MAX_RECOMMENDATIONS = 3
DISCOVERY_PAGES = 2

GENRE_ALIASES = {
    "romantic": "romance",
    "romcom": "romance",
    "romantic comedy": "romance",
    "funny": "comedy",
    "humorous": "comedy",
    "sci-fi": "science fiction",
    "scifi": "science fiction",
}

CONTENT_ALIASES = {
    "any": "either",
    "unknown": "either",
    "film": "movie",
    "movies": "movie",
    "tv": "tv_show",
    "show": "tv_show",
    "series": "tv_show",
}

ANIMATION_ALIASES = {
    "unknown": "any",
    "none": "any",
    "animated": "animation",
}


# Structured preferences

class UserPreferences(BaseModel):
    """Normalized preferences extracted from a viewing request."""

    mood: list[str] = Field(default_factory=list)
    energy_level: Literal[
        "low", "medium", "high", "unknown"
    ] = "unknown"

    genres: list[str] = Field(default_factory=list)
    actors: list[str] = Field(default_factory=list)

    content_type: Literal[
        "movie", "tv_show", "either"
    ] = "either"

    animation_preference: Literal[
        "anime", "animation", "any"
    ] = "any"

    tone: str = "unknown"
    themes: list[str] = Field(default_factory=list)
    character_preferences: list[str] = Field(
        default_factory=list
    )
    exclusions: list[str] = Field(default_factory=list)

    @field_validator(
        "mood",
        "genres",
        "actors",
        "themes",
        "character_preferences",
        "exclusions",
        mode="before",
    )
    @classmethod
    def normalize_list(cls, value):
        if value is None:
            return []

        if isinstance(value, str):
            value = [value]

        if isinstance(value, list):
            return [
                item.strip()
                for item in value
                if isinstance(item, str)
                and item.strip()
                and item.strip().casefold() != "unknown"
            ]

        return value

    @field_validator("content_type", mode="before")
    @classmethod
    def normalize_content(cls, value):
        if value is None or value == "":
            return "either"

        if isinstance(value, str):
            value = value.strip().casefold()
            return CONTENT_ALIASES.get(value, value) or "either"

        return value

    @field_validator("animation_preference", mode="before")
    @classmethod
    def normalize_animation(cls, value):
        if value is None or value == "":
            return "any"

        if isinstance(value, str):
            value = value.strip().casefold()
            return ANIMATION_ALIASES.get(value, value) or "any"

        return value

    @field_validator("energy_level", mode="before")
    @classmethod
    def normalize_energy(cls, value):
        if value is None:
            return "unknown"

        if isinstance(value, str):
            value = value.strip().casefold()
            if value in ("", "none", "unspecified"):
                return "unknown"

        return value

    @field_validator("tone", mode="before")
    @classmethod
    def normalize_tone(cls, value):
        if not isinstance(value, str) or not value.strip():
            return "unknown"

        return value.strip().casefold()

    @field_validator("genres")
    @classmethod
    def normalize_genres(cls, values):
        return list(dict.fromkeys(
            GENRE_ALIASES.get(value.casefold(), value.casefold())
            for value in values
        ))


class CharacterProfile(BaseModel):
    """Human-annotated fictional character attributes."""

    title: str
    media_type: Literal["movie", "tv"]
    character: str
    hair_color: str
    traits: list[str]
    roles: list[str]
    genres: list[str]
    animation: str = "none"
    provenance: str = "Manually curated"


# Preference extraction

llm = ChatOllama(
    model=MODEL_NAME,
    temperature=0.1,
    format="json",
    reasoning=False,
    num_predict=300,
    repeat_penalty=1.2,
)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """Extract viewing preferences as a JSON object.

Fields:
mood, energy_level, genres, actors, content_type,
animation_preference, tone, themes,
character_preferences, exclusions.

Rules:
- Only extract information supported by the request.
- Mood describes the viewer's current emotions.
- Tone describes the desired entertainment atmosphere.
- Genres describe entertainment categories.
- Themes describe topics or settings.
- Character preferences describe fictional characters.
- Actor names are not character descriptions.
- Content type must be movie, tv_show, or either.
- Animation must be anime, animation, or any.
- Energy must be low, medium, high, or unknown.
- Use [] for unspecified lists.
- Use unknown for unspecified tone and energy.
- A funny or humorous request generally implies comedy.
- A laid-back request describes viewing tone,
  not necessarily the viewer's own mood.
- Return valid JSON only."""
    ),
    ("human", "{request}"),
])

preference_chain = prompt | llm


def apply_explicit_preferences(
    request: str,
    preferences: UserPreferences,
) -> UserPreferences:
    """Recover common explicit constraints missed by the model."""

    text = request.casefold()

    if re.search(r"\b(funny|comedy|comedic|hilarious)\b", text):
        if "comedy" not in preferences.genres:
            preferences.genres.append("comedy")

    if re.search(r"\b(romance|romantic|romcom)\b", text):
        if "romance" not in preferences.genres:
            preferences.genres.append("romance")

    if re.search(r"\banime\b", text):
        preferences.animation_preference = "anime"

    if re.search(r"\b(movie|film)\b", text):
        preferences.content_type = "movie"

    if re.search(r"\b(series|tv show)\b", text):
        preferences.content_type = "tv_show"

    if re.search(
        r"\b(low-key|laid-back|chill|relaxing)\b", text
    ):
        if preferences.tone in ("unknown", "funny"):
            preferences.tone = "lighthearted and relaxed"

        preferences.mood = [
            mood for mood in preferences.mood
            if mood.casefold() not in (
                "low-key", "laid-back", "chill"
            )
        ]

    return preferences


def fallback_preferences(request: str) -> UserPreferences:
    """Provide a conservative fallback when LLM parsing fails."""

    return apply_explicit_preferences(
        request, UserPreferences()
    )


def extract_preferences(request: str) -> UserPreferences:
    """Extract preferences, with fallback for malformed LLM output."""

    try:
        response = preference_chain.invoke({
            "request": request,
        })

        preferences = UserPreferences.model_validate(
            json.loads(response.content)
        )

    except (
        json.JSONDecodeError,
        ValidationError,
        ValueError,
        ResponseError,
    ) as error:
        print(
            "\nWarning: Preference extraction failed. "
            "Using basic explicit-constraint parsing."
        )
        print(f"Details: {error}")
        preferences = fallback_preferences(request)

    return apply_explicit_preferences(request, preferences)


# TMDB client

def tmdb_get(endpoint: str, params=None) -> dict:
    """Retrieve data from TMDB."""

    if not TMDB_TOKEN:
        raise ValueError("TMDB token missing from .env")

    response = requests.get(
        TMDB_URL + endpoint,
        headers={
            "Authorization": f"Bearer {TMDB_TOKEN}",
            "accept": "application/json",
        },
        params=params,
        timeout=20,
    )
    response.raise_for_status()
    return response.json()


def get_genres(media_type: str) -> dict[str, int]:
    """Retrieve supported TMDB genres."""

    data = tmdb_get(f"/genre/{media_type}/list")

    return {
        item["name"].casefold(): item["id"]
        for item in data.get("genres", [])
    }


def genre_filter(
    preferences: UserPreferences,
    media_type: str,
) -> list[int] | None:
    """Translate genres into TMDB filters."""

    available = get_genres(media_type)
    names = list(preferences.genres)

    if preferences.animation_preference != "any":
        names.append("animation")

    resolved = []

    for name in names:
        name = GENRE_ALIASES.get(
            name.casefold(), name.casefold()
        )

        if name in available:
            resolved.append(available[name])

        elif media_type == "tv" and name == "romance":
            # TMDB has no dedicated TV romance genre.
            continue

        else:
            return None

    return list(dict.fromkeys(resolved))


def format_title(item: dict, media_type: str) -> dict:
    """Normalize a movie or TV result."""

    movie = media_type == "movie"

    return {
        "tmdb_id": item["id"],
        "media_type": media_type,
        "title": (
            item.get("title", "")
            if movie else item.get("name", "")
        ),
        "release_date": (
            item.get("release_date")
            if movie else item.get("first_air_date")
        ) or "",
        "overview": item.get("overview") or "",
        "genre_ids": item.get("genre_ids") or [],
        "original_language": item.get("original_language", ""),
        "vote_average": item.get("vote_average") or 0,
        "vote_count": item.get("vote_count") or 0,
    }


def discover_titles(
    preferences: UserPreferences,
) -> list[dict]:
    """Discover catalogue titles using supported filters."""

    media_types = (
        ["movie", "tv"]
        if preferences.content_type == "either"
        else [
            "movie" if preferences.content_type == "movie"
            else "tv"
        ]
    )

    candidates = []

    for media_type in media_types:
        genres = genre_filter(preferences, media_type)

        if genres is None:
            continue

        params = {
            "sort_by": "popularity.desc",
            "include_adult": "false",
            "language": "en-US",
        }

        if genres:
            params["with_genres"] = ",".join(
                str(genre_id) for genre_id in genres
            )

        if preferences.animation_preference == "anime":
            params["with_original_language"] = "ja"

        for page in range(1, DISCOVERY_PAGES + 1):
            data = tmdb_get(
                f"/discover/{media_type}",
                {**params, "page": page},
            )

            for item in data.get("results", []):
                if isinstance(item.get("id"), int):
                    candidate = format_title(item, media_type)

                    if candidate["title"]:
                        candidates.append(candidate)

    return candidates


def actor_titles(
    preferences: UserPreferences,
) -> list[dict]:
    """Retrieve matching credits for one requested actor."""

    name = preferences.actors[0]

    people = tmdb_get(
        "/search/person", {"query": name}
    ).get("results", [])

    matches = [
        person for person in people
        if person.get("name", "").casefold() == name.casefold()
    ]

    if not matches:
        return []

    actor = max(
        matches,
        key=lambda item: item.get("popularity", 0),
    )

    data = tmdb_get(
        f"/person/{actor['id']}/combined_credits"
    )

    candidates = []
    genre_cache = {}

    for item in data.get("cast", []):
        media_type = item.get("media_type")

        if media_type not in ("movie", "tv"):
            continue

        if not isinstance(item.get("id"), int):
            continue

        if (
            preferences.content_type == "movie"
            and media_type != "movie"
        ):
            continue

        if (
            preferences.content_type == "tv_show"
            and media_type != "tv"
        ):
            continue

        if media_type == "tv" and any(
            genre in (10767, 10764)
            for genre in (item.get("genre_ids") or [])
        ):
            continue

        if media_type not in genre_cache:
            genre_cache[media_type] = genre_filter(
                preferences, media_type
            )

        required = genre_cache[media_type]

        if required is None:
            continue

        if not all(
            genre in (item.get("genre_ids") or [])
            for genre in required
        ):
            continue

        if (
            preferences.animation_preference == "anime"
            and item.get("original_language") != "ja"
        ):
            continue

        candidate = format_title(item, media_type)

        if candidate["title"]:
            candidates.append(candidate)

    return candidates


# Deterministic ranking

TONE_KEYWORDS = {
    "funny": {
        "comedy", "funny", "humor", "humour",
        "hilarious", "witty", "lighthearted",
    },
    "relaxed": {
        "relaxing", "gentle", "quiet", "charming",
        "heartwarming", "cozy", "peaceful",
        "lighthearted", "slice of life",
    },
    "sad": {
        "grief", "loss", "tragedy", "heartbreaking",
        "melancholy", "mourning", "sorrow",
    },
}


def keyword_matches(text: str, keywords: set[str]) -> int:
    """Count distinct whole-word or phrase matches."""

    text = text.casefold()

    return sum(
        bool(re.search(
            rf"\b{re.escape(keyword)}\b", text
        ))
        for keyword in keywords
    )


def score_candidate(
    candidate: dict,
    preferences: UserPreferences,
) -> tuple[float, list[str]]:
    """Score available evidence without inventing metadata."""

    score = 0.0
    evidence = []

    genre_map = get_genres_cached(candidate["media_type"])

    matched_genres = [
        genre
        for genre in preferences.genres
        if genre_map.get(genre) in candidate["genre_ids"]
    ]

    if matched_genres:
        score += 5 * len(matched_genres)
        evidence.append(
            "TMDB genres: " + ", ".join(matched_genres)
        )

    overview = candidate["overview"]

    for theme in preferences.themes:
        words = set(re.findall(
            r"[a-z]{3,}", theme.casefold()
        ))

        matches = keyword_matches(overview, words)

        if matches:
            score += 3 * matches
            evidence.append(
                f"Synopsis mentions theme: {theme}"
            )

    tone = preferences.tone.casefold()

    tone_groups = set()

    if any(word in tone for word in ("funny", "humor", "comedic")):
        tone_groups.add("funny")

    if any(word in tone for word in (
        "relax", "light", "chill", "low-key", "gentle"
    )):
        tone_groups.add("relaxed")

    if any(word in tone for word in (
        "sad", "melanchol", "tragic"
    )):
        tone_groups.add("sad")

    for group in tone_groups:
        matches = keyword_matches(
            overview, TONE_KEYWORDS[group]
        )

        if matches:
            score += min(matches, 3)
            evidence.append(
                f"Synopsis has {group}-related wording"
            )

    # Ratings are a weak tie-breaker, not a relevance signal.
    if candidate["vote_count"] >= 50:
        score += min(candidate["vote_average"], 10) / 100

    return score, evidence


_GENRE_CACHE = {}


def get_genres_cached(media_type: str) -> dict[str, int]:
    """Cache genre definitions for the current application run."""

    if media_type not in _GENRE_CACHE:
        _GENRE_CACHE[media_type] = get_genres(media_type)

    return _GENRE_CACHE[media_type]


def rank_titles(
    candidates: list[dict],
    preferences: UserPreferences,
) -> list[dict]:
    """Select the strongest catalogue-backed matches."""

    ranked = []

    for candidate in candidates:
        score, evidence = score_candidate(
            candidate, preferences
        )

        ranked.append({
            **candidate,
            "score": score,
            "evidence": evidence,
        })

    ranked.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    # Do not present ratings alone as relevance evidence.
    return [
        item for item in ranked
        if item["evidence"]
    ][:MAX_RECOMMENDATIONS]


# Curated character matching

def load_character_profiles() -> list[CharacterProfile]:
    """Read the optional character metadata catalogue."""

    if not CHARACTER_FILE.exists():
        return []

    with CHARACTER_FILE.open("r", encoding="utf-8") as file:
        records = json.load(file)

    return [
        CharacterProfile.model_validate(item)
        for item in records
    ]


def character_matches(
    preferences: UserPreferences,
) -> list[CharacterProfile]:
    """Match appearance and personality as independent traits."""

    request = " ".join(
        preferences.character_preferences
    ).casefold()

    requested_traits = {
        trait for trait in (
            "moody", "playful", "teasing", "guarded",
            "brooding", "reserved", "dramatic",
            "shy", "confident", "cheerful",
        )
        if re.search(rf"\b{trait}\b", request)
    }

    needs_blond = bool(re.search(
        r"\b(blond|blonde|fair-haired)\b", request
    ))

    needs_lead = bool(re.search(
        r"\b(hero|heroine|lead|protagonist)\b", request
    ))

    if not (requested_traits or needs_blond or needs_lead):
        return []

    results = []

    for profile in load_character_profiles():
        if (
            preferences.content_type == "movie"
            and profile.media_type != "movie"
        ):
            continue

        if (
            preferences.content_type == "tv_show"
            and profile.media_type != "tv"
        ):
            continue

        if (
            preferences.animation_preference == "anime"
            and profile.animation != "anime"
        ):
            continue

        if not set(preferences.genres).issubset(
            {genre.casefold() for genre in profile.genres}
        ):
            continue

        if needs_blond and profile.hair_color.casefold() not in (
            "blond", "blonde"
        ):
            continue

        if not requested_traits.issubset(
            {trait.casefold() for trait in profile.traits}
        ):
            continue

        if needs_lead and not (
            {"hero", "heroine", "lead", "protagonist"}
            & {role.casefold() for role in profile.roles}
        ):
            continue

        results.append(profile)

    return results


def resolve_character_titles(
    preferences: UserPreferences,
) -> list[dict]:
    """Resolve matched character profiles to TMDB titles."""

    results = []
    seen = set()

    for profile in character_matches(preferences):
        field = (
            "title" if profile.media_type == "movie"
            else "name"
        )

        data = tmdb_get(
            f"/search/{profile.media_type}",
            {"query": profile.title},
        )

        def normalized(value):
            return re.sub(
                r"[^a-z0-9]", "", value.casefold()
            )

        match = next(
            (
                item for item in data.get("results", [])
                if normalized(item.get(field, ""))
                == normalized(profile.title)
            ),
            None,
        )

        if match is None:
            continue

        candidate = format_title(
            match, profile.media_type
        )

        key = (
            candidate["tmdb_id"],
            candidate["media_type"],
        )

        if key in seen:
            continue

        seen.add(key)

        candidate["evidence"] = [
            f"Curated character: {profile.character}",
            f"Hair: {profile.hair_color}",
            "Traits: " + ", ".join(profile.traits),
        ]

        results.append(candidate)

        if len(results) >= MAX_RECOMMENDATIONS:
            break

    return results


# Command-line interface

def display_recommendations(results: list[dict]) -> None:
    """Print catalogue-backed recommendations."""

    print("\n--- LazyMovie Recommendations ---")

    if not results:
        print("No sufficiently supported matches found.")
        return

    for index, item in enumerate(results, 1):
        year = item["release_date"][:4] or "Unknown"

        print(f"\n{index}. {item['title']} ({year})")

        for detail in item["evidence"]:
            print(f"   {detail}")

        print(
            "   TMDB: "
            f"https://www.themoviedb.org/"
            f"{item['media_type']}/{item['tmdb_id']}"
        )


def main() -> None:
    """Run the recommendation pipeline and measure latency."""

    request = input(
        "What would you like to watch? "
    ).strip()

    if not request:
        print("Please enter a viewing request.")
        return

    timings = {}
    start_total = perf_counter()

    try:
        start = perf_counter()
        preferences = extract_preferences(request)

        timings["Preference extraction"] = (
            perf_counter() - start
        )

        print("\n--- Extracted Preferences ---")
        print(json.dumps(
            preferences.model_dump(), indent=2
        ))

        if preferences.exclusions:
            print(
                "\nExclusions require independent "
                "content verification."
            )
            return

        if len(preferences.actors) > 1:
            print("Multiple-actor search is unsupported.")
            return

        start = perf_counter()

        if preferences.character_preferences:
            results = resolve_character_titles(preferences)
            timings["Character lookup"] = (
                perf_counter() - start
            )

            display_recommendations(results)

            if not results:
                print(
                    "\nThe curated character catalogue "
                    "has limited coverage."
                )

            return

        candidates = (
            actor_titles(preferences)
            if preferences.actors
            else discover_titles(preferences)
        )

        candidates = list({
            (item["tmdb_id"], item["media_type"]): item
            for item in candidates
        }.values())

        timings["TMDB retrieval"] = (
            perf_counter() - start
        )

        print(
            f"\nRetrieved {len(candidates)} "
            "TMDB candidates."
        )

        start = perf_counter()
        results = rank_titles(
            candidates, preferences
        )
        timings["Python ranking"] = (
            perf_counter() - start
        )

        display_recommendations(results)

        print(
            "\nTone and themes are estimated from "
            "catalogue metadata, not verified."
        )
        print(
            "Streaming availability is not verified."
        )

    finally:
        timings["Total"] = (
            perf_counter() - start_total
        )

        print("\n--- Performance ---")

        for stage, seconds in timings.items():
            print(
                f"{stage:<23} {seconds:>7.2f} s"
            )


if __name__ == "__main__":
    try:
        main()

    except requests.RequestException as error:
        print(f"\nTMDB error: {error}")

    except ResponseError as error:
        print(f"\nOllama error: {error}")

    except (
        ValidationError, ValueError, TypeError
    ) as error:
        print(f"\nProcessing error: {error}")

    except OSError as error:
        print(f"\nFile error: {error}")
