
"""LazyMovie: LLM-planned, TMDB-grounded movie and TV recommendations."""

import json
import math
import os
import re
from datetime import date
from pathlib import Path
from time import perf_counter
from typing import Literal

import httpx
import requests
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from ollama import ResponseError, embed
from pydantic import BaseModel, Field, ValidationError, field_validator


# Configuration

load_dotenv(override=True)

TMDB_URL = "https://api.themoviedb.org/3"
TMDB_TOKEN = os.getenv("TMDB_READ_ACCESS_TOKEN")
CHARACTER_FILE = Path(__file__).with_name("character_profiles.json")

MODEL_NAME = "qwen3:4b"
EMBED_MODEL = "nomic-embed-text"
# Set LAZYMOVIE_EMBEDDINGS=0 to rank by keyword matching only.
USE_EMBEDDINGS = os.getenv("LAZYMOVIE_EMBEDDINGS", "1") != "0"
PLOT_WEIGHT = 8
# Similarity thresholds for weak and strong plot matches.
SIM_WEAK, SIM_STRONG = 0.42, 0.60
PLOT_CLOSE, PLOT_GOOD = 0.58, 0.52  # raw similarity needed for each label
EMBED_CACHE = Path(__file__).with_name(".cache") / "embeddings.json"
# Format words describe movie vs TV (handled by filters), not the plot.
FORMAT_WORDS = re.compile(
    r"\b(tv|television|shows?|series|movies?|films?|episodes?|seasons?)\b",
    re.IGNORECASE,
)
MAX_RECOMMENDATIONS = 3
DISCOVERY_PAGES = 2
MAX_KEYWORDS = 3
MAX_ROUNDS = 6

# Talk shows, reality TV and news rarely suit "something to watch".
TV_NOISE_GENRES = {10767: "talk", 10764: "reality", 10763: "news"}


# Search plan

def _as_list(value):
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return value
    return [
        item.strip() for item in value
        if isinstance(item, str) and item.strip()
    ]


def _as_text(value):
    if not isinstance(value, str):
        return None
    value = value.strip()
    if value.casefold() in ("", "null", "none", "unknown", "any"):
        return None
    return value


class SearchPlan(BaseModel):
    """What the LLM wants searched, before validation against TMDB."""

    summary: str = ""
    question: str | None = None
    media: list[Literal["movie", "tv"]] = Field(
        default_factory=lambda: ["movie", "tv"]
    )
    genres: list[str] = Field(default_factory=list)
    exclude_genres: list[str] = Field(default_factory=list)
    language: str | None = None
    released_after: str | None = None
    released_before: str | None = None
    actor: str | None = None
    keywords: list[str] = Field(default_factory=list)
    synopsis_words: list[str] = Field(default_factory=list)
    character_traits: list[str] = Field(default_factory=list)

    @field_validator(
        "genres", "exclude_genres", "keywords",
        "synopsis_words", "character_traits",
        mode="before",
    )
    @classmethod
    def lists(cls, value):
        return _as_list(value)

    @field_validator("media", mode="before")
    @classmethod
    def media_types(cls, value):
        aliases = {
            "movies": "movie", "film": "movie", "films": "movie",
            "tv_show": "tv", "show": "tv", "shows": "tv",
            "series": "tv",
        }
        media = []
        for item in _as_list(value):
            item = aliases.get(item.casefold(), item.casefold())
            if item in ("movie", "tv") and item not in media:
                media.append(item)
        return media or ["movie", "tv"]

    @field_validator(
        "question", "language", "actor",
        "released_after", "released_before",
        mode="before",
    )
    @classmethod
    def text(cls, value):
        return _as_text(value)

    @field_validator("summary", mode="before")
    @classmethod
    def summary_text(cls, value):
        return _as_text(value) or ""

    @field_validator("language", mode="after")
    @classmethod
    def language_code(cls, value):
        if value and re.fullmatch(r"[a-z]{2}", value.casefold()):
            return value.casefold()
        return None

    @field_validator("released_after", "released_before", mode="after")
    @classmethod
    def iso_date(cls, value):
        if not value:
            return None
        if re.fullmatch(r"\d{4}", value):
            value += "-01-01"
        try:
            return date.fromisoformat(value).isoformat()
        except ValueError:
            return None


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


_GENRES = {}


def tmdb_genres(media_type: str) -> list[dict]:
    """TMDB's genre list for movies or TV, cached per run."""

    if media_type not in _GENRES:
        _GENRES[media_type] = tmdb_get(
            f"/genre/{media_type}/list"
        ).get("genres", [])
    return _GENRES[media_type]


def genre_lookup(media_type: str) -> dict[str, int]:
    """Map genre names, including halves of merged TV genres, to ids."""

    lookup = {}
    for genre in tmdb_genres(media_type):
        name = genre["name"].casefold()
        lookup[name] = genre["id"]
        for part in name.split(" & "):
            part = {"sci-fi": "science fiction"}.get(part, part)
            lookup.setdefault(part, genre["id"])
    lookup.setdefault("sci-fi", lookup.get("science fiction"))
    return {name: id_ for name, id_ in lookup.items() if id_}


def genre_names(media_type: str) -> dict[int, str]:
    return {g["id"]: g["name"] for g in tmdb_genres(media_type)}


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
        "popularity": item.get("popularity") or 0,
    }


# Planning with the LLM

llm = ChatOllama(
    model=MODEL_NAME,
    temperature=0.1,
    format="json",
    reasoning=False,
    num_predict=400,
    repeat_penalty=1.1,
)


def system_prompt() -> str:
    movie_genres = ", ".join(g["name"] for g in tmdb_genres("movie"))
    tv_genres = ", ".join(g["name"] for g in tmdb_genres("tv"))

    return f"""You plan searches of The Movie Database (TMDB) for a viewer.
Today is {date.today().isoformat()}.

Reply with one JSON object with these fields:
- summary: one short sentence describing what you are searching for.
- question: null, unless the request is too vague to search at all; then
  one short question for the viewer and leave the other fields empty.
- media: ["movie"], ["tv"] or ["movie", "tv"]. Use both unless the viewer
  says film/movie or show/series. Bollywood means movie.
- genres: genres the titles should have, using ONLY these names.
  Movie genres: {movie_genres}
  TV genres: {tv_genres}
- exclude_genres: genres to avoid, from the same lists. "Nothing scary" or
  "not too dark" means exclude Horror (and Thriller for "dark").
  "Live action" or "no anime/cartoons" means exclude Animation.
- language: two-letter original language, e.g. "hi" for Bollywood/Hindi,
  "ko" for Korean, "ja" for anime/Japanese; otherwise null.
- released_after / released_before: YYYY-MM-DD, or null unless the viewer
  mentions when. "Recent" or "new" means about the last two years; "90s"
  means 1990-01-01 to 1999-12-31.
- actor: one actor's full name if the viewer names one, else null.
- keywords: [] unless the viewer names a concrete subject or setting; then
  up to 3 TMDB-style tags, e.g. "new york city", "time travel", "heist".
  Never moods or genres.
- synopsis_words: 3-6 single words a matching plot summary would likely
  contain, reflecting the mood, e.g. tense -> suspense, danger, survival.
- character_traits: single words describing a wanted character, e.g.
  "blond", "moody", "lead"; [] if none.

Never name specific titles. Only include constraints the viewer asked for
or clearly implied.

Example: "a funny Korean show from the last few years, nothing too sad"
{{"summary": "Recent Korean comedy series that is light rather than sad",
 "question": null, "media": ["tv"], "genres": ["Comedy"],
 "exclude_genres": [], "language": "ko",
 "released_after": "{date.today().year - 3}-01-01", "released_before": null,
 "actor": null, "keywords": [],
 "synopsis_words": ["funny", "quirky", "heartwarming", "friendship"],
 "character_traits": []}}"""


TIME_WORDS = re.compile(
    r"\d|\b(recent|recently|new|newer|newest|latest|old|older|classic"
    r"|year|years|decade|decades|century|era|today|current|modern"
    r"|vintage|retro)\b",
    re.IGNORECASE,
)


def ask_llm(messages: list[tuple[str, str]], viewer_text: str) -> SearchPlan:
    """Get a plan from the LLM, falling back to a plain-text search."""

    try:
        response = llm.invoke(messages)
        plan = SearchPlan.model_validate(json.loads(response.content))

        if not TIME_WORDS.search(viewer_text):
            plan.released_after = plan.released_before = None

        return plan

    except (json.JSONDecodeError, ValidationError, ValueError) as error:
        print(f"\nWarning: could not read the LLM's plan ({error}).")
        request = next(
            text for role, text in messages if role == "human"
        )
        return SearchPlan(
            summary=request,
            synopsis_words=re.findall(r"[a-z]{4,}", request.casefold()),
        )


# Turning the plan into a TMDB search

def resolve_genres(names: list[str], media_type: str) -> tuple[list[int], list[str]]:
    """Return (TMDB ids, names TMDB doesn't have for this media type)."""

    lookup = genre_lookup(media_type)
    ids, missing = [], []
    for name in names:
        id_ = lookup.get(name.casefold())
        if id_:
            if id_ not in ids:
                ids.append(id_)
        else:
            missing.append(name)
    return ids, missing


def resolve_keywords(words: list[str]) -> list[dict]:
    """Find each keyword in TMDB's keyword list so it matches real tags."""

    found = []
    for word in words[:MAX_KEYWORDS]:
        results = tmdb_get(
            "/search/keyword", {"query": word}
        ).get("results", [])
        exact = [
            k for k in results
            if k["name"].casefold() == word.casefold()
        ]
        if exact or results:
            found.append((exact or results)[0])
    return found


def fallback_keywords(text: str) -> list[str]:
    """TMDB keywords that exactly match the viewer's own words."""

    phrases = [text.strip()] + [
        word for word in re.findall(r"[a-z][a-z-]{3,}", text.casefold())
        if word not in {"something", "anything", "movie", "movies", "show",
                        "shows", "series", "film", "films", "watch", "want"}
    ]
    found = []
    for phrase in dict.fromkeys(phrases):
        results = tmdb_get(
            "/search/keyword", {"query": phrase}
        ).get("results", [])
        match = next(
            (k["name"] for k in results
             if k["name"].casefold() == phrase.casefold()),
            None,
        )
        if match and match not in found:
            found.append(match)
        if len(found) >= MAX_KEYWORDS:
            break
    return found


def resolve_actor(name: str) -> dict | None:
    people = tmdb_get(
        "/search/person", {"query": name}
    ).get("results", [])
    actors = [
        p for p in people
        if p.get("known_for_department") == "Acting"
    ] or people
    return max(actors, key=lambda p: p.get("popularity", 0), default=None)


def build_search(plan: SearchPlan) -> dict:
    """Validate the plan against TMDB and turn it into concrete filters."""

    search = {
        "media": plan.media,
        "keywords": resolve_keywords(plan.keywords),
        "actor": resolve_actor(plan.actor) if plan.actor else None,
        "by_media": {},
        "dropped": [],
    }

    for media_type in plan.media:
        genres, missing = resolve_genres(plan.genres, media_type)
        excluded, _ = resolve_genres(plan.exclude_genres, media_type)
        if media_type == "tv":
            excluded += [
                id_ for id_ in TV_NOISE_GENRES if id_ not in genres
            ]
        search["by_media"][media_type] = {
            "genres": genres,
            "excluded": [id_ for id_ in excluded if id_ not in genres],
        }
        search["dropped"] += [
            f"{name} ({media_type})" for name in missing
        ]

    return search


def date_range(plan: SearchPlan) -> tuple[str | None, str]:
    """Never recommend titles that haven't been released yet."""

    today = date.today().isoformat()
    before = min(plan.released_before or today, today)
    return plan.released_after, before


def discover(plan: SearchPlan, search: dict) -> list[dict]:
    """Run TMDB discover with the validated filters."""

    after, before = date_range(plan)
    candidates = []

    for media_type in search["media"]:
        filters = search["by_media"][media_type]
        date_field = (
            "primary_release_date" if media_type == "movie"
            else "first_air_date"
        )
        params = {
            "sort_by": "popularity.desc",
            "include_adult": "false",
            "language": "en-US",
            "vote_count.gte": 10,
            f"{date_field}.lte": before,
        }
        if after:
            params[f"{date_field}.gte"] = after
        if filters["genres"]:
            # Any of the genres; ranking rewards titles with more of them.
            params["with_genres"] = "|".join(map(str, filters["genres"]))
        if filters["excluded"]:
            params["without_genres"] = ",".join(map(str, filters["excluded"]))
        if plan.language:
            params["with_original_language"] = plan.language
        if search["keywords"]:
            params["with_keywords"] = "|".join(
                str(k["id"]) for k in search["keywords"]
            )

        for page in range(1, DISCOVERY_PAGES + 1):
            data = tmdb_get(
                f"/discover/{media_type}", {**params, "page": page}
            )
            for item in data.get("results", []):
                if isinstance(item.get("id"), int):
                    candidate = format_title(item, media_type)
                    if candidate["title"]:
                        candidates.append(candidate)
            if page >= data.get("total_pages", 0):
                break

    return candidates


def actor_credits(plan: SearchPlan, search: dict) -> list[dict]:
    """An actor's credits, filtered the same way discover would."""

    actor = search["actor"]
    if not actor:
        return []

    after, before = date_range(plan)
    data = tmdb_get(f"/person/{actor['id']}/combined_credits")
    candidates = []

    for item in data.get("cast", []):
        media_type = item.get("media_type")
        if media_type not in search["media"]:
            continue
        if not isinstance(item.get("id"), int):
            continue
        # Skip cameos, voice parts and talk-show guest spots.
        if media_type == "movie" and item.get("order", 99) > 5:
            continue
        if media_type == "tv" and (item.get("episode_count") or 0) < 3:
            continue
        if "voice" in (item.get("character") or "").casefold():
            continue
        # Skip shorts, featurettes, TV movies and documentaries.
        if (item.get("vote_count") or 0) < 50:
            continue
        if set(item.get("genre_ids") or []) & {10770, 99} - set(
            search["by_media"][media_type]["genres"]
        ):
            continue

        candidate = format_title(item, media_type)
        filters = search["by_media"][media_type]
        genres = set(candidate["genre_ids"])
        released = candidate["release_date"]

        if not candidate["title"] or not released:
            continue
        if filters["genres"] and not genres & set(filters["genres"]):
            continue
        if genres & set(filters["excluded"]):
            continue
        if plan.language and candidate["original_language"] != plan.language:
            continue
        if released > before or (after and released < after):
            continue

        candidates.append(candidate)

    return candidates


# Ranking

def word_hits(text: str, words: list[str]) -> list[str]:
    text = text.casefold()
    return [
        word for word in words
        if re.search(rf"\b{re.escape(word.casefold())}", text)
    ]


def cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    norm = math.sqrt(sum(a * a for a in left) * sum(b * b for b in right))
    return dot / norm if norm else 0.0


_embed_cache: dict[str, list[float]] | None = None


def load_embed_cache() -> dict[str, list[float]]:
    global _embed_cache
    if _embed_cache is None:
        try:
            _embed_cache = json.loads(EMBED_CACHE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _embed_cache = {}
    return _embed_cache


def save_embed_cache() -> None:
    try:
        EMBED_CACHE.parent.mkdir(exist_ok=True)
        EMBED_CACHE.write_text(json.dumps(_embed_cache), encoding="utf-8")
    except OSError:
        pass  # A cache that can't be written just means slower searches.


def plot_vectors(candidates: list[dict]) -> list[list[float]]:
    """Embeddings of each candidate's plot, reusing ones saved earlier."""

    cache = load_embed_cache()
    keys = [
        f"{c['media_type']}:{c['tmdb_id']}:{hash_text(c['overview'])}"
        for c in candidates
    ]
    missing = [i for i, key in enumerate(keys) if key not in cache]

    if missing:
        texts = [
            f"search_document: {candidates[i]['title']}. "
            f"{candidates[i]['overview']}"
            for i in missing
        ]
        vectors = embed(model=EMBED_MODEL, input=texts)["embeddings"]
        for i, vector in zip(missing, vectors):
            cache[keys[i]] = [round(x, 5) for x in vector]
        save_embed_cache()

    return [cache[key] for key in keys]


def hash_text(text: str) -> str:
    """Short, stable fingerprint so a changed plot gets a new embedding."""

    return format(sum(ord(ch) * (i + 1) for i, ch in enumerate(text)) % 10**8, "x")


def plot_scores(
    query: str, candidates: list[dict]
) -> list[tuple[float, float]] | None:
    """How closely each plot matches the request in meaning, 0-1."""

    if not USE_EMBEDDINGS or not candidates:
        return None

    query = re.sub(r"\s+", " ", FORMAT_WORDS.sub(" ", query)).strip()
    try:
        query_vector = embed(
            model=EMBED_MODEL, input=[f"search_query: {query}"]
        )["embeddings"][0]
        vectors = plot_vectors(candidates)
    except (ResponseError, httpx.HTTPError, OSError) as error:
        print(
            f"  (plot matching unavailable, using keywords: {error}. "
            f"Run `ollama pull {EMBED_MODEL}` to enable it.)"
        )
        return None

    similarity = [cosine(query_vector, v) for v in vectors]
    low, high = min(similarity), max(similarity)
    spread = high - low

    scores = []
    for sim in similarity:
        relative = (sim - low) / spread if spread else 0.0
        absolute = min(max((sim - SIM_WEAK) / (SIM_STRONG - SIM_WEAK), 0), 1)
        scores.append((0.5 * relative + 0.5 * absolute, sim))
    return scores


def rank_titles(
    candidates: list[dict],
    plan: SearchPlan,
    search: dict,
    seen: set[tuple[int, str]],
    query: str,
) -> list[dict]:
    """Rank candidates by genre fit and how closely their plots match."""

    unique = list({
        (c["tmdb_id"], c["media_type"]): c for c in candidates
        if (c["tmdb_id"], c["media_type"]) not in seen
    }.values())
    plots = plot_scores(query, unique)
    ranked = []

    for index, candidate in enumerate(unique):
        media_type = candidate["media_type"]
        names = genre_names(media_type)
        wanted = search["by_media"][media_type]["genres"]
        matched_genres = [
            names[id_] for id_ in wanted if id_ in candidate["genre_ids"]
        ]
        matched_words = word_hits(
            candidate["overview"], plan.synopsis_words
        )

        evidence = []
        if matched_genres:
            evidence.append("Genres: " + ", ".join(matched_genres))
        plot, similarity = plots[index] if plots else (0.0, 0.0)
        if plots and similarity >= PLOT_CLOSE:
            evidence.append("Plot closely matches your request")
        elif plots and similarity >= PLOT_GOOD:
            evidence.append("Plot is a good match for your request")
        if matched_words:
            evidence.append(
                "Synopsis mentions: " + ", ".join(matched_words)
            )
        if search["actor"]:
            evidence.append(f"Stars {search['actor']['name']}")

        score = (
            5 * len(matched_genres)
            + PLOT_WEIGHT * plot
            + (1 if plots else 2) * len(matched_words)
            + min(candidate["vote_average"], 10) / 10
            + min(candidate["popularity"], 100) / 100
        )
        ranked.append({**candidate, "score": score, "evidence": evidence})

    ranked.sort(key=lambda item: item["score"], reverse=True)
    return ranked[:MAX_RECOMMENDATIONS]


# Curated character matching

def load_character_profiles() -> list[CharacterProfile]:
    """Read the optional character metadata catalogue."""

    if not CHARACTER_FILE.exists():
        return []

    with CHARACTER_FILE.open("r", encoding="utf-8") as file:
        records = json.load(file)

    return [CharacterProfile.model_validate(item) for item in records]


def character_titles(plan: SearchPlan) -> list[dict]:
    """Titles whose curated characters have every requested trait."""

    wanted = {trait.casefold() for trait in plan.character_traits}
    results = []

    for profile in load_character_profiles():
        if profile.media_type not in plan.media:
            continue

        known = {
            *(t.casefold() for t in profile.traits),
            *(r.casefold() for r in profile.roles),
            profile.hair_color.casefold(),
        }
        if "blonde" in known:
            known.add("blond")
        if not wanted <= known:
            continue

        field = "title" if profile.media_type == "movie" else "name"
        data = tmdb_get(
            f"/search/{profile.media_type}", {"query": profile.title}
        )
        match = next(
            (
                item for item in data.get("results", [])
                if item.get(field, "").casefold() == profile.title.casefold()
            ),
            None,
        )
        if match is None:
            continue

        candidate = format_title(match, profile.media_type)
        candidate["evidence"] = [
            f"Curated character: {profile.character}",
            "Traits: " + ", ".join(profile.traits),
        ]
        results.append(candidate)

        if len(results) >= MAX_RECOMMENDATIONS:
            break

    return results


# Command-line interface

def has_filters(plan: SearchPlan) -> bool:
    """Whether the plan gives TMDB anything to search on."""

    return any((
        plan.genres, plan.exclude_genres, plan.language, plan.actor,
        plan.keywords, plan.released_after, plan.released_before,
        plan.character_traits,
    ))


def describe_search(plan: SearchPlan, search: dict) -> None:
    """Show what the LLM decided, so the viewer can correct it."""

    print(f"\nSearching for: {plan.summary or '(no summary)'}")

    parts = ["media: " + " + ".join(plan.media)]
    for media_type in plan.media:
        names = genre_names(media_type)
        filters = search["by_media"][media_type]
        if filters["genres"]:
            parts.append(
                f"{media_type} genres: "
                + ", ".join(names[i] for i in filters["genres"])
            )
        shown = [
            names[i] for i in filters["excluded"]
            if i not in TV_NOISE_GENRES
        ]
        if shown:
            parts.append(f"{media_type} excluding: " + ", ".join(shown))
    if plan.language:
        parts.append(f"language: {plan.language}")
    if plan.released_after or plan.released_before:
        parts.append(
            f"released: {plan.released_after or '…'} to "
            f"{plan.released_before or 'now'}"
        )
    if search["actor"]:
        parts.append(f"actor: {search['actor']['name']}")
    elif plan.actor:
        parts.append(f"actor: {plan.actor} (not found on TMDB)")
    if search["keywords"]:
        parts.append(
            "keywords: " + ", ".join(k["name"] for k in search["keywords"])
        )
    if plan.character_traits:
        parts.append("character: " + ", ".join(plan.character_traits))
    if search["dropped"]:
        parts.append("ignored genres: " + ", ".join(search["dropped"]))

    for part in parts:
        print(f"  {part}")


def display_recommendations(results: list[dict]) -> None:
    """Print catalogue-backed recommendations."""

    print("\n--- LazyMovie Recommendations ---")

    for index, item in enumerate(results, 1):
        year = item["release_date"][:4] or "Unknown"
        print(f"\n{index}. {item['title']} ({year})")
        for detail in item["evidence"]:
            print(f"   {detail}")
        print(
            "   TMDB: https://www.themoviedb.org/"
            f"{item['media_type']}/{item['tmdb_id']}"
        )


def search_titles(
    plan: SearchPlan, seen: set[tuple[int, str]], query: str
) -> tuple[list[dict], dict]:
    search = build_search(plan)
    describe_search(plan, search)

    if plan.character_traits and CHARACTER_FILE.exists():
        results = character_titles(plan)
        if results:
            return results, search

    candidates = (
        actor_credits(plan, search)
        if search["actor"]
        else discover(plan, search)
    )

    # Keywords can be too narrow; retry without them before giving up.
    if not candidates and search["keywords"] and not search["actor"]:
        print("  (no matches with those keywords; retrying without them)")
        search["keywords"] = []
        candidates = discover(plan, search)

    return rank_titles(candidates, plan, search, seen, query), search


def main() -> None:
    """Plan, search, show results, then refine from the viewer's feedback."""

    request = input("What would you like to watch? ").strip()
    if not request:
        print("Please enter a viewing request.")
        return

    messages = [("system", system_prompt()), ("human", request)]
    viewer_text = request
    seen: set[tuple[int, str]] = set()

    for _ in range(MAX_ROUNDS):
        start = perf_counter()
        plan = ask_llm(messages, viewer_text)

        planning = perf_counter() - start
        messages.append(("ai", plan.model_dump_json()))

        if not plan.question and not has_filters(plan):
            # Fall back to TMDB's own keyword tags for the viewer's words.
            found = fallback_keywords(viewer_text)
            if not found:
                print(
                    "\nI couldn't turn that into a search. Try describing a "
                    "genre, mood, actor or setting, e.g. \"a cozy mystery "
                    "show\"."
                )
                return
            plan.keywords = found
            plan.summary = "Titles TMDB tags with: " + ", ".join(found)

        if plan.question:
            answer = input(f"\n{plan.question} ").strip()
            if not answer:
                return
            viewer_text += ". " + answer
            messages = [("system", system_prompt()), ("human", viewer_text)]
            continue

        start = perf_counter()
        results, _ = search_titles(plan, seen, viewer_text)
        searching = perf_counter() - start

        if not results:
            print("\nNo matches for that search.")
            messages.append((
                "human",
                "That search found no titles. Loosen the least important "
                "constraint, or if you can't tell which, set question.",
            ))
            continue

        display_recommendations(results)
        seen |= {(r["tmdb_id"], r["media_type"]) for r in results}
        print(
            f"\n(LLM {planning:.1f} s, TMDB {searching:.1f} s. "
            "Streaming availability is not checked.)"
        )

        feedback = input(
            "\nNot quite right? Say what to change, or press Enter to finish: "
        ).strip()
        if not feedback:
            return

        viewer_text += ". Also: " + feedback
        messages = [("system", system_prompt()), ("human", viewer_text)]

    print("\nLet's stop here. Try a new request with more detail.")


if __name__ == "__main__":
    try:
        main()

    except (KeyboardInterrupt, EOFError):
        print()

    except requests.RequestException as error:
        print(f"\nTMDB error: {error}")

    except ResponseError as error:
        print(f"\nOllama error: {error}")

    except httpx.ConnectError:
        print(
            "\nCan't reach Ollama. Start the Ollama app "
            "(or run `ollama serve`) and try again."
        )

    except OSError as error:
        print(f"\nFile error: {error}")
