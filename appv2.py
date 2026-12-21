"""LazyMovie: local-LLM-guided, TMDB-grounded recommendations."""

import json
import math
import os
import re
from pathlib import Path
from time import perf_counter

import requests
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from ollama import ResponseError, embed

load_dotenv(override=True)

TMDB_URL = "https://api.themoviedb.org/3"
TMDB_TOKEN = os.getenv("TMDB_READ_ACCESS_TOKEN")
LLM_NAME = "qwen3:4b"
EMBED_MODEL = "embeddinggemma"
USE_EMBEDDINGS = os.getenv("LAZYMOVIE_EMBEDDINGS", "0") == "1"
USE_EXPLANATIONS = os.getenv("LAZYMOVIE_EXPLAIN", "1") == "1"
CHARACTER_FILE = Path(__file__).with_name("character_profiles.json")

llm = ChatOllama(
    model=LLM_NAME, temperature=0.2, reasoning=False,
    num_predict=180, repeat_penalty=1.2,
)

GENRES = {
    "comedy": r"\b(funny|fun|comedy|comedic|hilarious|humorous)\b",
    "romance": r"\b(romance|romantic|romcom|love story)\b",
    "action": r"\b(action|fight scenes)\b",
    "horror": r"\b(horror|scary|terrifying)\b",
    "thriller": r"\b(thriller|suspense|suspenseful)\b",
    "drama": r"\bdrama\b",
    "documentary": r"\bdocumentar(?:y|ies)\b",
    "science fiction": r"\b(sci.?fi|science fiction)\b",
    "fantasy": r"\bfantasy\b",
}


def tmdb_get(path, params=None):
    """Return authenticated TMDB JSON without exposing credentials."""
    if not TMDB_TOKEN:
        raise ValueError("Set TMDB_READ_ACCESS_TOKEN in .env")
    response = requests.get(
        TMDB_URL + path,
        headers={"Authorization": f"Bearer {TMDB_TOKEN}"},
        params=params, timeout=20,
    )
    response.raise_for_status()
    return response.json()


def title_record(item, media_type):
    movie = media_type == "movie"
    return {
        "id": item["id"], "type": media_type,
        "title": item.get("title" if movie else "name", ""),
        "year": (item.get("release_date" if movie else "first_air_date") or "")[:4],
        "overview": (item.get("overview") or "")[:450],
        "genres": item.get("genre_ids") or [],
        "language": item.get("original_language", ""),
        "votes": item.get("vote_count") or 0,
    }


def interpret(request):
    """Allow free-form natural language; no JSON schema or parsing."""
    response = llm.invoke([
        ("system", """You are an expert entertainment search assistant.
Explain in one or two short sentences what this viewer is looking for.
Understand misspellings, national cinemas, genre, setting, tone, and
character preferences. Do not assume movie versus TV unless indicated.
If you know plausible film or show titles, add one final line beginning
'Titles worth checking:' followed by at most four titles separated by |.
These are search leads, not verified recommendations. Do not invent facts.
Do not output JSON."""),
        ("human", request),
    ])
    return str(response.content).strip()


def search_plan(request, interpretation):
    """Build deterministic API filters from explicit language and interpretation."""
    text = (request + " " + interpretation).casefold()
    raw = request.casefold()
    movie_words = bool(re.search(r"\b(movie|movies|film|films|cinema|bollywood)\b", raw))
    tv_words = bool(re.search(r"\b(tv|series|show|shows|episodes)\b", raw))
    media_types = ["movie", "tv"]
    if movie_words and not tv_words:
        media_types = ["movie"]
    elif tv_words and not movie_words:
        media_types = ["tv"]
    elif re.search(r"\b(bollywood|bollyood|hindi cinema)\b", text):
        media_types = ["movie"]

    language = None
    if re.search(r"\b(bollywood|bollyood|hindi (movie|film|cinema))\b", text):
        language = "hi"
    elif re.search(r"\b(anime|japanese animation)\b", raw):
        language = "ja"

    animation = bool(re.search(r"\b(anime|animated|animation)\b", raw))
    genres = [name for name, pattern in GENRES.items() if re.search(pattern, text)]
    if animation:
        genres.append("animation")
    genres = list(dict.fromkeys(genres))
    # The original request remains the authority for exclusions.
    exclusions = []
    if re.search(r"\b(no nudity|without nudity|no sex scenes)\b", raw):
        exclusions.append("sexual-content restrictions")
    if re.search(r"\b(no violence|without violence)\b", raw):
        exclusions.append("violence restrictions")

    title_leads = []
    for line in interpretation.splitlines():
        if line.casefold().startswith("titles worth checking:"):
            title_leads = [x.strip(" .\"'") for x in line.split(":", 1)[1].split("|") if x.strip()][:4]
    return {
        "media_types": media_types, "language": language,
        "genres": genres, "exclusions": exclusions,
        "title_leads": title_leads,
        "character_request": bool(re.search(r"\b(blond|blonde|hero|heroine|protagonist|brooding|moody)\b", raw)),
    }


def genre_maps(media_types):
    return {
        medium: {g["name"].casefold(): g["id"] for g in tmdb_get(f"/genre/{medium}/list").get("genres", [])}
        for medium in media_types
    }


def fetch_candidates(plan):
    """Collect discovery results and verify any LLM title leads against TMDB."""
    maps = genre_maps(plan["media_types"])
    candidates = {}
    for medium in plan["media_types"]:
        available = maps[medium]
        genre_ids = [available[g] for g in plan["genres"] if g in available]
        params = {"include_adult": "false", "sort_by": "popularity.desc", "language": "en-US"}
        if genre_ids:
            params["with_genres"] = ",".join(map(str, genre_ids))
        if plan["language"]:
            params["with_original_language"] = plan["language"]
        for page in (1, 2):
            for item in tmdb_get(f"/discover/{medium}", {**params, "page": page}).get("results", []):
                if isinstance(item.get("id"), int):
                    if medium == "tv" and set(item.get("genre_ids") or []) & {10767, 10764}:
                        continue
                    record = title_record(item, medium)
                    if record["title"]:
                        candidates[(record["type"], record["id"])] = record

    def normalize(value):
        return re.sub(r"[^a-z0-9]", "", value.casefold())

    for lead in plan["title_leads"]:
        for medium in plan["media_types"]:
            for item in tmdb_get(f"/search/{medium}", {"query": lead}).get("results", [])[:10]:
                record = title_record(item, medium)
                if normalize(record["title"]) != normalize(lead):
                    continue
                if medium == "tv" and set(record["genres"]) & {10767, 10764}:
                    continue
                if plan["language"] and record["language"] != plan["language"]:
                    continue
                required = [maps[medium][g] for g in plan["genres"] if g in maps[medium]]
                if not set(required).issubset(set(record["genres"])):
                    continue
                candidates[(medium, record["id"])] = record
                break
    return list(candidates.values()), maps


def curated_matches(request, plan):
    """Use local character annotations only when character evidence is needed."""
    if not plan["character_request"] or not CHARACTER_FILE.exists():
        return []
    with CHARACTER_FILE.open(encoding="utf-8") as handle:
        records = json.load(handle)
    text = request.casefold()
    wanted_traits = {t for t in ("moody", "playful", "teasing", "guarded", "brooding") if re.search(rf"\b{t}\b", text)}
    blond = bool(re.search(r"\b(blond|blonde)\b", text))
    hero = bool(re.search(r"\b(hero|heroine|lead|protagonist)\b", text))
    results = []
    for entry in records:
        if entry.get("media_type") not in plan["media_types"]:
            continue
        if plan["language"] == "ja" and entry.get("animation") != "anime":
            continue
        if blond and entry.get("hair_color", "").casefold() not in ("blond", "blonde"):
            continue
        if not wanted_traits.issubset({x.casefold() for x in entry.get("traits", [])}):
            continue
        if hero and not ({"hero", "heroine", "lead", "protagonist"} & set(entry.get("roles", []))):
            continue
        if not set(g for g in plan["genres"] if g != "animation").issubset(set(entry.get("genres", []))):
            continue
        results.append(entry)
    return results


def lexical_score(record, request, interpretation, plan, maps):
    """Inexpensive first-stage relevance score; not a tone guarantee."""
    joined = (record["title"] + " " + record["overview"]).casefold()
    tokens = set(re.findall(r"[a-z]{4,}", request.casefold() + " " + interpretation.casefold()))
    stop = {"something", "would", "maybe", "movie", "series", "watch", "looking", "about", "titles", "checking", "viewer", "wants", "films", "show", "with", "that"}
    matches = sum(bool(re.search(rf"\b{re.escape(t)}\b", joined)) for t in tokens - stop)
    supported_genres = [g for g in plan["genres"] if g in maps[record["type"]]]
    genre_hits = sum(maps[record["type"]][g] in record["genres"] for g in supported_genres)
    title_lead = any(
        re.sub(r"[^a-z0-9]", "", lead.casefold()) == re.sub(r"[^a-z0-9]", "", record["title"].casefold())
        for lead in plan["title_leads"]
    )
    return 2.5 * genre_hits + 1.5 * matches + 3 * title_lead + min(record["votes"], 500) / 10000


def cosine(left, right):
    num = sum(a*b for a, b in zip(left, right))
    norm = math.sqrt(sum(a*a for a in left) * sum(b*b for b in right))
    return num / norm if norm else 0.0


def shortlist(candidates, request, interpretation, plan, maps):
    """Optional local semantic reranking; safely falls back to lexical scoring."""
    candidates.sort(key=lambda c: lexical_score(c, request, interpretation, plan, maps), reverse=True)
    pool = candidates[:24]
    if USE_EMBEDDINGS and pool:
        texts = [request + ". " + interpretation] + [c["title"] + ". " + c["overview"] for c in pool]
        try:
            vectors = embed(model=EMBED_MODEL, input=texts)["embeddings"]
            for record, vec in zip(pool, vectors[1:]):
                record["semantic_score"] = cosine(vectors[0], vec)
            pool.sort(key=lambda c: c.get("semantic_score", 0), reverse=True)
        except (ResponseError, OSError, ValueError) as error:
            print(f"Embeddings unavailable; using lexical ranking: {error}")
    return pool[:5]


def explain(request, chosen):
    """Ask Qwen for brief qualified commentary, never new title selections."""
    if not USE_EXPLANATIONS or not chosen:
        return ""
    catalogue = "\n".join(
        f"{i}. {c['title']} ({c['year']}): {c['overview'][:190]}"
        for i, c in enumerate(chosen, 1)
    )
    response = llm.invoke([
        ("system", """Comment briefly on the suitability of the listed catalogue titles.
Use at most three short numbered sentences. Do not propose extra titles.
Use only the descriptions supplied. If a character trait, emotional tone,
or content restriction is unverified, explicitly say so. No JSON."""),
        ("human", f"Viewer: {request}\nCatalogue:\n{catalogue}"),
    ])
    return str(response.content).strip()


def main():
    request = input("What would you like to watch? ").strip()
    if not request:
        return
    timings = {}
    total = perf_counter()
    try:
        start = perf_counter()
        interpretation = interpret(request)
        timings["LLM interpretation"] = perf_counter() - start
        print("\n--- Interpretation ---\n" + interpretation)
        plan = search_plan(request, interpretation)
        print("\nSearch filters:", {k:v for k,v in plan.items() if k not in ("title_leads", "character_request")})
        if plan["exclusions"]:
            print("\nCannot verify these content restrictions with TMDB alone. No confirmed matches shown.")
            return
        start = perf_counter()
        profiles = curated_matches(request, plan)
        if plan["character_request"]:
            if not profiles:
                print("\nNo verified character match in the small curated catalogue.")
                return
            plan["title_leads"] = list(dict.fromkeys([p["title"] for p in profiles]))
        candidates, maps = fetch_candidates(plan)
        timings["TMDB retrieval"] = perf_counter() - start
        if plan["character_request"]:
            authorized = {(p["title"].casefold(), p["media_type"]) for p in profiles}
            candidates = [c for c in candidates if (c["title"].casefold(), c["type"]) in authorized]
        print(f"\nRetrieved {len(candidates)} catalogue candidates.")
        start = perf_counter()
        choices = shortlist(candidates, request, interpretation, plan, maps)[:3]
        timings["Retrieval ranking"] = perf_counter() - start
        if not choices:
            print("No supported candidates found. Try a broader request.")
            return
        print("\n--- Recommendations (catalogue-backed) ---")
        for i, record in enumerate(choices, 1):
            print(f"{i}. {record['title']} ({record['year'] or 'Unknown'})")
            print(f"   https://www.themoviedb.org/{record['type']}/{record['id']}")
        print("\nCharacter details, subjective tone and streaming availability are not verified by TMDB synopses.")
        if USE_EXPLANATIONS:
            start = perf_counter()
            try:
                commentary = explain(request, choices)
                if commentary:
                    print("\n--- Model commentary ---\n" + commentary)
            except (ResponseError, ValueError) as error:
                print("\nModel commentary unavailable:", error)
            timings["LLM commentary"] = perf_counter() - start
    finally:
        timings["Total"] = perf_counter() - total
        print("\n--- Performance ---")
        for label, seconds in timings.items():
            print(f"{label:<23} {seconds:>7.2f} s")


if __name__ == "__main__":
    try:
        main()
    except (requests.RequestException, ResponseError, OSError, ValueError) as error:
        print("\nLazyMovie error:", error)
