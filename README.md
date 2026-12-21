# LazyMovie

LazyMovie is a movie and TV recommender that takes requests in plain English.
You can say something like *"something funny and laid-back"* or *"a show with
Keanu Reeves"*, and it suggests three real titles, with the reasons behind
each pick.

The project tries out a local LLM for understanding requests, while making sure
every recommendation comes from a real catalogue. The model only interprets
what you asked for. TMDB supplies the actual titles, so the app can't suggest
movies or shows that don't exist.

## How it works

1. **Understand:** a local LLM (`qwen3:4b` via Ollama) turns the request into
   structured preferences: genres, mood, tone, actors, movie or TV, and anime.
2. **Retrieve:** candidate titles are pulled from the TMDB API.
3. **Rank:** Python scores the candidates against those preferences and shows
   the top three, each with a TMDB link.

## Tech

Python · Ollama · LangChain · Pydantic · TMDB API

## Run it

Install Ollama, run `ollama pull qwen3:4b`, and install the Python packages.
Then add `TMDB_READ_ACCESS_TOKEN=...` to a `.env` file and run `python app.py`.
