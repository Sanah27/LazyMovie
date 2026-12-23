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

1. **Plan:** a local LLM (`qwen3:4b` via Ollama) turns the request into a TMDB
   search: genres to include or avoid, language, release dates, actor and
   topic keywords.
2. **Check:** Python validates the plan against TMDB's real genres and
   keywords, so the model can't break the search or invent titles.
3. **Search and rank:** TMDB returns matching titles. Python ranks them by
   genre fit and by how closely each plot matches the request in meaning,
   using embeddings (`nomic-embed-text`), and shows the top three with the
   reasons they matched and a TMDB link.
4. **Refine:** if the picks aren't right, say what to change ("more recent",
   "live action only") and it searches again with new titles.

## Tech

Python · Ollama · LangChain · Pydantic · TMDB API

## Run it

Install Ollama, run `ollama pull qwen3:4b` and `ollama pull nomic-embed-text`,
and install the Python packages.
Then add `TMDB_READ_ACCESS_TOKEN=...` to a `.env` file and run `python app.py`.
