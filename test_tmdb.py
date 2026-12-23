import os
import requests
from dotenv import load_dotenv

load_dotenv()

hosts = ["api.themoviedb.org", "api.tmdb.org"]

for host in hosts:
    for attempt in range(1, 6):
        try:
            r = requests.get(
                f"https://{host}/3/discover/movie",
                params={"api_key": os.getenv("TMDB_API_KEY"), "with_original_language": "hi"},
                timeout=15,
            )
            print(host, attempt, "->", r.status_code)
        except Exception as e:
            print(host, attempt, "-> FAILED", type(e).__name__)