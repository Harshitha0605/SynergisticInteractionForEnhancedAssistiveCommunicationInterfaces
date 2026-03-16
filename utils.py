import webbrowser
from tts_module import sofiaResponse

def perform_search(platform, query):
    if not query.strip():
        sofiaResponse("Nothing to search.")
        return
    search_query = query.strip().replace(' ', '+')
    url = ""
    platform_lower = platform.lower()
    if platform_lower == "google":
        url = f"https://www.google.com/search?q={search_query}"
    elif platform_lower == "youtube" or platform_lower == "yt":
        url = f"https://www.youtube.com/results?search_query={search_query}"
    elif platform_lower == "instagram":
        url = f"https://www.instagram.com/explore/tags/{search_query}/"
    else:
        url = f"https://www.google.com/search?q={search_query}"
    webbrowser.open(url)
    sofiaResponse(f"Searching {platform} for {query}")