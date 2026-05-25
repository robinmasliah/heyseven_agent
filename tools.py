import math
import requests
from config import CASINO_LAT, CASINO_LON

OVERPASS_URL = "https://overpass-api.de/api/interpreter"

CUISINE_ALIASES = {
    "steakhouse": "steak_house",
    "steak": "steak_house",
    "bbq": "barbecue",
    "barbeque": "barbecue",
    "fast food": "fast_food",
    "fastfood": "fast_food",
    "tex mex": "tex-mex",
    "middle eastern": "middle_eastern",
}

TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "find_nearby_restaurants",
        "description": (
            "Search for restaurants near the resort using OpenStreetMap. "
            "Call this whenever a guest asks for dining recommendations, where to eat, or mentions food."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "radius": {"type": "integer", "description": "Search radius in metres (default 800, max 2000)."},
                "cuisine": {"type": "string", "description": "Cuisine type, e.g. 'italian', 'sushi'. Omit for all."},
                "max_results": {"type": "integer", "description": "How many restaurants to return (default 8)."},
            },
            "required": [],
        },
    },
}


def haversine(lat1, lon1, lat2, lon2):
    R = 6_371_000
    rlat1, rlat2 = math.radians(lat1), math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(rlat1) * math.cos(rlat2) * math.sin(dlon / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def find_nearby_restaurants(radius=800, cuisine=None, max_results=8):
    cuisine_tag = ""
    if cuisine:
        cuisine_tag = f'["cuisine"="{CUISINE_ALIASES.get(cuisine.lower(), cuisine.lower())}"]'

    query = f"""
[out:json][timeout:20];
(
  node["amenity"="restaurant"]{cuisine_tag}(around:{radius},{CASINO_LAT},{CASINO_LON});
  way["amenity"="restaurant"]{cuisine_tag}(around:{radius},{CASINO_LAT},{CASINO_LON});
);
out body center {max_results * 3};
"""
    resp = requests.post(
        OVERPASS_URL,
        data={"data": query},
        headers={"User-Agent": "heyseven-casino-host/1.0"},
        timeout=25,
    )
    resp.raise_for_status()

    restaurants = []
    for el in resp.json().get("elements", []):
        tags = el.get("tags", {})
        name = tags.get("name")
        if not name:
            continue
        lat = el.get("lat") or el.get("center", {}).get("lat")
        lon = el.get("lon") or el.get("center", {}).get("lon")
        r = {"name": name, "cuisine": tags.get("cuisine", "unspecified")}
        if tags.get("opening_hours"):
            r["hours"] = tags["opening_hours"]
        if tags.get("phone"):
            r["phone"] = tags["phone"]
        if lat and lon:
            r["distance_m"] = round(haversine(CASINO_LAT, CASINO_LON, lat, lon))
        restaurants.append(r)

    restaurants.sort(key=lambda r: r.get("distance_m", 9999))
    top = restaurants[:max_results]
    return {"count": len(top), "restaurants": top}
