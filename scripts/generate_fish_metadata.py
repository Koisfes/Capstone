import os
import json
import time
import requests
import urllib3
from urllib.parse import quote

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABELS_PATH = os.path.join(BASE_DIR, "models", "fish_classification", "labels.json")
OUTPUT_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "fish_metadata.json")

FISHWATCH_CACHE = os.path.join("data", "fishwatch_cache.json")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load species names from labels.json
with open(LABELS_PATH, "r") as f:
    labels_raw = json.load(f)

if isinstance(labels_raw, dict):
    fish_names = list(labels_raw.keys())
elif isinstance(labels_raw, list):
    fish_names = labels_raw
else:
    raise ValueError("Unsupported labels.json format.")

print(f"Found {len(fish_names)} species in labels.json")

def safe_json_parse(response):
    """Attempt to parse JSON safely even if FishBase returns malformed data."""
    try:
        return response.json()
    except json.JSONDecodeError:
        text = response.text.strip()
        if "{" in text and "}" in text:
            start = text.find("{")
            end = text.rfind("}") + 1
            partial = text[start:end]
            try:
                return json.loads(partial)
            except Exception:
                return {}
        return {}
    
def load_fishwatch_cache():
    """Download and cache the full FishWatch dataset locally, with retries and fallback."""
    if os.path.exists(FISHWATCH_CACHE):
        try:
            with open(FISHWATCH_CACHE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data and isinstance(data, list):
                return data
        except Exception:
            print("Corrupt or empty FishWatch cache, refetching...")

    import time

    retries = 3
    for attempt in range(1, retries + 1):
        try:
            print(f"Fetching FishWatch dataset (attempt {attempt}/{retries})...")
            r = requests.get("https://www.fishwatch.gov/api/species", timeout=30)
            # Check for valid JSON
            if r.status_code == 200 and r.text.strip().startswith("["):
                data = r.json()
                os.makedirs(os.path.dirname(FISHWATCH_CACHE), exist_ok=True)
                with open(FISHWATCH_CACHE, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2)
                print(f"Cached {len(data)} species to {FISHWATCH_CACHE}")
                return data
            else:
                print(f"Unexpected FishWatch response (status {r.status_code}), retrying...")
        except Exception as e:
            print(f"Error downloading FishWatch data: {e}")
        time.sleep(5)

    # If still failing, use backup
    backup_file = os.path.join("data", "fishwatch_backup.json")
    if os.path.exists(backup_file):
        print("Using local FishWatch backup file...")
        with open(backup_file, "r", encoding="utf-8") as f:
            return json.load(f)

    print("FishWatch API unavailable and no backup found. Proceeding without FishWatch data.")
    return []


def infer_danger(scientific_name, common_name="", family=""):
    """Infer danger level based on name or family keywords."""
    name_l = scientific_name.lower()
    common_l = common_name.lower()
    family_l = family.lower()

    dangerous = [
        "shark", "barracuda", "moray", "eel", "stingray", "ray",
        "lionfish", "stonefish", "scorpionfish", "piranha",
        "bull shark", "hammerhead", "mako", "electric ray"
    ]
    lowrisk = ["tuna", "swordfish", "mackerel", "jack", "grouper", "snapper"]
    harmless = [
        "clownfish", "damsel", "goby", "wrasse", "butterflyfish",
        "angelfish", "blenny", "parrotfish", "triggerfish", "tetra"
    ]

    if any(k in name_l or k in common_l or k in family_l for k in dangerous):
        return "Yes (potentially dangerous)"
    if any(k in name_l or k in common_l or k in family_l for k in lowrisk):
        return "Low risk (large but not aggressive)"
    if any(k in name_l or k in common_l or k in family_l for k in harmless):
        return "No (harmless)"
    return "No info"


def fetch_from_fishbase(scientific_name):
    """Fetch metadata using cached FishWatch data first, then GBIF fallback."""
    try:
        # Always define sci_query for GBIF
        sci_query = quote(scientific_name.strip())

        # --- 1. Try local FishWatch cache ---
        for fish in fishwatch_data:
            sci = fish.get("Scientific Name", "").lower()
            if scientific_name.lower() in sci:
                common = fish.get("Species Name", "Unknown")
                family = fish.get("Family", "Unknown")
                data = {
                    "scientific_name": fish.get("Scientific Name", scientific_name),
                    "common_name": common,
                    "family": family,
                    "order": fish.get("Order", "Unknown"),
                    "environment": fish.get("Habitat", "Marine"),
                    "distribution": fish.get("Location", "Unknown"),
                }
                data["dangerous"] = infer_danger(scientific_name, common, family)
                return data

        # --- 2. Try GBIF fallback ---
        try:
            gbif_match_url = f"https://api.gbif.org/v1/species/match?name={sci_query}"
            match_resp = requests.get(gbif_match_url, timeout=10)
            match_data = match_resp.json()

            if "usageKey" in match_data:
                key = match_data["usageKey"]
                gbif_species_url = f"https://api.gbif.org/v1/species/{key}"
                species_resp = requests.get(gbif_species_url, timeout=10)
                if species_resp.status_code == 200:
                    species_data = species_resp.json()
                    common = species_data.get("vernacularName", "Unknown")
                    family = species_data.get("family", "Unknown")
                    data = {
                        "scientific_name": species_data.get("scientificName", scientific_name),
                        "common_name": common,
                        "family": family,
                        "order": species_data.get("order", "Unknown"),
                        "environment": "Unknown",
                        "distribution": "Unknown",
                    }
                    data["dangerous"] = infer_danger(scientific_name, common, family)
                    return data
        except Exception as e:
            print(f"GBIF lookup failed for {scientific_name}: {e}")

        # --- 3. Default fallback ---
        return {
            "scientific_name": scientific_name,
            "common_name": "Unknown",
            "family": "Unknown",
            "order": "Unknown",
            "environment": "Unknown",
            "distribution": "Unknown",
            "dangerous": infer_danger(scientific_name),
        }

    except Exception as e:
        print(f"Error fetching {scientific_name}: {e}")
        return None

metadata = {}
fishwatch_data = load_fishwatch_cache()
for i, name in enumerate(fish_names, 1):
    print(f"[{i}/{len(fish_names)}] Fetching {name} ...", end=" ")
    info = fetch_from_fishbase(name)
    if info:
        metadata[name] = info
        print("Success")
    else:
        metadata[name] = {
            "scientific_name": name,
            "common_name": "Unknown",
            "dangerous": "No info",
            "family": "Unknown",
            "order": "Unknown",
            "environment": "Unknown",
            "distribution": "Unknown",
        }
        print("Not found")
    time.sleep(0.4)

with open(OUTPUT_PATH, "w") as f:
    json.dump(metadata, f, indent=2)

print(f"\nSaved fish metadata to {OUTPUT_PATH}")
print(f"Total entries: {len(metadata)}")