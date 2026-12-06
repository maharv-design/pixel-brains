"""Download plant data from the USDA PLANTS Database (public domain, US government data).

    .venv\\Scripts\\python.exe tools\\fetch_usda_plants.py

Saves raw JSON into data/raw/usda/:
  filters.json          every characteristic and which plants have each value (one request)
  profiles.json         per plant: names, family, group, growth habit, native status
  characteristics.json  per plant: exact traits (height, min temperature, drought tolerance...)

It's polite (a few requests at a time) and resumable: run it again and it carries on where it
stopped. Then build the spreadsheet with tools/build_plant_sheet.py.

Source: USDA, NRCS. The PLANTS Database (https://plants.usda.gov). National Plant Data Team,
Greensboro, NC USA.
"""
import json
import os
import re
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

API = "https://plantsservices.sc.egov.usda.gov/api/"
HEADERS = {"User-Agent": "pixel-brains-plant-research/0.1"}
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "usda")
WORKERS = 3


def get_json(path):
    for attempt in range(4):
        try:
            req = urllib.request.Request(API + path, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except Exception:
            time.sleep(2 + attempt * 4)
    return None


def clean_name(html):
    """'<i>Quercus alba</i> L.' -> 'Quercus alba' (the italic part, without the author)."""
    parts = re.findall(r"<i>(.*?)</i>", html or "")
    return " ".join(p.strip() for p in parts) if parts else (html or "").strip()


def profile(pid):
    d = get_json(f"PlantProfile/{pid}")
    if d is None:
        return None
    return {
        "Id": d.get("Id"), "Symbol": d.get("Symbol"),
        "ScientificName": clean_name(d.get("ScientificName")),
        "CommonName": d.get("CommonName"), "OtherCommonNames": d.get("OtherCommonNames"),
        "Group": d.get("Group"), "Rank": d.get("Rank"),
        "Durations": d.get("Durations"), "GrowthHabits": d.get("GrowthHabits"),
        "NativeStatuses": d.get("NativeStatuses"),
        "Family": next((clean_name(a["ScientificName"]) for a in (d.get("Ancestors") or [])
                        if a.get("Rank") == "Family"), None),
    }


def characteristics(pid):
    d = get_json(f"PlantCharacteristics/{pid}")
    if d is None:
        return None
    return {x["PlantCharacteristicName"]: x["PlantCharacteristicValue"] for x in d if not x.get("CultivarName")}


def fetch_all(name, fetch, ids):
    path = os.path.join(OUT, name)
    done = json.load(open(path)) if os.path.exists(path) else {}
    todo = [i for i in ids if str(i) not in done]
    print(f"{name}: {len(done)} saved, {len(todo)} to go", flush=True)
    lock = threading.Lock()

    def work(pid):
        rec = fetch(pid)
        time.sleep(0.15)
        with lock:
            if rec is not None:
                done[str(pid)] = rec
            if len(done) % 100 == 0:
                json.dump(done, open(path, "w"))
                print(f"  {name}: {len(done)} / {len(ids)}", flush=True)

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(work, todo))
    json.dump(done, open(path, "w"))
    print(f"{name}: done, {len(done)} plants", flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    fpath = os.path.join(OUT, "filters.json")
    if not os.path.exists(fpath):
        print("downloading the characteristics index...", flush=True)
        json.dump(get_json("characteristicSearchFilterResults"), open(fpath, "w"))
    filters = json.load(open(fpath))
    ids = sorted({i for c in filters for f in c["filters"] for i in f["plantIds"]})
    print(len(ids), "plants have characteristics")
    which = sys.argv[1:] or ["profiles", "characteristics"]
    if "profiles" in which:
        fetch_all("profiles.json", profile, ids)
    if "characteristics" in which:
        fetch_all("characteristics.json", characteristics, ids)


if __name__ == "__main__":
    main()
