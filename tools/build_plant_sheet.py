"""Turn the raw USDA PLANTS downloads into a plant spreadsheet for the game.

    .venv\\Scripts\\python.exe tools\\build_plant_sheet.py

Reads data/raw/usda/*.json (from tools/fetch_usda_plants.py) and writes:
  data/plants.xlsx      for browsing: all plants, starter picks per biome, and an About sheet
  data/plants_usda.csv  the same plant table, for the game code to read later

Besides the real USDA traits, every plant gets a few "game" columns: a suggested growth form
(how we'd draw it), biome, favorite temperature, and 0..1 soil and water preferences. These
are rough guesses from the USDA traits (the rules are in game_values() and on the About sheet),
meant as a starting point to hand-tune.
"""
import csv
import json
import os
from datetime import date

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = os.path.join(os.path.dirname(__file__), "..")
RAW = os.path.join(ROOT, "data", "raw", "usda")
BIOMES = ["Meadow", "Broadleaf forest", "Wetland", "Dry scrub", "Conifer forest", "Alpine"]
# The per-plant API spells shade tolerance backwards ("High" = needs sun): sugar maple and hemlock,
# famous for growing in shade, come back "Low". Translate to the words the USDA website uses.
SHADE = {"High": "Intolerant", "Medium": "Intermediate", "Low": "Tolerant"}


def min_temp_f(c):
    """The minimum-temperature trait (its key's degree sign arrives garbled, so match the start)."""
    for k, v in c.items():
        if k.startswith("Temperature, Minimum"):
            return num(v)
    return None


# --- reading helpers ---

def num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def title_case(name):
    return " ".join(w[:1].upper() + w[1:] for w in (name or "").split(" "))


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


# --- game values (rough guesses from the USDA traits) ---

def game_values(p, c):
    habits = p.get("GrowthHabits") or []
    # A plant can be listed as several (e.g. "Tree, Shrub"): the biggest one wins.
    habit = next((h for h in ("Tree", "Shrub", "Subshrub", "Vine", "Graminoid", "Forb/herb") if h in habits), "")
    group = p.get("Group") or ""
    height_ft = num(c.get("Height, Mature (feet)"))
    ffd = num(c.get("Frost Free Days, Minimum"))
    min_f = min_temp_f(c)
    drought = c.get("Drought Tolerance")
    moisture = c.get("Moisture Use")
    wet = c.get("Anaerobic Tolerance")
    shade = SHADE.get(c.get("Shade Tolerance"))

    # Favorite temperature (deg C): longer frost-free seasons and milder winters mean warmer.
    guesses = []
    if ffd is not None:
        guesses.append(-6 + 0.13 * ffd)
    if min_f is not None:
        guesses.append(16 + 0.18 * (min_f + 10))
    fav_temp = round(clamp(sum(guesses) / len(guesses), -3, 25), 1) if guesses else None

    soil = {"Low": 0.25, "Medium": 0.5, "High": 0.8}.get(c.get("Fertility Requirement"), 0.5)
    water = {"High": 0.2, "Medium": 0.4, "Low": 0.6, "None": 0.75}.get(drought, 0.45)
    water += {"Low": -0.05, "High": 0.1}.get(moisture, 0)
    if wet == "High":
        water = max(water, 0.9)
    elif wet == "Medium":
        water += 0.1
    water = round(clamp(water, 0.05, 1.0), 2)

    # Growth form: how the game would draw it.
    if group in ("Fern", "Horsetail", "Lycopod"):
        form = "fern"
    elif habit == "Tree":
        form = "conifer" if group == "Gymnosperm" else "tree"
    elif habit in ("Shrub", "Subshrub"):
        form = "cushion" if (height_ft is not None and height_ft < 0.5 and (ffd or 999) < 100) else "bush"
    elif habit == "Vine":
        form = "vine"
    elif habit == "Graminoid":
        form = "reed" if wet == "High" else "grass"
    elif habit == "Forb/herb" and group == "Monocot" and wet == "High" and (height_ft or 0) >= 3:
        form = "reed"                                       # cattails, bulrushes
    elif habit == "Forb/herb":
        if height_ft is not None and height_ft < 0.5 and (ffd or 999) < 100:
            form = "cushion"
        else:
            form = "flower" if c.get("Flower Conspicuous") == "Yes" else "herb"
    else:
        form = "herb"

    # Biome: the first rule that fits.
    if wet == "High":
        biome = "Wetland"
    elif (ffd is not None and ffd <= 75 and (height_ft or 0) <= 3) or \
            (min_f is not None and min_f <= -50 and (height_ft or 0) <= 1):
        biome = "Alpine"
    elif fav_temp is not None and fav_temp < 7 or (group == "Gymnosperm" and (min_f or 0) <= -38):
        biome = "Conifer forest"
    elif water <= 0.25:
        biome = "Dry scrub"
    elif shade == "Tolerant" or (shade == "Intermediate" and form in ("tree", "fern")):
        biome = "Broadleaf forest"
    else:
        biome = "Meadow"

    edible = "Yes" if "Yes" in (c.get("Palatable Human"), c.get("Berry/Nut/Seed Product")) else "No"
    return {"form": form, "biome": biome, "fav_temp_c": fav_temp, "soil": soil, "water": water,
            "edible": edible}


# --- the table ---

# (header in the spreadsheet, csv key, width, is a game column)
COLUMNS = [
    ("Common name", "common_name", 26, False),
    ("Scientific name", "scientific_name", 28, False),
    ("Family", "family", 16, False),
    ("Group", "group", 11, False),
    ("Growth habit", "growth_habit", 13, False),
    ("Duration", "duration", 11, False),
    ("Native (US lower 48)", "native_us", 12, False),
    ("Game form", "game_form", 10, True),
    ("Game biome", "game_biome", 16, True),
    ("Game fav temp (\N{DEGREE SIGN}C)", "game_fav_temp_c", 11, True),
    ("Game soil (0-1)", "game_soil", 9, True),
    ("Game water (0-1)", "game_water", 9, True),
    ("Edible (people)", "edible", 9, True),
    ("Toxicity", "toxicity", 10, False),
    ("Height (m)", "height_m", 9, False),
    ("Growth rate", "growth_rate", 10, False),
    ("Lifespan", "lifespan", 10, False),
    ("Evergreen", "evergreen", 10, False),
    ("Shade tolerance", "shade_tolerance", 12, False),
    ("Drought tolerance", "drought_tolerance", 11, False),
    ("Moisture use", "moisture_use", 10, False),
    ("Fertility need", "fertility_need", 10, False),
    ("Wet-soil tolerance", "wet_soil_tolerance", 11, False),
    ("Min temp (\N{DEGREE SIGN}C)", "min_temp_c", 9, False),
    ("Frost-free days (min)", "frost_free_days", 10, False),
    ("Rain min (mm/yr)", "precip_min_mm", 10, False),
    ("Rain max (mm/yr)", "precip_max_mm", 10, False),
    ("Root depth (cm)", "root_depth_cm", 9, False),
    ("pH min", "ph_min", 7, False),
    ("pH max", "ph_max", 7, False),
    ("Salinity tolerance", "salinity_tolerance", 10, False),
    ("Fire tolerance", "fire_tolerance", 10, False),
    ("Flower color", "flower_color", 10, False),
    ("Showy flowers", "showy_flowers", 9, False),
    ("Bloom period", "bloom_period", 13, False),
    ("Foliage color", "foliage_color", 12, False),
    ("Fall color", "fall_color", 9, False),
    ("Fruit/seed color", "fruit_color", 10, False),
    ("Showy fruit", "showy_fruit", 9, False),
    ("Fruit from", "fruit_begin", 10, False),
    ("Fruit until", "fruit_end", 10, False),
    ("Seed abundance", "seed_abundance", 10, False),
    ("Seed spread", "seed_spread", 10, False),
    ("Spreads by roots/runners", "vegetative_spread", 11, False),
    ("Seedling vigor", "seedling_vigor", 10, False),
    ("Animals browse it", "animal_browse", 10, False),
    ("USDA symbol", "usda_symbol", 10, False),
    ("USDA page", "usda_url", 12, False),
    ("Wikipedia", "wikipedia_url", 12, False),
]


def build_rows():
    profiles = json.load(open(os.path.join(RAW, "profiles.json")))
    chars = json.load(open(os.path.join(RAW, "characteristics.json")))
    rows = []
    for pid, p in profiles.items():
        c = chars.get(pid, {})
        if p.get("Rank") not in ("Species", None):
            continue                      # skip varieties/subspecies: one row per species
        g = game_values(p, c)
        sci = p.get("ScientificName") or ""
        native = next((s["Type"] for s in (p.get("NativeStatuses") or []) if s.get("Region") == "L48"), "")
        h = num(c.get("Height, Mature (feet)"))
        mf = min_temp_f(c)
        pmin, pmax = num(c.get("Precipitation, Minimum")), num(c.get("Precipitation, Maximum"))
        root = num(c.get("Root Depth, Minimum (inches)"))
        rows.append({
            "common_name": title_case(p.get("CommonName")),
            "scientific_name": sci,
            "family": p.get("Family") or "",
            "group": p.get("Group") or "",
            "growth_habit": ", ".join(p.get("GrowthHabits") or []),
            "duration": ", ".join(p.get("Durations") or []),
            "native_us": native,
            "game_form": g["form"], "game_biome": g["biome"], "game_fav_temp_c": g["fav_temp_c"],
            "game_soil": g["soil"], "game_water": g["water"], "edible": g["edible"],
            "toxicity": c.get("Toxicity", ""),
            "height_m": round(h * 0.3048, 1) if h is not None else None,
            "growth_rate": c.get("Growth Rate", ""),
            "lifespan": c.get("Lifespan", ""),
            "evergreen": c.get("Leaf Retention", ""),
            "shade_tolerance": SHADE.get(c.get("Shade Tolerance"), ""),
            "drought_tolerance": c.get("Drought Tolerance", ""),
            "moisture_use": c.get("Moisture Use", ""),
            "fertility_need": c.get("Fertility Requirement", ""),
            "wet_soil_tolerance": c.get("Anaerobic Tolerance", ""),
            "min_temp_c": round((mf - 32) / 1.8) if mf is not None else None,
            "frost_free_days": num(c.get("Frost Free Days, Minimum")),
            "precip_min_mm": round(pmin * 25.4) if pmin is not None else None,
            "precip_max_mm": round(pmax * 25.4) if pmax is not None else None,
            "root_depth_cm": round(root * 2.54) if root is not None else None,
            "ph_min": num(c.get("pH, Minimum")), "ph_max": num(c.get("pH, Maximum")),
            "salinity_tolerance": c.get("Salinity Tolerance", ""),
            "fire_tolerance": c.get("Fire Tolerance", ""),
            "flower_color": c.get("Flower Color", ""),
            "showy_flowers": c.get("Flower Conspicuous", ""),
            "bloom_period": c.get("Bloom Period", ""),
            "foliage_color": c.get("Foliage Color", ""),
            "fall_color": c.get("Fall Conspicuous", ""),
            "fruit_color": c.get("Fruit/Seed Color", ""),
            "showy_fruit": c.get("Fruit/Seed Conspicuous", ""),
            "fruit_begin": c.get("Fruit/Seed Period Begin", ""),
            "fruit_end": c.get("Fruit/Seed Period End", ""),
            "seed_abundance": c.get("Fruit/Seed Abundance", ""),
            "seed_spread": c.get("Seed Spread Rate", ""),
            "vegetative_spread": c.get("Vegetative Spread Rate", ""),
            "seedling_vigor": c.get("Seedling Vigor", ""),
            "animal_browse": c.get("Palatable Browse Animal", ""),
            "usda_symbol": p.get("Symbol") or "",
            "usda_url": f"https://plants.usda.gov/plant-profile/{p.get('Symbol')}",
            "wikipedia_url": "https://en.wikipedia.org/wiki/" + sci.replace(" ", "_") if sci else "",
        })
    order = {b: i for i, b in enumerate(BIOMES)}
    rows.sort(key=lambda r: (order[r["game_biome"]], r["game_form"], r["common_name"] or r["scientific_name"]))
    return rows


def starter_picks(rows, per_biome=10):
    """A shortlist per biome: native, eye-catching or useful plants, mixing growth forms."""
    picks = []
    for biome in BIOMES:
        # Skip frost-tender plants (the game has real winters) and ones without a common name.
        cands = [r for r in rows if r["game_biome"] == biome and r["common_name"]
                 and (r["min_temp_c"] is None or r["min_temp_c"] <= -12)]
        def score(r):
            return ((r["native_us"] == "Native") * 2 + (r["showy_flowers"] == "Yes")
                    + (r["showy_fruit"] == "Yes") + (r["edible"] == "Yes") + (r["toxicity"] in ("Moderate", "Severe")))
        cands.sort(key=lambda r: (-score(r), r["common_name"]))
        by_form = {}
        for r in cands:
            by_form.setdefault(r["game_form"], []).append(r)
        chosen = []
        while len(chosen) < per_biome and any(by_form.values()):
            for form in list(by_form):               # round robin: one of each form in turn
                if by_form[form] and len(chosen) < per_biome:
                    chosen.append(by_form[form].pop(0))
        picks += chosen
    return picks


# --- writing ---

FONT = Font(name="Arial", size=10)
HEAD = Font(name="Arial", size=10, bold=True, color="FFFFFF")
HEAD_FILL = PatternFill("solid", fgColor="2F5D3A")
GAME_FILL = PatternFill("solid", fgColor="B7860B")
LINK = Font(name="Arial", size=10, color="1F4E9E", underline="single")


def write_table(ws, rows):
    for col, (header, key, width, game) in enumerate(COLUMNS, start=1):
        cell = ws.cell(row=1, column=col, value=header)
        cell.font, cell.fill = HEAD, (GAME_FILL if game else HEAD_FILL)
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        ws.column_dimensions[get_column_letter(col)].width = width
    for r, row in enumerate(rows, start=2):
        for col, (header, key, width, game) in enumerate(COLUMNS, start=1):
            value = row[key]
            cell = ws.cell(row=r, column=col, value=value if value != "" else None)
            cell.font = FONT
            if key.endswith("_url") and value:
                cell.value = "USDA" if key == "usda_url" else "Wikipedia"
                cell.hyperlink, cell.font = value, LINK
            elif key in ("game_soil", "game_water"):
                cell.number_format = "0.00"
    ws.row_dimensions[1].height = 42
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(COLUMNS))}{len(rows) + 1}"


ABOUT = [
    ("Plant species for Pixel Brains", True),
    (f"Built {date.today().isoformat()} by tools/build_plant_sheet.py from the USDA PLANTS Database.", False),
    ("", False),
    ("Source", True),
    ("USDA, NRCS. The PLANTS Database (https://plants.usda.gov). National Plant Data Team, Greensboro, NC USA.", False),
    ("Public-domain US government data. Only species with USDA 'characteristics' data are included "
     "(mostly North American plants, plus common introduced ones). Re-download with tools/fetch_usda_plants.py.", False),
    ("Wikipedia links are built from the scientific name (not checked: a few may not exist).", False),
    ("", False),
    ("Sheets", True),
    ("Plants: every species, sorted by game biome, then game form. Use the filter arrows in the header row.", False),
    ("Starter picks: up to 10 per biome (frost-tender plants left out), favoring native plants with showy flowers or fruit, edible or "
     "toxic ones, and a mix of growth forms. A starting point for choosing the game's species.", False),
    ("", False),
    ("Columns", True),
    ("White-on-green headers are USDA data, converted to metric. Gold headers are game guesses (below).", False),
    ("Many USDA ratings are Low / Medium / High. Blank = USDA has no value.", False),
    ("Wet-soil tolerance = USDA 'anaerobic tolerance': how well roots cope with waterlogged soil.", False),
    ("Edible (people) = USDA says palatable to humans, or a berry/nut/seed product. Not foraging advice.", False),
    ("", False),
    ("How the game columns are guessed (tune by hand!)", True),
    ("Game form: Tree -> tree (conifer if gymnosperm). Shrub -> bush. Grass-like -> grass (reed if it tolerates "
     "waterlogged soil). Herb -> flower if it has showy flowers, else herb. Tiny cold-climate plants -> cushion. "
     "Ferns and horsetails -> fern. Vines -> vine.", False),
    ("Game fav temp: average of (-6 + 0.13 x frost-free days) and (16 + 0.18 x (min winter temp in F + 10)), "
     "clamped to -3..25 C. The game uses a tolerance of about +/- 8 C around it.", False),
    ("Game soil: fertility need Low 0.25, Medium 0.5, High 0.8.", False),
    ("Game water: drought tolerance High 0.2, Medium 0.4, Low 0.6, None 0.75; moisture use Low -0.05, High +0.1; "
     "wet-soil tolerance High raises it to at least 0.9, Medium +0.1.", False),
    ("Game biome (first that fits): high wet-soil tolerance -> Wetland. Short season (frost-free <= 75 days) and "
     "short (<= 3 ft) -> Alpine. Fav temp < 7 C, or a conifer surviving -38 F -> Conifer forest. Game water <= 0.25 "
     "-> Dry scrub. Shade tolerant (or a half-shade tree/fern) -> Broadleaf forest. Otherwise Meadow.", False),
]


def write_about(ws):
    ws.column_dimensions["A"].width = 130
    for i, (text, bold) in enumerate(ABOUT, start=1):
        cell = ws.cell(row=i, column=1, value=text)
        cell.font = Font(name="Arial", size=12 if i == 1 else 10, bold=bold)
        cell.alignment = Alignment(wrap_text=True, vertical="top")


def main():
    rows = build_rows()
    wb = Workbook()
    ws = wb.active
    ws.title = "Plants"
    write_table(ws, rows)
    write_table(wb.create_sheet("Starter picks"), starter_picks(rows))
    write_about(wb.create_sheet("About"))
    xlsx = os.path.join(ROOT, "data", "plants.xlsx")
    wb.save(xlsx)

    with open(os.path.join(ROOT, "data", "plants_usda.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[key for _, key, _, _ in COLUMNS])
        w.writeheader()
        w.writerows(rows)

    counts = {b: sum(r["game_biome"] == b for r in rows) for b in BIOMES}
    forms = {}
    for r in rows:
        forms[r["game_form"]] = forms.get(r["game_form"], 0) + 1
    print(len(rows), "species ->", xlsx)
    print("biomes:", counts)
    print("forms:", forms)


if __name__ == "__main__":
    main()
