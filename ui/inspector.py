"""The inspector panel in the bottom-right corner: details about whatever is under the mouse.

describe() turns a plant or tile into plain data (title, picture, bars, rows), and
Inspector.draw() lays that out. The panel is compact: picture, name, stage and bars.
Press I to also show the rows (the details). To show more about plants later, just add
rows or bars in describe(); the panel sizes itself.
"""
import math

import numpy as np

import pygame

from sim.genes import describe as genes_describe
from sim.varieties import NOTES as VARIETY_NOTES

import config
from sim.critters import GROWN as GROWN_DAYS
from sim.guide import UNSURE
from sim.journal import REACH, distance, unknown_name
from sim.network import CELL as NET_CELL, THREADS as NET_THREADS
from sim.trails import CONDITION_NAMES, FAINT, KEPT, ROUGH

TRAIL_NOTES = {KEPT: "Clear and easy walking", ROUGH: "Overgrown here and there",
               FAINT: "Hard to see: follow the cairns"}

TEXT = (235, 235, 220)
DIM = (160, 160, 148)
PANEL_W = 196
PREVIEW_BOX = 34        # the plant picture fits in a square this big (screen pixels)


def age_text(days):
    if days < config.DAYS_PER_YEAR:
        return f"{days} days old"
    return f"{days / config.DAYS_PER_YEAR:.1f} years old"


def height_text(art):
    """Roughly how tall, from the picture: the 12-pixel character is about 1.75 m tall."""
    rect = art.upright.get_bounding_rect()
    meters = max(0, art.anchor[1] - rect.top) * 1.75 / 12
    return f"about {meters:.1f} m" if meters < 3 else f"about {meters:.0f} m"


def ground_text(world, tx, ty):
    """The kind of ground, or which trail it is if there's one here."""
    cond = world.trails.condition(tx, ty)
    return CONDITION_NAMES[cond] if cond else world.terrain.kind_name(tx, ty)


def tree_known(world, thing, journal=None):
    """Have you identified the species this dead tree (log, snag, log jam) came from?"""
    name = getattr(thing, "tree_name", None)
    if not name or journal is None:
        return bool(name)
    key = next((s.key for s in world.species_list if s.name == name), None)
    return key is None or journal.known(key)


def thing_name(world, thing, journal=None):
    """A fallen or burned tree is only named by its species once you've identified it."""
    if thing.kind in ("log", "snag") and not tree_known(world, thing, journal):
        return "Fallen tree" if thing.kind == "log" else "Burned tree (dead, standing)"
    return thing.name


def describe_thing(world, plant_art, thing, journal=None):
    """Boulders, the lab, logs, snags, cairns, signposts and markers."""
    t = world.terrain
    tx, ty = thing.x, thing.y
    art = plant_art.thing(thing)
    rows = [("Biome", t.biome_name(tx, ty)), ("Ground", ground_text(world, tx, ty)), ("Tile", f"{tx}, {ty}")]
    info = {"title": thing_name(world, thing, journal), "art": art, "rows": rows}
    if thing.kind == "boulder":
        info["subtitle"] = "Too big to climb"
    elif thing.kind == "lab":
        info["subtitle"] = "Home base: every trail starts here"
        info["lines"] = ["Bring samples back to the door", "and press E to study them."]
    elif thing.kind == "log":
        rot = ["freshly fallen", "starting to rot", "mossy, crumbling"][thing.rot]
        info["subtitle"] = f"Blocks the way, {rot}"
        if world.trails.condition(tx, ty) == KEPT:
            info["lines"] = ["The trail crew will clear it soon."]
        else:
            years = (thing.lifetime - thing.age) / config.DAYS_PER_YEAR
            info["lines"] = ["Climb around it.", f"Rots away in about {max(1, round(years))} years."]
    elif thing.kind == "snag":
        info["subtitle"] = ["Charred black by a wildfire", "Weathering gray", "Silver and limbless"][thing.rot]
        years = (thing.lifetime - thing.age) / config.DAYS_PER_YEAR
        info["lines"] = ["Killed by fire, still standing.", f"Falls in about {max(1, round(years))} years."]
    elif thing.kind == "cairn":
        info["subtitle"] = "Stacked stones marking the trail"
    elif thing.kind == "stones":
        info["subtitle"] = "You laid them across the ford"
        info["lines"] = ["The crossing stirs up far less mud,", "and you keep your feet dry.", f"Laid {thing.placed}."]
    elif thing.kind == "jam":
        tree = thing.tree_name.lower() if tree_known(world, thing, journal) else "tree"
        info["subtitle"] = f"A fallen {tree} wedged by a flood"
        info["lines"] = ["It catches mud, and the pool behind", "it is deep, cool water fish love.",
                         "Leave it, or clear it (E): up to you."]
    elif thing.kind == "signpost":
        info["subtitle"] = "Carved by the trail crew"
        info["lines"] = []
        for d, where in thing.lines:
            names = where.split(", ")
            info["lines"].append(f"{d.capitalize()}: {names[0]}")
            info["lines"] += [f"      {n}" for n in names[1:]]
    elif thing.kind == "chair":
        from sim.camp import camp_of
        site = camp_of(world).site
        info["subtitle"] = "Your folding camp chair"
        info["lines"] = ["E to sit (walk to get up).", "Sit still and the animals come closer.",
                         (site.words() + ".") if site is not None else f"Set up {thing.placed}.", "B here to pack it up."]
    elif thing.kind == "campfire" and thing is not getattr(getattr(world, "camp", None), "fire", None):
        info["subtitle"] = "Your old fire ring"
        info["lines"] = ["Blackened stones round old ash.", "Make camp beside it (B) and use it again."]
    elif thing.kind == "campfire":
        from sim.camp import fire_danger
        state = thing.state(world.time)
        info["subtitle"] = {"burning": "Burning", "embers": "Burned down to embers", "out": "Wood laid, ready to light"}[state]
        if state == "out":
            why = fire_danger(world)
            info["lines"] = [why] if why else ["E to light it."]
        else:
            info["lines"] = ["Sit by it and you'll keep it fed.", "E to put it out."]
    elif thing.kind == "marker":
        from sim.things import compass
        info["subtitle"] = f"Your {thing.color_name} ribbon"
        way = compass(*thing.direction) if thing.direction else "toward the lab"
        info["lines"] = [f"Arrow points {way}:", "back the way you came.", f"Placed {thing.placed}."]
    return info


SHADE_TOLERANCE = ("needs full sun", "likes sun", "takes some shade", "takes deep shade", "a shade lover")


def effort_text(effort):
    """Its brain's current split (sim/brain.py), the two biggest shares: "seeds 41%, roots 24%"."""
    top = sorted(zip(effort.tolist(), ("growing", "roots", "seeds", "hardening")), reverse=True)[:2]
    return ", ".join(f"{name} {share:.0%}" for share, name in top)


SPECIAL_HOST_WORDS = {"log": "fallen logs", "burn": "freshly burned ground", "ring": "the edge of a fairy ring",
                      "network": "mushroom threads in deep shade"}


def host_text(world, sp):
    """What a fungus lives on: "fallen logs", or its host trees' names."""
    names = [SPECIAL_HOST_WORDS.get(k) or world.species_list[world.sp_index[k]].name.lower() + " roots"
             for k in sp.hosts]
    return ", ".join(names)


def underground_text(world, plant, journal):
    """For a tree once you've found the network: which traced fungi's threads wrap its roots."""
    net = world.network
    i = world.sp_index[plant.species.key]
    if journal is None or not journal.network_found or not net.is_host[i]:
        return None
    cy, cx = plant.y // NET_CELL, plant.x // NET_CELL
    names = [net.name(key, journal).replace("Unknown fungus", "an unknown fungus").replace("Arbuscular", "arbuscular")
             for k, key in enumerate(net.keys)
             if net.host[i, k] and key in journal.traced and net.myc[k, cy, cx] > NET_THREADS]
    if not names:
        return "no threads you've traced"
    names = list(dict.fromkeys(names))
    text = "linked by threads of " + " and ".join(names)
    if plant.stage in ("sprout", "young") and net.help[:, cy, cx].max() > 0.2:
        text += ", sugar coming in"
    return text


LOOKS = {"sprout": "A seedling", "young": "Young", "mature": "Grown", "old": "Old, past its best"}


def guide_lines(world, conf, tops, sure):
    """The field guide's verdict, for the panel."""
    if sure:
        return ["Named at the lab: you sampled this one."]
    names = {s.key: s.name for s in world.species_list}
    if conf >= UNSURE:
        return [f"Your field guide: {conf:.0%} sure."]
    others = " or ".join(names[k] for k, _ in tops[1:3])
    return [f"Your field guide isn't sure ({conf:.0%}):", f"maybe {others}." if others else "sample it to check."]


class _Picture:
    """A sprite dressed up as plant art, for the panel's picture."""
    def __init__(self, img, anchor):
        self.upright, self.anchor = img, anchor
        self.flat = pygame.Surface(img.get_size(), pygame.SRCALPHA)


_critter_art = None


def describe_critter(world, c, journal=None, player=None):
    """An animal: what it looks like, what your animal field guide calls it (once you've taught
    it), and what it's up to."""
    global _critter_art
    from render.critter_art import CritterArt
    if _critter_art is None:
        _critter_art = CritterArt()
    k = c.kind
    s = c.slot
    phase = world.climate.phase(world.time)
    crit = world.critters
    img, anchor = _critter_art.get(k, "sit", 1, phase >= 0.72 or phase < 0.06,
                                   crit.sex[s] == 0 and crit.age[s] >= GROWN_DAYS * 0.5, crit.has_antlers(s))
    age = float(crit.age[s])
    energy = float(crit.energy[s])
    looks = "plump and well fed" if energy > 0.65 else "busy feeding" if energy > 0.35 else "thin and hungry"
    title = crit.looks(s)[0].upper() + crit.looks(s)[1:]
    lines = ["A young one, this year's." if age < GROWN_DAYS else f"Looks {looks}."]
    if journal is not None:
        from sim.fieldwork import animal_look, watch_reach
        key, conf, tops, sure = journal.field_animal(world, c, animal_look(world, s, np.random.default_rng(c.id)))
        if key is not None:
            name = crit.kinds[crit.kind_index[key]].name
            title = name + ("" if sure or conf >= UNSURE else "?")
            if sure:
                lines.insert(0, "Named at the lab: you watched this one.")
            elif conf >= UNSURE:
                lines.insert(0, f"Your animal guide: {conf:.0%} sure.")
            else:
                others = " or ".join(crit.kinds[crit.kind_index[k]].name for k, _ in tops[1:3])
                lines[:0] = [f"Your animal guide isn't sure ({conf:.0%}):",
                             f"maybe {others}." if others else "watch it to check."]
        if journal.notes_on(c.id) is not None:
            lines.append("In your notebook: study it at the lab.")
        elif player is not None and math.hypot(float(crit.x[s]) - player.x, float(crit.y[s]) - player.y) > watch_reach(journal)[0]:
            lines.append("Too far off to watch: creep closer.")
        else:
            lines.append("Hold Q to watch it (stand still).")
    return {
        "title": title,
        "subtitle": crit.doing(s).capitalize(),
        "art": _Picture(img, anchor),
        "lines": lines,
        "rows": [("Sex", crit.sex_text(s) or "can't tell by looking"),
                 ("Biome", world.terrain.biome_name(int(crit.x[s]), int(crit.y[s]))),
                 ("Tile", f"{int(crit.x[s])}, {int(crit.y[s])}")],
    }


def describe_sign(world, sign, journal=None, player=None):
    """An animal sign (sim/signs.py): what you can see of it, and how to find out more."""
    from sim.signs import describe as sign_words
    kinds = {k.key: k for k in world.critters.kinds}
    lines = sign_words(sign, kinds)
    if journal is not None and journal.knows_animal(sign.who) and sign.who in journal.animals             and sign.type in journal.animals[sign.who].signs:
        lines.append(f"Like the {kinds[sign.who].name}'s you've studied.")
    if journal is not None and any(r.how == "sign" and r.tile == (sign.x, sign.y) for r in journal.notebook):
        lines.append("In your notebook: study it at the lab.")
    elif player is not None and math.hypot(sign.x + 0.5 - player.x, sign.y + 0.5 - player.y) > REACH + 0.5:
        lines.append("Walk up to it and press E.")
    else:
        lines.append("Press E to take it for the lab.")
    return {
        "title": sign.name(),
        "subtitle": sign.age_text(world.time),
        "lines": lines,
        "rows": [("Biome", world.terrain.biome_name(sign.x, sign.y)), ("Tile", f"{sign.x}, {sign.y}")],
    }


def describe_wrack(world, wr, player=None):
    """Something the sea washed up (sim/shore.py)."""
    from sim.shore import tide_words
    words = wr.words()
    lines = [words[0].upper() + words[1:] + "."]
    if wr.kind == "kelp":
        lines.append("Sand hoppers live under it: gulls and crabs come to eat them.")
    elif wr.kind == "driftwood":
        lines.append("Storms carry whole trees down the rivers and out to sea, and back.")
    elif wr.litter:
        far = player is not None and math.hypot(wr.x + 0.5 - player.x, wr.y + 0.5 - player.y) > REACH + 0.5
        lines.append("Walk up to it and press E to carry it off." if far else "Press E to carry it off.")
    return {"title": wr.name(), "subtitle": wr.age_text(world.time), "lines": lines,
            "rows": [("Tide", tide_words(world.time)), ("Tile", f"{wr.x}, {wr.y}")]}


def describe_unknown(world, plant_art, plant, journal, player):
    """A plant your field guide can't name: only what you can see for yourself, and how to find out more."""
    art = plant_art.get(plant)
    tx, ty = plant.x, plant.y
    if journal is not None and any(getattr(s, "plant_id", None) == plant.id for s in journal.backpack):
        lines = ["You have a sample in your backpack:", "study it at the lab."]
    elif player is not None and distance(player, plant) > REACH:
        lines = ["Walk up to it and press E", "to take a sample."]
    else:
        lines = ["Press E to take a sample,", "then study it at the lab."]
    if journal is not None and journal.guide.n and plant.stage == "sprout":
        lines = ["Too small for your field guide", "to tell what it is."]
    elif journal is not None and journal.guide.n:
        lines = ["Your field guide doesn't know it: new", "to you, or unlike the samples you've",
                 "studied (another season, or age)."] + lines
    return {
        "title": unknown_name(plant.species),
        "subtitle": LOOKS[plant.stage],
        "art": art,
        "bars": [("Soil", world.fertility[ty, tx], (170, 125, 80)),
                 ("Water", world.moisture[ty, tx], (80, 140, 210)),
                 ("Light", 1 - float(world.shade[ty, tx]), (240, 220, 120))],
        "lines": lines,
        "rows": [("Biome", world.terrain.biome_name(tx, ty)),
                 ("Height", height_text(art)),
                 ("Ground", ground_text(world, tx, ty)),
                 ("Tile", f"{tx}, {ty}")],
    }


def describe(world, plant_art, plant, tile, journal=None, player=None):
    """What the panel should show, as a dict. With a journal, plants you haven't identified
    show only what you can see."""
    if plant is not None and getattr(plant, "critter", False):
        return describe_critter(world, plant, journal, player)
    if plant is not None and getattr(plant, "sign", False):
        return describe_sign(world, plant, journal, player)
    if plant is not None and getattr(plant, "wrack", False):
        return describe_wrack(world, plant, player)
    if plant is not None and plant.species is None:
        return describe_thing(world, plant_art, plant, journal)
    guide = None
    if plant is not None and journal is not None:
        key, conf, tops, sure = journal.field_name(world, plant)
        if key is None:
            return describe_unknown(world, plant_art, plant, journal, player)
        guide = (key, conf, sure, guide_lines(world, conf, tops, sure))
    if plant is not None:
        true_sp = plant.species
        sp = true_sp if guide is None else world.species_list[world.sp_index[guide[0]]]     # as named
        fert = world.fertility[plant.y, plant.x]
        moist = world.moisture[plant.y, plant.x]
        t = world.terrain
        art = plant_art.get(plant)
        if plant.size > 1:
            footprint = f"{plant.size} x {plant.size} tiles"
        elif sp.size > 1 and plant.stage in ("mature", "old"):
            footprint = "1 tile (stunted)"
        else:
            footprint = "1 tile"
        title, lines = sp.name, []
        if guide is not None and not guide[2] and guide[1] < UNSURE:
            title += "?"
        var = world.varieties.of(plant) if sp is true_sp else None
        if var is not None and journal is not None:
            if journal.knows_variety(var.key):
                title = var.name
                import textwrap
                lines = textwrap.wrap(VARIETY_NOTES[var.trait].capitalize() + ".", 40)
            else:
                title = f"Unusual {sp.name}"
                lines = ["Something about this one isn't like the", "others. Sample it (E) to find out."]
        under = underground_text(world, plant, journal)
        if not lines and plant.stage in ("sprout", "young") and sp is true_sp:
            helped = float(world.network.helped(np.array([world.sp_index[sp.key]]), np.array([plant.x]), np.array([plant.y]))[0])
            if helped > 0.3 and world.shade[plant.y, plant.x] > sp.shade + 0.15:
                lines = ["Thriving in deeper shade than it", "should stand. How?"]
        if guide is not None:
            lines = guide[3] + lines
        return {
            "title": title,
            "subtitle": f"{plant.stage.capitalize()}, {age_text(plant.age)}",
            "lines": lines,
            "art": art,
            "bars": [
                ("Life", plant.age / plant.lifespan, (120, 190, 90)),
                ("Home", world.suitability(sp, plant.x, plant.y), (230, 200, 90)),   # how well this spot suits it
                ("Soil", fert, (170, 125, 80)),
                ("Water", moist, (80, 140, 210)),
                ("Light", 1 - float(world.shade[plant.y, plant.x]), (240, 220, 120)),
            ],
            "rows": [
                ("Biome", t.biome_name(plant.x, plant.y)),
                ("Favorite soil", f"{sp.soil:.0%}"),
                ("Favorite moisture", f"{sp.water:.0%}"),
                ("Shade", "needs no light" if sp.fungus or "network" in sp.hosts else SHADE_TOLERANCE[min(4, int(sp.shade * 5))]),
                *([("Lives on", host_text(world, sp))] if sp.fungus else []),
                ("Favorite temp", f"{sp.temp:.0f} °C (+/- {sp.temp_range:.0f})"),
                ("Temp here", f"{t.temperature[plant.y, plant.x]:.0f} °C avg, "
                              f"{world.temperature_now(plant.x, plant.y):.0f} now"),
                ("Grown up at", age_text(sp.mature_age).replace(" old", "")),
                ("Seeds reach", f"{sp.seed_range} tile{'s' if sp.seed_range != 1 else ''}"),
                *[(f"This one: {k.lower()}", v) for k, v in genes_describe(plant.genes, true_sp)],
                *([] if true_sp.fungus else [("Putting effort into", effort_text(plant.effort))]),
                *([("Underground", under)] if under else []),
                ("Height", height_text(art)),
                ("Footprint", footprint),
                ("Ground", ground_text(world, plant.x, plant.y)),
                ("Tile", f"{plant.x}, {plant.y}"),
            ],
        }
    if tile is not None:
        tx, ty = tile
        t = world.terrain
        cond = world.trails.condition(tx, ty)
        if (tx, ty) in world.trails.forks:
            title, subtitle = "Fork in the trail", "Mark it (F) to find your way back"
        elif cond and not t.is_water[ty, tx]:
            title, subtitle = CONDITION_NAMES[cond], TRAIL_NOTES[cond]
        elif t.is_water[ty, tx]:
            title = t.kind_name(tx, ty)
            body = world.waters.body_at(tx, ty)
            if body is not None and journal is not None and journal.water_page(world, body):
                title = world.waters.name(body)                   # you've tested it: you know its name
            subtitle = "Shallow: wade, reeds can grow" if t.depth[ty, tx] <= 1 else "Too deep to wade"
            fill = float(world.rivers.wet[ty, tx])
            if fill <= 0:
                subtitle = "Dried up: a thin winter's snow, or a dry spell. It will run again"
            elif fill < 0.5:
                subtitle = "Running low: a trickle between gravel bars"
            if cond:
                title, subtitle = "Ford", "The trail wades across: E to lay stepping stones"
            if t.sea[ty, tx]:
                k = world.ocean.stretch_at(tx, ty)
                if k is not None and journal is not None and journal.water_page(world, ("sea", k)):
                    title = f"The sea off {world.ocean.name(k)}"
                subtitle = "E to fill a sample jar: currents, plankton"
        elif world.shore.ground_name(tx, ty):
            from sim.shore import tide_words
            title = world.shore.ground_name(tx, ty)
            out = world.shore.pools_out(world.time)
            if world.shore.pool[ty, tx]:
                subtitle = ("Clear water left by the tide: look for sea stars" if out
                            else "Under the waves: come back at low tide")
            else:
                subtitle = "Bare rock the waves wash over: mussels and barnacles" if out else "The waves break over it"
        else:
            title, subtitle = t.biome_name(tx, ty), f"{t.kind_name(tx, ty)}, nothing growing"
            from sim.care import bank_tile
            if bank_tile(world, tx, ty):
                subtitle = "Bare bank: E to plant a cutting"
        if world.fires.heat[ty, tx] > 0:
            subtitle = "On fire!"
        elif world.floods.flooded[ty, tx]:
            subtitle = "Under floodwater"
        elif world.day - world.fires.burned_day[ty, tx] < 180:
            subtitle = f"Burned {int(world.day - world.fires.burned_day[ty, tx])} days ago"
        looks = world.water.describe(tx, ty)                 # how the water looks: clear, muddy, green
        tide_row = []
        if world.shore.has_sea and world.terrain.sea_dist[ty, tx] <= 3:
            from sim.shore import tide_words
            tide_row = [("Tide", tide_words(world.time))]
        rows = tide_row + [("Elevation", f"level {t.elevation[ty, tx]}"),
                ("Temp now", f"{world.temperature_now(tx, ty):.0f} °C"),
                ("Temp average", f"{t.temperature[ty, tx]:.0f} \N{DEGREE SIGN}C"),
                ("Tile", f"{tx}, {ty}")]
        waiting = world.seedbank.at(tx, ty)                  # seeds lying dormant in the soil
        if waiting:
            n = sum(c for _, c in waiting)
            names = [sp.name for sp, _ in waiting if journal is not None and journal.known(sp.key)]
            if len(names) < len(waiting):
                names.append("unknown kinds" if len(waiting) - len(names) > 1 else "an unknown kind")
            rows.insert(0, ("Seeds in soil", f"{n}: {', '.join(names)}"))
        return {
            "title": title,
            "subtitle": subtitle,
            "lines": [looks] if looks else [],
            "bars": [("Soil", world.fertility[ty, tx], (170, 125, 80)),
                     ("Water", world.moisture[ty, tx], (80, 140, 210)),
                     ("Light", 1 - float(world.shade[ty, tx]), (240, 220, 120))],
            "rows": rows,
        }
    return {"title": "Inspector", "subtitle": "Point at something to look at it"}


class Inspector:
    def __init__(self):
        self.title_font = pygame.font.Font(None, 21)
        self.font = pygame.font.Font(None, 17)
        self.expanded = False          # I key: show the detail rows too
        self._previews = {}

    def _preview(self, art):
        """The plant's flat + upright images combined, cropped, and scaled up to fit the box."""
        hit = self._previews.get(id(art))
        if hit is None:
            img = art.flat.copy()
            img.blit(art.upright, (0, 0))
            img = img.subsurface(img.get_bounding_rect()).copy()
            w, h = img.get_size()
            scale = max(1, min(PREVIEW_BOX // max(w, 1), PREVIEW_BOX // max(h, 1)))
            hit = self._previews[id(art)] = (art, pygame.transform.scale(img, (w * scale, h * scale)))
        return hit[1]

    def draw(self, screen, info):
        pad, line = 7, self.font.get_linesize()
        bars = info.get("bars", [])
        rows = info.get("rows", []) if self.expanded else []
        lines = info.get("lines", [])
        panel_w = max([PANEL_W] + [self.font.size(t)[0] + 2 * pad for t in lines]
                      + [self.font.size(info.get("subtitle", ""))[0] + 2 * pad + (PREVIEW_BOX + 6 if info.get("art") else 0)])
        preview = self._preview(info["art"]) if info.get("art") else None

        text_h = self.title_font.get_linesize() + line
        header_h = max(text_h, preview.get_height() if preview else 0)
        bar_h = line - 2
        height = (pad + header_h + (4 + len(bars) * bar_h if bars else 0) + (4 + len(lines) * line if lines else 0)
                  + (4 + len(rows) * line if rows else 0) + pad)
        x = config.WINDOW_W - panel_w - 10
        y = config.WINDOW_H - height - 10

        panel = pygame.Surface((panel_w, height), pygame.SRCALPHA)
        panel.fill((16, 18, 26, 210))
        pygame.draw.rect(panel, (255, 240, 150, 70), panel.get_rect(), 1)
        screen.blit(panel, (x, y))

        # Header: small picture, then name and stage.
        tx = x + pad
        if preview:
            screen.blit(preview, (x + pad + (PREVIEW_BOX - preview.get_width()) // 2,
                                  y + pad + header_h - preview.get_height()))
            tx += PREVIEW_BOX + 6
        ty = y + pad + (header_h - text_h) // 2
        screen.blit(self.title_font.render(info["title"], True, TEXT), (tx, ty))
        screen.blit(self.font.render(info.get("subtitle", ""), True, DIM),
                    (tx, ty + self.title_font.get_linesize()))

        # Bars: short label, thin meter, percent.
        cy = y + pad + header_h + 4
        for label, value, color in bars:
            screen.blit(self.font.render(label, True, DIM), (x + pad, cy))
            bx, bw = x + pad + 36, panel_w - pad * 2 - 36 - 32
            pygame.draw.rect(screen, (50, 52, 60), (bx, cy + bar_h // 2 - 2, bw, 4))
            pygame.draw.rect(screen, color, (bx, cy + bar_h // 2 - 2, round(bw * max(0.0, min(1.0, value))), 4))
            pct = self.font.render(f"{value:.0%}", True, TEXT)
            screen.blit(pct, (x + panel_w - pad - pct.get_width(), cy))
            cy += bar_h

        # Free text (signpost directions, notes).
        if lines:
            cy += 4
            for text in lines:
                screen.blit(self.font.render(text, True, TEXT), (x + pad, cy))
                cy += line

        # Detail rows (only when expanded with I).
        if rows:
            cy += 4
            for label, value in rows:
                screen.blit(self.font.render(label, True, DIM), (x + pad, cy))
                v = self.font.render(str(value), True, TEXT)
                screen.blit(v, (x + panel_w - pad - v.get_width(), cy))
                cy += line
