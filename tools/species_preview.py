"""Draw species the way the game draws them, at every stage and through the seasons, to check a
new or changed species before playing.

    .venv\\Scripts\\python.exe tools\\species_preview.py                 every species
    .venv\\Scripts\\python.exe tools\\species_preview.py oak aspen       just these
    .venv\\Scripts\\python.exe tools\\species_preview.py --out me.png oak

Writes previews/species.png (or --out). It loads the species data first, so a mistake in a data
file shows up here with the same message the game would give.
"""
import math
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame

from sim.species import SPECIES, SpeciesError  # noqa: E402  (checks the data files)

ZOOM = 3
CELL_W = 44                                   # art pixels per picture, across
STAGES = ("sprout", "young", "mature", "old")


class Sample:
    """Just enough of a plant for the art code."""
    def __init__(self, sp, stage, n):
        self.species, self.stage, self.id, self.hue = sp, stage, n, 0
        self.size = sp.size if stage in ("mature", "old") else 1
        age = {"sprout": 0.1, "young": 0.6, "mature": 2.0, "old": 6.0}[stage] * sp.mature_age
        self.growth = 0.3 + 1.3 * (1 - math.exp(-age / (sp.mature_age * 2.5)))


def looks(sp):
    """(label, stage, look) for each picture of a species."""
    if sp.fungus:
        return [("fruiting", "mature", "fruiting"), ("old", "old", "fruiting")]
    out = [(s, s, "green") for s in STAGES]
    winter = {"deciduous": "bare", "herb": "dormant", "dieback": "hidden", "evergreen": "green"}[sp.leaves]
    out += [("spring", "mature", "budding"), ("flowers", "mature", "bloom"),
            ("autumn", "mature", "autumn" if sp.leaves == "deciduous" else "turning"),
            ("winter", "mature", winter)]
    return out


def main(args):
    out = os.path.join(ROOT, "previews", "species.png")
    if "--out" in args:
        i = args.index("--out")
        out = args[i + 1]
        args = args[:i] + args[i + 2:]
    unknown = [k for k in args if k not in SPECIES]
    if unknown:
        sys.exit(f"No species called: {', '.join(unknown)}")
    chosen = [SPECIES[k] for k in args] or list(SPECIES.values())

    pygame.init()
    pygame.display.set_mode((1, 1))
    from render.plant_art import PlantArt                      # (needs a display for its images)
    art = PlantArt()
    font = pygame.font.Font(None, 16)
    label_w = 150
    cols = max(len(looks(sp)) for sp in chosen)
    rows = []                                                  # per species: its pictures
    for r, sp in enumerate(chosen):
        rows.append([(label, art.get(Sample(sp, stage, r), 1.0, look)) for label, stage, look in looks(sp)])
    # Each row as tall as its tallest picture (pictures stand on a line 6 pixels from the bottom).
    heights = [max(34, max(a.anchor[1] for _, a in pics) + 12) for pics in rows]
    sheet = pygame.Surface((label_w + cols * CELL_W * ZOOM, 20 + sum(heights) * ZOOM))
    sheet.fill((60, 72, 52))
    for c, name in enumerate(("sprout", "young", "mature", "old", "spring", "flowers", "autumn", "winter")):
        sheet.blit(font.render(name, True, (230, 230, 210)), (label_w + c * CELL_W * ZOOM + 6, 4))
    y0 = 20
    for sp, pics, h in zip(chosen, rows, heights):
        pygame.draw.line(sheet, (48, 58, 42), (0, y0), (sheet.get_width(), y0))
        sheet.blit(font.render(sp.name, True, (240, 240, 220)), (6, y0 + 6))
        sheet.blit(font.render(f"{sp.key} ({sp.form})", True, (180, 190, 160)), (6, y0 + 22))
        for c, (label, a) in enumerate(pics):
            cell = pygame.Surface((CELL_W, h), pygame.SRCALPHA)
            pos = (CELL_W // 2 - a.anchor[0], h - 6 - a.anchor[1])
            cell.blit(a.flat, pos)
            cell.blit(a.upright, pos)
            sheet.blit(pygame.transform.scale(cell, (CELL_W * ZOOM, h * ZOOM)), (label_w + c * CELL_W * ZOOM, y0))
            if sp.fungus:
                sheet.blit(font.render(label, True, (180, 190, 160)), (label_w + c * CELL_W * ZOOM + 6, y0 + 6))
        y0 += h * ZOOM
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    pygame.image.save(sheet, out)
    print(f"{len(chosen)} species -> {out}")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except SpeciesError as e:
        sys.exit(f"Species data problem: {e}")
