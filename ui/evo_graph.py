"""The web of plants (a page of the journal): every species and every variety the world has grown, as nodes joined
by links, in the style of a notes app's graph view (PLAN.md 13b).

  Hubs       - the kinds of plant (Trees, Shrubs, Grasses & sedges...), each a ring.
  Species    - joined to their kind; a little picture of the plant in a circle, sized by how many
               are alive now. Ones you haven't identified are dark circles with a "?".
  Varieties  - joined to the species they came from: local varieties and white forms
               (sim/varieties.py). Ones you haven't identified show as "?"; ones that have died
               out fade.

The nodes push each other apart and the links pull them together, so the graph settles into
shape on its own. Drag a node to move it, drag the background to pan, wheel to zoom, click a
node to read about it.

Everything is drawn at half resolution with no smoothing and scaled up 2x, so lines, circles
and text come out as crisp pixels like the rest of the game.
"""
import math
import random

import pygame

import config
from sim import genes as G
from sim.journal import CATEGORIES, category
from sim.varieties import NOTES as VARIETY_NOTES

SCALE = 2
W, H = 1040, 590                     # on screen, unless the journal gives another rect
SIDE = 150                           # the details column, canvas pixels
BG = (20, 22, 28)
GRID = (30, 33, 40)
EDGE = (70, 74, 82)
EDGE_HI = (200, 190, 140)
TEXT = (232, 228, 208)
DIM = (150, 148, 132)
FAINT = (88, 88, 82)
GOLD = (255, 230, 150)
HUB_COLORS = {"Trees": (90, 150, 80), "Shrubs": (150, 180, 90), "Cacti & succulents": (170, 170, 110),
              "Grasses & sedges": (196, 186, 92), "Wildflowers & ferns": (222, 130, 176),
              "Wetland & water": (90, 160, 206), "Mushrooms": (204, 158, 110)}


def day_text(day):
    seasons = ("spring", "summer", "autumn", "winter")
    q = config.DAYS_PER_YEAR // 4
    return f"Year {day // config.DAYS_PER_YEAR + 1}, {seasons[(day % config.DAYS_PER_YEAR) // q]}"


class _Specimen:
    """A stand-in plant for drawing a node's picture."""
    def __init__(self, sp, hue=0):
        self.species, self.stage, self.id, self.size, self.growth, self.hue = sp, "mature", 1, 1, 1.0, hue


class Node:
    def __init__(self, nid, kind, x, y):
        self.id, self.kind = nid, kind            # kind: "hub", "species", "variety"
        self.x, self.y, self.vx, self.vy = x, y, 0.0, 0.0
        self.parent = None
        self.label, self.known, self.count, self.faded = "", True, 0, False
        self.color = TEXT
        self.r = 6
        self.sp = None                            # Species, for species and varieties
        self.variety = None
        self.icon_key = None


class EvolutionGraph:
    def __init__(self):
        self.rect = pygame.Rect((config.WINDOW_W - W) // 2, (config.WINDOW_H - H) // 2, W, H)
        self.nodes = {}
        self.font = pygame.font.Font(None, 16)            # drawn without smoothing at canvas size
        self.big = pygame.font.Font(None, 22)
        self.cam_x, self.cam_y, self.zoom = 0.0, 0.0, 1.0
        self.hover = self.selected = None
        self._drag = None                                 # ("node", node) or ("pan", start, cam)
        self._moved = False
        self._icons = {}
        self._rng = random.Random(7)
        self._heat = 1.0                                  # layout energy: high after changes
        self._auto = True                                 # keep everything in view until you pan or zoom

    @property
    def cw(self):                                      # the pixel canvas
        return self.rect.w // SCALE

    @property
    def ch(self):
        return self.rect.h // SCALE

    def show(self):
        """Turned to this page: fit everything in view again."""
        self._auto = True
        self._heat = max(self._heat, 0.3)

    # --- the nodes ---

    def build(self, world, journal):
        """Bring the nodes up to date with the world (keeps positions of nodes already there)."""
        want = {}
        species = world.species_list
        for c in CATEGORIES:
            if any(category(sp) == c for sp in species):
                want[("hub", c)] = None
        for sp in species:
            want[("species", sp.key)] = ("hub", category(sp))
        for v in world.varieties.found.values():
            want[("variety", v.key)] = ("species", v.key[0])
        added = False
        for nid, parent in want.items():
            n = self.nodes.get(nid)
            if n is None:
                p = self.nodes.get(parent) if parent else None
                a = self._rng.uniform(0, 2 * math.pi)
                d = 30 if p else 120
                cx, cy = (p.x, p.y) if p else (0.0, 0.0)
                n = self.nodes[nid] = Node(nid, nid[0], cx + d * math.cos(a), cy + d * math.sin(a))
                added = True
            n.parent = parent
        for nid in [k for k in self.nodes if k not in want]:
            del self.nodes[nid]
        for n in self.nodes.values():
            self._describe(n, world, journal)
        if added:
            self._heat = 1.0

    def _describe(self, n, world, journal):
        if n.kind == "hub":
            n.label, n.color, n.r = n.id[1], HUB_COLORS.get(n.id[1], TEXT), 7
            n.known = True
            return
        if n.kind == "species":
            sp = world.species_list[world.sp_index[n.id[1]]]
            n.sp, n.known = sp, journal.known(sp.key)
            n.count = world.counts[sp.key]
            n.label = sp.name if n.known else "? ? ?"
            n.color = sp.flower_color or sp.leaf_color
            n.icon_key = (sp.key, 0)
        else:
            v = world.varieties.found[n.id[1]]
            sp = world.species_list[world.sp_index[v.key[0]]]
            n.sp, n.variety = sp, v
            n.known = journal.knows_variety(v.key)
            n.count, n.faded = v.count, v.gone(world.day)
            n.label = v.name if n.known else "? ? ?"
            white = v.trait == "white"
            n.color = (236, 236, 228) if white else (sp.flower_color or sp.leaf_color)
            n.icon_key = (sp.key, G.WHITE if white else 0)
        n.r = 5 + min(7, int(1.6 * math.log10(1 + n.count)))
        if n.kind == "variety":
            n.r = max(4, n.r - 1)

    # --- layout: springs along the links, everyone pushing everyone apart ---

    def step(self, dt):
        nodes = list(self.nodes.values())
        if not nodes or self._heat < 0.02:
            return
        k = min(dt, 0.05) * 60 * self._heat
        for a in nodes:
            pull = 0.012 if a.kind == "hub" else 0.004     # a gentle pull to the middle
            fx = -a.x * pull
            fy = -a.y * pull
            for b in nodes:
                if b is a:
                    continue
                dx, dy = a.x - b.x, a.y - b.y
                d2 = dx * dx + dy * dy + 1.0
                if d2 < 120 * 120:
                    f = (220.0 if a.kind == "hub" and b.kind == "hub" else 80.0) / d2
                    fx += dx * f
                    fy += dy * f
            p = self.nodes.get(a.parent) if a.parent else None
            if p is not None:
                rest = 46 if a.kind == "species" else 20
                dx, dy = p.x - a.x, p.y - a.y
                d = math.hypot(dx, dy) or 1.0
                f = (d - rest) * 0.02
                fx += dx / d * f
                fy += dy / d * f
                p.vx -= dx / d * f * 0.5
                p.vy -= dy / d * f * 0.5
            a.vx = (a.vx + fx) * 0.82
            a.vy = (a.vy + fy) * 0.82
        for a in nodes:
            if self._drag and self._drag[0] == "node" and self._drag[1] is a:
                a.vx = a.vy = 0.0
                continue
            a.x += max(-6.0, min(6.0, a.vx)) * k
            a.y += max(-6.0, min(6.0, a.vy)) * k
        self._heat = max(0.0, self._heat * 0.995 - 0.0005)

    # --- view ---

    def _to_canvas(self, x, y):
        pw = self.cw - SIDE
        return (pw / 2 + (x - self.cam_x) * self.zoom, self.ch / 2 + (y - self.cam_y) * self.zoom)

    def _from_canvas(self, cx, cy):
        pw = self.cw - SIDE
        return ((cx - pw / 2) / self.zoom + self.cam_x, (cy - self.ch / 2) / self.zoom + self.cam_y)

    def _origin(self):
        return self.rect.topleft

    def _canvas_pos(self, pos):
        x0, y0 = self._origin()
        return (pos[0] - x0) / SCALE, (pos[1] - y0) / SCALE

    def _node_at(self, cx, cy):
        best, bd = None, 1e9
        for n in self.nodes.values():
            x, y = self._to_canvas(n.x, n.y)
            d = math.hypot(cx - x, cy - y)
            if d <= max(4, n.r * min(1.6, self.zoom)) + 2 and d < bd:
                best, bd = n, d
        return best

    # --- input ---

    def event(self, ev):
        if ev.type == pygame.MOUSEWHEEL:
            self._auto = False
            self.zoom = max(0.3, min(3.0, self.zoom * (1.15 if ev.y > 0 else 1 / 1.15)))
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            cx, cy = self._canvas_pos(ev.pos)
            if cx > self.cw - SIDE:
                return
            n = self._node_at(cx, cy)
            self._moved = False
            self._drag = ("node", n) if n else ("pan", (cx, cy), (self.cam_x, self.cam_y))
        elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
            if self._drag and self._drag[0] == "node" and not self._moved:
                self.selected = self._drag[1]
            elif self._drag and self._drag[0] == "pan" and not self._moved:
                self.selected = None
            self._drag = None
        elif ev.type == pygame.MOUSEMOTION:
            cx, cy = self._canvas_pos(ev.pos)
            self.hover = self._node_at(cx, cy) if cx <= self.cw - SIDE else None
            if self._drag:
                self._moved = True
                if self._drag[0] == "node":
                    n = self._drag[1]
                    n.x, n.y = self._from_canvas(cx, cy)
                    self._heat = max(self._heat, 0.4)
                else:
                    (sx, sy), (ox, oy) = self._drag[1], self._drag[2]
                    self._auto = False
                    self.cam_x = ox - (cx - sx) / self.zoom
                    self.cam_y = oy - (cy - sy) / self.zoom

    # --- drawing ---

    def _icon(self, plant_art, n, size):
        key = (n.icon_key, size)
        hit = self._icons.get(key)
        if hit is None:
            art = plant_art.get(_Specimen(n.sp, n.icon_key[1]), 1.0, "fruiting" if n.sp.fungus else "green")
            img = art.flat.copy()
            img.blit(art.upright, (0, 0))
            rect = img.get_bounding_rect()
            if rect.w and rect.h:
                img = img.subsurface(rect).copy()
            w, h = img.get_size()
            f = size / max(w, h)
            hit = self._icons[key] = pygame.transform.scale(img, (max(1, round(w * f)), max(1, round(h * f))))
        return hit

    def _text(self, canvas, text, pos, color=TEXT, font=None, center=False):
        img = (font or self.font).render(text, False, color)
        x, y = pos
        if center:
            x -= img.get_width() // 2
        canvas.blit((font or self.font).render(text, False, (0, 0, 0)), (x + 1, y + 1))
        canvas.blit(img, (x, y))

    def _fit(self):
        if not self.nodes:
            return
        xs = [n.x for n in self.nodes.values()]
        ys = [n.y for n in self.nodes.values()]
        w, h = max(xs) - min(xs) + 60, max(ys) - min(ys) + 50
        self.zoom = max(0.3, min(2.0, (self.cw - SIDE) / w, (self.ch - 30) / h))
        self.cam_x, self.cam_y = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2 + 4

    def draw(self, screen, world, journal, plant_art, dt=0.016, rect=None):
        if rect is not None:
            self.rect = pygame.Rect(rect)
        self.build(world, journal)
        self.step(dt)
        if self._auto:
            self._fit()
        canvas = pygame.Surface((self.cw, self.ch))
        canvas.fill(BG)
        pw = self.cw - SIDE
        # dotted grid that moves with the view
        step = max(8, int(24 * self.zoom))
        gx, gy = self._to_canvas(0, 0)
        for x in range(int(gx % step), pw, step):
            for y in range(int(gy % step), self.ch, step):
                canvas.set_at((x, y), GRID)
        focus = self.hover or self.selected
        near = set()
        if focus is not None:
            near = {focus.id, focus.parent} | {n.id for n in self.nodes.values() if n.parent == focus.id}
        # links
        for n in self.nodes.values():
            p = self.nodes.get(n.parent) if n.parent else None
            if p is None:
                continue
            a, b = self._to_canvas(n.x, n.y), self._to_canvas(p.x, p.y)
            hi = focus is not None and (n.id in near and p.id in near)
            color = EDGE_HI if hi else (FAINT if n.faded else EDGE)
            pygame.draw.line(canvas, color, (round(a[0]), round(a[1])), (round(b[0]), round(b[1])))
        # nodes, smallest last so they stay visible on top of big ones
        zr = min(1.6, max(0.6, self.zoom))
        for n in sorted(self.nodes.values(), key=lambda n: -n.r):
            x, y = self._to_canvas(n.x, n.y)
            if x < -20 or x > pw + 20 or y < -20 or y > self.ch + 20:
                continue
            x, y = round(x), round(y)
            r = max(3, round(n.r * zr))
            dim = focus is not None and n.id not in near
            if n.kind == "hub":
                pygame.draw.circle(canvas, BG, (x, y), r)
                pygame.draw.circle(canvas, n.color, (x, y), r, 2)
                pygame.draw.circle(canvas, n.color, (x, y), max(1, r // 3))
                continue
            ring = n.color if n.known else FAINT
            if n.faded or dim:
                ring = tuple(c // 2 + 10 for c in ring)
            pygame.draw.circle(canvas, (34, 36, 44) if n.known else (26, 27, 32), (x, y), r)
            pygame.draw.circle(canvas, ring, (x, y), r, 1)
            if n is self.selected:
                pygame.draw.circle(canvas, GOLD, (x, y), r + 2, 1)
            if n.known and r >= 5:
                icon = self._icon(plant_art, n, 2 * r - 3)
                if n.faded or dim:
                    icon = icon.copy()
                    icon.set_alpha(110)
                canvas.blit(icon, (x - icon.get_width() // 2, y - icon.get_height() // 2))
            elif not n.known:
                self._text(canvas, "?", (x, y - 5), DIM if not dim else FAINT, center=True)
        # labels: hubs always; the rest when zoomed in, or for the node in focus and its links
        for n in self.nodes.values():
            x, y = self._to_canvas(n.x, n.y)
            if x < 0 or x > pw or y < 0 or y > self.ch:
                continue
            show = n.kind == "hub" or self.zoom >= 1.7 or n.id in near
            if show:
                r = max(3, round(n.r * zr))
                color = n.color if n.kind == "hub" else (TEXT if n.known else DIM)
                self._text(canvas, n.label, (round(x), round(y) + r + 2), color, center=True)
        self._details(canvas, world, journal, pw)
        # frame and title
        pygame.draw.rect(canvas, (110, 104, 80), canvas.get_rect(), 1)
        self._text(canvas, "Web of plants", (6, 5), GOLD, self.big)
        screen.blit(pygame.transform.scale(canvas, (self.cw * SCALE, self.ch * SCALE)), self._origin())

    def _details(self, canvas, world, journal, pw):
        pygame.draw.rect(canvas, (26, 28, 36), (pw, 0, SIDE, self.ch))
        pygame.draw.line(canvas, (70, 68, 56), (pw, 4), (pw, self.ch - 5))
        x, y = pw + 8, 10
        n = self.selected or self.hover
        species = [nn for nn in self.nodes.values() if nn.kind == "species"]
        varieties = [nn for nn in self.nodes.values() if nn.kind == "variety"]
        if n is None:
            lines = [(f"{sum(s.known for s in species)} of {len(species)} species known", TEXT),
                     (f"{len(varieties)} varieties have arisen", TEXT),
                     (f"{sum(v.known for v in varieties)} of them identified", TEXT),
                     (f"{sum(v.faded for v in varieties)} died out", DIM), ("", DIM),
                     ("Varieties branch off their species as plants adapt to where they grow. "
                      "Find the ? ones out in the field.", DIM)]
            for text, color in lines:
                for part in _wrap(self.font, text, SIDE - 14) or [""]:
                    self._text(canvas, part, (x, y), color)
                    y += 11
            return
        for part in _wrap(self.font, n.label, SIDE - 14):
            self._text(canvas, part, (x, y), n.color if n.kind == "hub" else GOLD)
            y += 11
        y += 3
        def row(text, color=DIM):
            nonlocal y
            for part in _wrap(self.font, text, SIDE - 14):
                self._text(canvas, part, (x, y), color)
                y += 11
        if n.kind == "hub":
            kids = [s for s in species if s.parent == n.id]
            row(f"{len(kids)} species, {sum(k.known for k in kids)} known")
            return
        if not n.known:
            row("Not identified yet." if n.kind == "species" else
                f"A variety of {n.sp.name if journal.known(n.sp.key) else 'a plant you do not know'}.")
            row("Find one in the field and study a sample at the lab.")
            return
        if n.kind == "species":
            row(category(n.sp))
            row(f"About {n.count} alive now")
            kids = [v for v in varieties if v.parent == n.id]
            if kids:
                row(f"{len(kids)} varieties, {sum(k.known for k in kids)} identified")
            else:
                row("No varieties yet")
            return
        v = n.variety
        row("A form (a rare sport)" if v.trait == "white" else "A local variety", TEXT)
        row(f"Of {n.sp.name}")
        row(VARIETY_NOTES[v.trait].capitalize() + ".")
        row(f"First seen {day_text(v.first_day)}, {world.terrain.biome_name(*v.where).lower()}")
        row("Died out" if v.gone(world.day) else
            "Waiting as seed in the soil" if v.count == 0 else f"{v.count} alive now (most: {v.peak})")


def _wrap(font, text, width):
    words, lines, line = text.split(), [], ""
    for w in words:
        trial = f"{line} {w}".strip()
        if font.size(trial)[0] > width and line:
            lines.append(line)
            line = w
        else:
            line = trial
    if line:
        lines.append(line)
    return lines
