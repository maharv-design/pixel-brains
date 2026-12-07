"""Shadows cast by the sun: trees, bushes, boulders and the lab throw a shadow on the ground
that follows the time of day. Long and leaning one way in the morning, short at noon, long the
other way toward evening, fading under clouds and gone at night. They fall the same way as the
shade the simulation uses (toward +x, away from the light), just swinging through the day.

How it stays cheap:
  * Shadows are painted into blocks (like the plants, see renderer.py: only the blocks near the
    camera exist), and only rebuilt when the sun has moved on a step (16 steps across the day)
    or something changed.
  * When the sun moves on, the next layer is built in the background a few milliseconds per
    frame, then cross-faded in over a couple of seconds, so shadows glide instead of jumping.
  * Overlapping shadows don't get darker (a real shadow is a shadow): they're combined with
    "max", not stacked.
  * At fast speeds (no day and night on screen) the sun stays put in the afternoon.
"""
import math
import time

import pygame

from render.iso import TH, TW
from sim.forms import FORMS
from sim.weather import CLEAR, CLOUDY, FOG, RAIN, STORM

STEPS = 16                  # sun positions across the day
DEFAULT_STEP = 10           # where the sun stays at fast speeds (afternoon)
SHADOW = (18, 22, 40)       # a cool, dark blue-black
ALPHA = 80                  # how dark a shadow is in full sun
FADE = 2.0                  # seconds to cross-fade to the next sun position
BUDGET = 0.003              # seconds per frame spent building shadow blocks
REACH = 80                  # art pixels: no shadow reaches farther than this from its caster
SUNNY = {CLEAR: 1.0, CLOUDY: 0.35, RAIN: 0.15, STORM: 0.05, FOG: 0.15}
CASTS = tuple(k for k, f in FORMS.items() if f.shadow)


def sun_for(world, fast):
    """(step, season) for the sun right now, or None at night."""
    if fast:
        return DEFAULT_STEP, 1
    c = world.climate
    length = c.day_length(world.time)
    rise = 0.5 - length / 2
    u = ((world.time % 1.0) - rise) / length
    if not 0 < u < 1:
        return None
    season = int(c.phase(world.time) * 4) % 4
    return min(STEPS - 1, int(u * STEPS)), season


def shadow_vector(step, season):
    """Direction (in tiles, x and y) and how long a shadow is per unit of height, and how
    stretched a round crown's shadow is."""
    u = (step + 0.5) / STEPS
    peak = 0.75 + 0.25 * math.cos(season * math.pi / 2 - math.pi / 2)   # higher sun in summer
    elev = max(0.12, math.sin(math.pi * u) * peak)
    turn = (u - 0.5) * math.pi * 0.85                                   # sweeps across the day
    length = min(3.0, 1 / math.tan(elev))
    return math.cos(turn), math.sin(turn), length, min(2.4, 1 / math.sin(elev))


def iso(dx, dy):
    return (dx - dy) * TW / 2, (dx + dy) * TH / 2


class ShadowLayer:
    def __init__(self, renderer):
        self.r = renderer
        self.layers = [{}, {}]      # two sets of blocks (current and next sun position): block -> surface
        self.cur = 0
        self.key = None             # the sun position the current layer shows
        self.next_key = None        # ...and the one being built
        self.todo = []              # blocks of the next layer still to build
        self.fade_start = None
        self.dirty = set()          # blocks of the current layer to rebuild (plants changed)
        self._sprites = {}
        self._cut = {}
        self._sizes = {}

    # --- bookkeeping ---

    def touch(self, rect):
        """Something changed in rect: its shadows (which reach REACH pixels) need repainting."""
        big = rect.inflate(2 * REACH, 2 * REACH)
        loaded = self.r.loaded
        blocks = [b for b in self.r.blocks_in(big) if b in loaded]
        self.dirty.update(blocks)
        if self.next_key is not None:
            self.todo += [b for b in blocks if b not in self.todo]

    def load(self, b):
        """A block was just baked: give it its shadows."""
        if self.key is not None:
            self._build_block(self.cur, self.key, *b)
        if self.next_key is not None:
            self._build_block(1 - self.cur, self.next_key, *b)

    def forget(self, b):
        for layer in self.layers:
            layer.pop(b, None)
        self.dirty.discard(b)
        if b in self.todo:
            self.todo.remove(b)

    def update(self, key, now, view):
        """Keep up with the sun: start building the next layer when it moves on, build a bit
        each frame, and finish the cross-fade."""
        if key is not None and self.key is None:
            self.key = key
            self._build_all(self.cur, key)
            self.dirty.clear()
            return
        if self.fade_start is not None and now - self.fade_start >= FADE:
            self.cur, self.key, self.next_key, self.fade_start = 1 - self.cur, self.next_key, None, None
            self.dirty.update(self.todo)        # blocks queued during the fade: repaint them now
            self.todo = []
        if key is not None and key != self.key and self.next_key is None and self.fade_start is None:
            self.next_key = key
            self.todo = sorted(self.r.loaded, key=lambda b: not view.collidepoint(b[0] * 128, b[1] * 128))
        deadline = time.perf_counter() + BUDGET
        while self.todo and time.perf_counter() < deadline:
            self._build_block(1 - self.cur, self.next_key, *self.todo.pop(0))
        if self.next_key is not None and not self.todo and self.fade_start is None:
            self.fade_start = now
        if self.key is None:                    # no sun yet (a game started at night): the whole
            self.dirty.clear()                  # layer is built when it comes up
            return
        while self.dirty and time.perf_counter() < deadline:
            self._build_block(self.cur, self.key, *self.dirty.pop())

    def draw(self, canvas, src, strength, now):
        """Blend the visible patch of the shadow layer(s) onto the canvas."""
        if strength <= 0.01 or self.key is None:
            return
        f = 0.0 if self.fade_start is None else min(1.0, (now - self.fade_start) / FADE)
        blocks = self.r.blocks_in(src)
        for i, weight in ((self.cur, 1 - f), (1 - self.cur, f)):
            if weight > 0.01:
                layer = self.layers[i]
                a = int(255 * strength * weight)
                for b in blocks:
                    page = layer.get(b)
                    if page is not None:
                        page.set_alpha(a)
                        canvas.blit(page, (b[0] * 128 - src.x, b[1] * 128 - src.y))

    # --- painting ---

    def _build_all(self, i, key):
        for b in list(self.r.loaded):
            self._build_block(i, key, *b)

    def _build_block(self, i, key, bx, by):
        if (bx, by) not in self.r.loaded:
            return
        page = self.layers[i].get((bx, by))
        if page is None:
            page = self.layers[i][(bx, by)] = pygame.Surface((128, 128), pygame.SRCALPHA)
        else:
            page.fill((0, 0, 0, 0))
        rect = pygame.Rect(bx * 128, by * 128, 128, 128)
        blits = []
        for depth, obj, spot in self.r.objects_in(rect.inflate(2 * REACH, 2 * REACH)):
            caster = self._caster(obj, spot)
            if caster is None:
                continue
            img, ox, oy = self._shadow(obj, spot, caster, key)
            if img is not None:
                blits.append((img, (round(spot[1] + ox) - rect.x, round(spot[2] + oy) - rect.y)))
        page.fblits(blits, pygame.BLEND_RGBA_MAX)

    def _caster(self, obj, spot):
        """(kind, height px, crown radius px) for things that cast a shadow, else None."""
        if obj.species is not None:
            if obj.species.form not in CASTS:
                return None
            kind = {"tree": "tree", "conifer": "cone"}.get(obj.species.form, "blob")
        elif obj.kind in ("boulder", "lab"):
            kind = "box" if obj.kind == "lab" else "blob"
        else:
            return None
        art = spot[5]
        size = self._sizes.get(id(art))
        if size is None:
            rect = art.upright.get_bounding_rect()
            size = self._sizes[id(art)] = (art, max(1, art.anchor[1] - rect.top), max(1, rect.w / 2))
        return kind, size[1], size[2]

    def _shadow(self, obj, spot, caster, key):
        """The shadow image for one caster (and where it goes relative to its anchor), with any
        part that would fall behind a nearer hill cut away."""
        kind, h, r = caster
        bucket = (kind, int(h // 3), int(r // 2), key)
        hit = self._cut.get((obj.id, bucket))
        if hit is not None:
            return hit
        img, ox, oy = self._sprite(bucket)
        if img is not None and self.r.iso.occlusion[obj.y, obj.x] > -2 - h:
            # Hills: hide shadow pixels where the ground drawn there is well in front of the caster.
            iso = self.r.iso
            x0, y0 = round(spot[1] + ox), round(spot[2] + oy)
            w, hh = img.get_size()
            bx0, by0 = max(0, x0), max(0, y0)
            bx1, by1 = min(iso.size[0], x0 + w), min(iso.size[1], y0 + hh)
            dx, dy, length, _ = shadow_vector(*key)
            reach = spot[3] + max(0.0, (dx + dy)) * h / 12 * length + 1.5
            if bx1 > bx0 and by1 > by0 and iso.depth_exceeds(bx0, by0, bx1, by1, reach):
                hide = iso.depth_region(bx0, by0, bx1, by1) > reach
                if hide.any():
                    img = img.copy()
                    alpha = pygame.surfarray.pixels_alpha(img)
                    alpha[bx0 - x0:bx1 - x0, by0 - y0:by1 - y0][hide.T] = 0
                    del alpha
        hit = (img, ox, oy)
        if len(self._cut) > 30000:
            self._cut.clear()
        self._cut[(obj.id, bucket)] = hit
        return hit

    def _sprite(self, bucket):
        """A shadow shape on the ground, worked out in tiles and projected to iso pixels."""
        hit = self._sprites.get(bucket)
        if hit is not None:
            return hit
        kind, hb, rb, key = bucket
        h, r = hb * 3 + 1.5, rb * 2 + 1
        dx, dy, length, stretch = shadow_vector(*key)
        px, py = -dy, dx                                    # across the shadow
        shapes = []
        if kind == "box":                                   # the lab: footprint plus its roof, pushed along
            foot = [(-1.4, -1.4), (1.4, -1.4), (1.4, 1.4), (-1.4, 1.4)]
            top = [(x + dx * h / 12 * length, y + dy * h / 12 * length) for x, y in foot]
            shapes.append(convex_hull(foot + top))
        else:
            rt = r / 9                                      # crown radius, in tiles
            if kind == "cone":                              # a pointed spire: crown base circle + apex
                base = h * 0.22 / 12 * length
                apex = h / 12 * length
                shapes.append([(-px * 0.08, -py * 0.08), (px * 0.08, py * 0.08),
                               (dx * base + px * 0.06, dy * base + py * 0.06),
                               (dx * base - px * 0.06, dy * base - py * 0.06)])
                ring = [(dx * (base + rt * 0.6 + math.cos(a) * rt * 0.6 * stretch) + px * math.sin(a) * rt,
                         dy * (base + rt * 0.6 + math.cos(a) * rt * 0.6 * stretch) + py * math.sin(a) * rt)
                        for a in (2 * math.pi * k / 16 for k in range(16))]
                shapes.append(convex_hull(ring + [(dx * apex, dy * apex)]))
            elif kind == "tree":
                center = max(rt, (h - r) / 12 * length)
                trunk_end = max(0.0, center - rt * stretch)
                shapes.append([(-px * 0.08, -py * 0.08), (px * 0.08, py * 0.08),
                               (dx * trunk_end + px * 0.06, dy * trunk_end + py * 0.06),
                               (dx * trunk_end - px * 0.06, dy * trunk_end - py * 0.06)])
            else:
                center = h * 0.45 / 12 * length
            pts = []
            for k in range(20 if kind != "cone" else 0):
                a = 2 * math.pi * k / 20
                along, across = math.cos(a) * rt * stretch, math.sin(a) * rt
                pts.append((dx * (center + along) + px * across, dy * (center + along) + py * across))
            if pts:
                shapes.append(pts)
        polys = [[iso(x, y) for x, y in shape] for shape in shapes]
        xs = [p[0] for poly in polys for p in poly]
        ys = [p[1] for poly in polys for p in poly]
        x0, y0 = math.floor(min(xs)) - 1, math.floor(min(ys)) - 1
        w, hh = math.ceil(max(xs)) - x0 + 2, math.ceil(max(ys)) - y0 + 2
        img = pygame.Surface((w, hh), pygame.SRCALPHA)
        for poly in polys:
            pygame.draw.polygon(img, (*SHADOW, ALPHA), [(x - x0, y - y0) for x, y in poly])
        hit = self._sprites[bucket] = (img, x0, y0)
        return hit


def convex_hull(points):
    pts = sorted(set(points))
    if len(pts) < 3:
        return pts
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]
