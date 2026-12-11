"""Draws the world on the screen.

Speed trick: plants and things (boulders, logs, the lab...) almost never change, so they aren't
drawn one by one every frame. They're painted once, at art resolution, into two layers, just like
the ground:
  flat layer    - the ground with the flat parts of plants on it (grass carpets, shadows)
  upright layer - everything that sticks up (stems, bushes, trees, boulders, the lab)
Each frame just copies the visible patch of these layers and scales it up once, so the cost
hardly depends on how many plants there are. When something changes (a plant is born, dies or
grows into a new look, a log rots) only the 128 x 128 pixel blocks it touches are repainted,
within a small time budget per frame (blocks on screen first).

The map is far too big to keep all of it painted, so every layer (ground, plants, shadows, snow,
burn scars, floodwater, data overlays) exists only in the blocks around the camera: the blocks
on screen are painted the moment they're needed, the ring just beyond a few per frame (so as you
walk on they're ready), and blocks well behind you are forgotten.

On top of that, drawn live each frame:
  * the character, and whatever stands in front of it re-drawn over it (tall things see-through),
  * low plants right around the character (grass, flowers, ferns, reeds...): lifted out of the
    baked layer while you walk through them, so they can lean away from you and spring back
    (their block is repainted without them, which takes well under a millisecond),
  * wind: on a breezy day the low plants in the blocks around you are left out of the baked
    layer and painted each frame at art resolution, leaning with gusts that roll across the
    meadow in the wind's direction (the region follows you a block at a time, and the lean
    fades out toward its edge so you don't see where it stops),
  * water glints, fish rings, splashes, butterflies, falling leaves and fireflies (render/life.py),
  * wildfire flames, smoke, embers and glow (render/fire_fx.py),
Burn scars and floodwater are layers like the snow, repainted (the blocks in view) when a tile
finishes burning or the water level changes.
  * plants that are fading in or out (FADE_TIME), so births and deaths don't pop,
  * light and weather (render/atmosphere.py).

Smoothness: positions are kept in "art pixels" as floats and everything goes through
    screen = (art_position - view_left) * zoom
so things move by single SCREEN pixels instead of whole art pixels. Zoom glides between whole
numbers and is crisp when it settles.

Hills hide things: a plant behind a hill is cut where nearer ground covers it (iso.depth_region),
once per plant picture, before it's painted into the layers.

Draw order: (flat layer, snow, data overlay, tile highlight, upright layer) composed at art
resolution and scaled once -> fading plants and the character -> what stands in front of the
character -> light and weather.
"""
import math
import time

import numpy as np
import pygame

import config
from render.atmosphere import Atmosphere
from render.critter_art import CritterArt
from sim.critter_sea import DIVE, SEA_MOVES
from render.fire_fx import FireFx
from render.life import Life
from render.iso import BH, LEVELS, PAGE, TH, TW, IsoMap
from render.plant_art import Art, PlantArt
from render.shadows import REACH as SHADOW_REACH, ShadowLayer, sun_for
from sim.critters import CLIMB, FEMALE, FLY, GRAZE, GROWN, PERCH, RUN
from sim import critter_brain as CB
from sim.forms import FORMS
from sim.weather import CLEAR, CLOUDY
from render.sprites import PLAYER_ANCHOR, SIT_ANCHOR, PlayerSprites

W, H = config.WINDOW_W, config.WINDOW_H
SEE_THROUGH = 110       # opacity (of 255) of bushes and trees standing in front of the character
XRAY_ALPHA = 150         # opacity of the upright layer under the Underground overlay (an x-ray)
BLOCK = 128             # the layers are repainted in blocks this many art pixels square
BAKE_BUDGET = 0.004     # seconds per frame spent repainting changed blocks
LOAD_BUDGET = 0.005     # seconds per frame spent painting the blocks just beyond the screen
FRAME_WORK = 0.006      # all the spread-out work together (loading ahead, repainting) per frame
LOAD_MARGIN = 2         # blocks beyond the screen painted ahead of time
KEEP_MARGIN = 3         # blocks beyond the screen kept before they're forgotten
# How far a sprite can reach from its anchor (art pixels): trees stick up a long way.
REACH_SIDE, REACH_UP, REACH_DOWN = 40, 110 + (LEVELS + 1) * BH, 12
# Plants you push through, and how far (art pixels at the tip) they lean away from you.
BENDY = {k: f.bend for k, f in FORMS.items() if f.bend}   # forms that bend, and how far
BEND_REACH = 1.15       # tiles from the character within which plants get pushed
SPRING, DAMPING = 90.0, 8.0
SWAY_HALF = (176, 112)  # half the size (art pixels) of the region around you where plants sway
SWAY_MIN = 0.12         # wind below this: calm, nothing sways
SWAY_EDGE = 48          # art pixels over which the sway fades out at the region's edge


class Camera:
    def __init__(self, x, y):
        self.x, self.y = x, y      # the art-pixel point shown at the middle of the screen
        self.zoom = self.zoom_target = float(config.ZOOM_START)

    def zoom_by(self, steps):
        self.zoom_target = min(max(self.zoom_target + steps, config.ZOOM_MIN), config.ZOOM_MAX)

    def update(self, dt, target_x, target_y):
        k = 1 - math.exp(-config.CAMERA_SMOOTHING * dt)
        self.x += (target_x - self.x) * k
        self.y += (target_y - self.y) * k
        z = 1 - math.exp(-config.ZOOM_SMOOTHING * dt)
        self.zoom += (self.zoom_target - self.zoom) * z
        if abs(self.zoom - self.zoom_target) < 0.004:
            self.zoom = self.zoom_target

    @property
    def left(self):
        return self.x - W / 2 / self.zoom

    @property
    def top(self):
        return self.y - H / 2 / self.zoom

    def to_screen(self, ax, ay):
        return (ax - self.left) * self.zoom, (ay - self.top) * self.zoom

    def to_art(self, sx, sy):
        return sx / self.zoom + self.left, sy / self.zoom + self.top


class Renderer:
    def __init__(self, screen, world):
        self.screen = screen
        self.world = world
        self.iso = IsoMap(world)
        self.plant_art = PlantArt()
        self.critter_art = CritterArt()
        self.critter_hits = []                     # (screen rect, slot) of the animals drawn this frame
        self._sign_spots = {}                      # sign id -> (art x, art y): where it lies
        self._sign_art = {}
        world.critters.perch_spot = self._perch_spot
        self.player_sprites = PlayerSprites()
        self.now = time.perf_counter()
        self.born = {}              # plant id -> (plant, real time it appeared): fading in, not baked yet
        self.ghosts = []            # (dead plant, its spot, real time it died): fading out
        self.old_looks = []         # (plant, previous picture, its rect, real time it changed): fading out
        self.fades = True           # main.py turns this off at high speeds
        self.overlay = None         # name of the data overlay to show, or None
        self.speed = 1.0            # days per second, set by main.py (day/night only shows when slow)
        self.atmosphere = Atmosphere((W, H))
        self._scaled = {}
        self._scaled_zoom = None
        self._occluded = {}         # (id, art id) -> that art with the parts behind hills cut out
        # Per plant/thing: [key, map x, map y, depth, light, art, art cut behind hills, size, rect]
        self._spots = {}
        self._tile_lists = {}                                 # rect -> tiles that can reach it
        self._snow = None
        self._snow_offset = None
        self._snow_key = None
        self._snow_built = -1.0
        self._canvas = None
        self.flashlight = False     # the character is holding a flashlight (after dark)
        self.lifted = {}            # plant id -> [plant, lean, lean speed]: drawn live, bending
        self._bent = {}
        self.wind = 0.0             # wind strength on screen, easing toward the day's wind
        self.wind_x = 1.0           # which way it pushes on screen (-1 left .. 1 right)
        self._wind_angle = 0.0
        self._sway_region = frozenset()   # blocks whose low plants sway (drawn live)
        self._sway_rect = None
        self._sway_anchor = None
        self._sway_list = []        # those plants, back to front
        self._sway_stale = False
        self._sway_built = -99.0

        # The two baked layers (block -> surface, only for the loaded blocks near the camera),
        # and which blocks of them need repainting.
        assert BLOCK == PAGE
        size = self.iso.size
        self.blocks_x, self.blocks_y = math.ceil(size[0] / BLOCK), math.ceil(size[1] / BLOCK)
        self.flat, self.upright = {}, {}
        self.loaded = set()
        self.loaded_version = 0
        self._warm_job = None                 # (block, generator): spots being worked out ahead of time
        self._work_until = 0.0
        self._repaints = 2
        self._view_rect = pygame.Rect(0, 0, 0, 0)
        self._forgot = -99.0
        self.dirty = set()
        world.updated.clear()
        world.updated_count = 0
        world.added.clear()
        world.removed.clear()
        world.changed_things.clear()
        self.shadows = ShadowLayer(self)
        self.life = Life(self)
        self.fire_fx = FireFx(self)
        # Per block: [surface, what it shows (a key), anything to show]
        self._snow_pages, self._scorch_pages, self._flood_pages = {}, {}, {}
        self._wear_pages, self._wear_key = {}, None   # camp spots: the worn ground (sim/camp.py)
        self._bed_pages, self._bed_key, self._bed_dry = {}, None, None
        self._tint_pages, self._tint_key, self._tint_any = {}, None, False
        self._scorch_key = None      # what the burn scars show (fires changed, day) and when built
        self._scorch_char = None
        self._scorch_any = False
        self._flood_level = 0.0      # the level the floodwater is painted at
        self._flood_key = 0
        self._flood_depth = None

    # --- where things are, and what they look like ---

    def _spot(self, obj, key=None):
        """Where a plant or thing is drawn (map pixel, depth, slope light) and its picture, kept
        and reused until it changes. A plant is looked at again each day when it ages."""
        spot = self._spots.get(obj.id)
        if spot is None or spot[7] != obj.size:              # new, or an oak just spread to 2x2
            cx, cy = obj.center
            mx, my = self.iso.world_to_pixel(cx, cy, self.world.terrain.ground_height(cx, cy))
            spot = [None, mx, my, cx + cy, self.iso.light_at(cx, cy), None, None, obj.size, None]
            self._spots[obj.id] = spot
        if key is None:
            key = obj.age if obj.species is not None else getattr(obj, "rot", 0)
        if spot[0] != key or spot[5] is None:
            if obj.species is None:
                art = self.plant_art.thing(obj, spot[4])
            else:
                art = self.plant_art.get(obj, spot[4], self.world.season_look(obj))
            spot[0] = key
            if art is not spot[5]:
                spot[5], spot[6] = art, self._behind_hills(obj, art, spot[1], spot[2])
                w, h = art.upright.get_size()
                spot[8] = pygame.Rect(round(spot[1] - art.anchor[0]), round(spot[2] - art.anchor[1]), w, h)
        return spot

    def _behind_hills(self, obj, art, mx, my):
        """The art with any part hidden behind a hill cut out (worked out once, then cached)."""
        key = (obj.id, id(art))
        hit = self._occluded.get(key)
        if hit is None:
            cx, cy = obj.center
            mask = self._hidden_mask(art.upright.get_size(), art.anchor, mx, my, cx + cy, 0.75 * obj.size,
                                     (obj.x, obj.y))
            if mask is None:
                hit = art
            else:
                hit = Art.__new__(Art)
                hit.flat, hit.upright, hit.anchor = self._cut(art.flat, mask), self._cut(art.upright, mask), art.anchor
            if len(self._occluded) > 40000:
                self._occluded.clear()
            self._occluded[key] = hit
        return hit

    def _hidden_mask(self, size, anchor, mx, my, depth, margin, tile=None):
        """Which pixels of a sprite (anchored at map pixel mx, my) are covered by ground that is
        more than `margin` tiles in front of it? A [x, y] array of booleans, or None if nothing is.
        Below the anchor (the plant's footprint), only ground well in front counts: a rock wall
        hides all of what's behind it, but the plant's own tile mustn't cut off its feet."""
        if tile is not None and self.iso.occlusion[tile[1], tile[0]] <= -2:
            return None                          # nothing in front of it rises that high
        w, h = size
        x0, y0 = round(mx - anchor[0]), round(my - anchor[1])
        bx0, by0 = max(0, x0), max(0, y0)
        bx1, by1 = min(self.iso.size[0], x0 + w), min(self.iso.size[1], y0 + h)
        if bx1 <= bx0 or by1 <= by0 or not self.iso.depth_exceeds(bx0, by0, bx1, by1, depth + margin):
            return None
        ground = self.iso.depth_region(bx0, by0, bx1, by1)
        limit = np.full((by1 - by0, 1), depth + margin, np.float32)
        limit[max(0, y0 + anchor[1] + 1 - by0):] += 2.0
        hide = ground > limit
        if self.iso.is_wall_s is not None:               # a rock wall in front hides all of it
            hide |= (ground > depth + margin) & self.iso.wall_region(bx0, by0, bx1, by1)
        if not hide.any():
            return None
        mask = np.zeros((w, h), bool)
        mask[bx0 - x0:bx1 - x0, by0 - y0:by1 - y0] = hide.T
        return mask

    @staticmethod
    def _cut(surf, mask):
        out = surf.copy()
        alpha = pygame.surfarray.pixels_alpha(out)
        alpha[mask] = 0
        del alpha                               # unlocks the surface
        return out

    def objects_in(self, rect):
        """Every plant and thing whose picture overlaps a rectangle of the map (art pixels),
        sorted back to front, as (depth, object, spot).

        In iso, map x follows (tx - ty) and map y follows (tx + ty), so we only walk the
        diagonals that can reach the rectangle instead of the whole map."""
        world = self.world
        ty, tx = self._tiles_in(rect)
        held = np.flatnonzero(world._plant_mask[ty, tx] | world._thing_mask[ty, tx])
        grid, things, spots, out = world.grid, world.things, self._spots, []
        for ty, tx in zip(ty[held].tolist(), tx[held].tolist()):
            thing = things[ty][tx]
            if thing is not None and thing.x + thing.size - 1 == tx and thing.y + thing.size - 1 == ty:
                spot = spots.get(thing.id) or self._spot(thing)
                if spot[8].colliderect(rect):
                    out.append((spot[3], thing, spot))
            p = grid[ty][tx]
            if p is not None and p.x + p.size - 1 == tx and p.y + p.size - 1 == ty:
                spot = spots.get(p.id) or self._spot(p)      # (looks get updated in _sync)
                if spot[8].colliderect(rect):
                    out.append((spot[3], p, spot))
        out.sort(key=lambda o: o[0])
        return out

    def _tiles_in(self, rect):
        """The tiles whose objects could reach into a rectangle of the map (art pixels), as
        (ty, tx) arrays. In iso, map x follows (tx - ty) and map y follows (tx + ty), so only
        the diagonals that can reach the rectangle are listed. Kept for block-sized rects."""
        key = (rect.x, rect.y, rect.w, rect.h)
        hit = self._tile_lists.get(key)
        if hit is not None:
            return hit
        world, iso = self.world, self.iso
        d0 = math.floor((rect.left - REACH_SIDE - iso.origin_x - TW / 2) / (TW / 2))
        d1 = math.ceil((rect.right + REACH_SIDE - iso.origin_x - TW / 2) / (TW / 2))
        s0 = max(0, math.floor((rect.top - REACH_DOWN - iso.origin_y) / (TH / 2)) - 1)
        s1 = min(world.width + world.height - 2, math.ceil((rect.bottom + REACH_UP - iso.origin_y) / (TH / 2)))
        s = np.arange(s0, s1 + 1)
        lo = np.maximum.reduce([np.zeros_like(s), s - (world.height - 1), np.ceil((d0 + s) / 2).astype(np.int64)])
        hi = np.minimum.reduce([np.full_like(s, world.width - 1), s, np.floor((d1 + s) / 2).astype(np.int64)])
        n = np.maximum(0, hi - lo + 1)
        start = np.repeat(lo - np.cumsum(n) + n, n)          # each tile: its row's lo, less tiles before
        tx = np.arange(int(n.sum())) + start
        ty = np.repeat(s, n) - tx
        hit = (ty, tx)
        if rect.w >= BLOCK:
            if len(self._tile_lists) > 600:
                self._tile_lists.clear()
            self._tile_lists[key] = hit
        return hit

    # --- the baked layers ---

    def blocks_in(self, rect):
        return [(bx, by) for by in range(max(0, rect.top // BLOCK), min(self.blocks_y, rect.bottom // BLOCK + 1))
                for bx in range(max(0, rect.left // BLOCK), min(self.blocks_x, rect.right // BLOCK + 1))]

    def touch(self, rect):
        """Mark the blocks a rectangle (art pixels) overlaps as needing a repaint (and the
        shadows around it). Blocks that aren't loaded are painted fresh when they are."""
        if rect is None:
            return
        loaded = self.loaded
        self.dirty.update(b for b in self.blocks_in(rect) if b in loaded)
        shadows = getattr(self, "shadows", None)
        if shadows is not None:
            shadows.touch(rect)

    def _view_blocks(self, cam, margin):
        z = cam.zoom
        return self.blocks_in(pygame.Rect(int(cam.left) - margin * BLOCK, int(cam.top) - margin * BLOCK,
                                          int(W / z) + 2 * margin * BLOCK, int(H / z) + 2 * margin * BLOCK))

    def _load(self, cam):
        """Paint the blocks around the view that aren't yet: the ones on screen right away, the
        ring around them a few per frame, nearest first; and forget the ones far behind."""
        for b in self._view_blocks(cam, 0):
            if b not in self.loaded:
                self._load_block(b)
        if self.now - self._forgot > 1.0:
            self._forgot = self.now
            keep = set(self._view_blocks(cam, KEEP_MARGIN))
            gone = self.loaded - keep
            for b in gone:
                self.loaded.discard(b)
                self.dirty.discard(b)
                for layer in (self.flat, self.upright, self._snow_pages, self._scorch_pages, self._flood_pages, self._bed_pages, self._tint_pages, self._wear_pages):
                    layer.pop(b, None)
                self.shadows.forget(b)
            if gone:
                self.loaded_version += 1
            ground = set(self._view_blocks(cam, KEEP_MARGIN + 1))   # (neighbors' ground: hills hide things)
            if len(self.iso.pages) > len(ground) + 40:
                self.iso.evict(ground)

    def _prefetch(self, cam):
        """The ring of blocks just beyond the screen, a little at a time: first the ground of a
        block and its neighbors (plants hanging over the edge need to know about hills there),
        then, once that's all there, its plants: at most one block's plants per frame, and only
        if there's time left."""
        ring = [b for b in self._view_blocks(cam, LOAD_MARGIN) if b not in self.loaded]
        if not ring:
            return
        cx, cy = cam.x / BLOCK, cam.y / BLOCK
        b = min(ring, key=lambda b: (b[0] + 0.5 - cx) ** 2 + (b[1] + 0.5 - cy) ** 2)
        start = time.perf_counter()
        budget = min(LOAD_BUDGET, max(0.0, self._work_until - start))
        iso = self.iso
        for dy in (-2, -1, 0, 1, 2):
            for dx in (-2, -1, 0, 1, 2):
                k = (b[0] + dx, b[1] + dy)
                if not iso.has_page(k):
                    iso.page(k)
                    if time.perf_counter() - start > budget * 0.5:
                        return
        # Work out where its plants go and draw any pictures not drawn before, a little each
        # frame (that's the slow part), then paint the block once it's all ready.
        if self._warm_job is None or self._warm_job[0] != b:
            reach = SHADOW_REACH
            rect = pygame.Rect(b[0] * BLOCK - reach, b[1] * BLOCK - reach, BLOCK + 2 * reach, BLOCK + 2 * reach)
            self._warm_job = (b, self._spot_walk(rect))
        gen = self._warm_job[1]
        deadline = start + budget
        for _ in gen:
            if time.perf_counter() > deadline:
                return
        if time.perf_counter() - start < budget * 0.6:
            self._warm_job = None
            self._load_block(b)
            self._warm_overlays(b, start + budget)

    def _spot_walk(self, rect):
        """Work out the spots of everything that could show in rect, one object at a time (a
        generator, so the work can be spread over frames)."""
        world, iso = self.world, self.iso
        d0 = math.floor((rect.left - REACH_SIDE - iso.origin_x - TW / 2) / (TW / 2))
        d1 = math.ceil((rect.right + REACH_SIDE - iso.origin_x - TW / 2) / (TW / 2))
        s0 = max(0, math.floor((rect.top - REACH_DOWN - iso.origin_y) / (TH / 2)) - 1)
        s1 = min(world.width + world.height - 2, math.ceil((rect.bottom + REACH_UP - iso.origin_y) / (TH / 2)))
        grid, things, spots = world.grid, world.things, self._spots
        for s in range(s0, s1 + 1):
            lo = max(0, s - (world.height - 1), math.ceil((d0 + s) / 2))
            hi = min(world.width - 1, s, math.floor((d1 + s) / 2))
            for tx in range(lo, hi + 1):
                ty = s - tx
                for obj in (things[ty][tx], grid[ty][tx]):
                    if obj is not None and obj.id not in spots:
                        self._spot(obj)
                        yield

    def _load_block(self, b):
        self.loaded.add(b)
        self.loaded_version += 1
        self._bake(*b)
        self.shadows.load(b)

    def _near_loaded(self, obj):
        """Is this plant or thing in (or right beside) a loaded block?"""
        spot = self._spots.get(obj.id)
        if spot is not None:
            mx, my = spot[1], spot[2]
        else:
            cx, cy = obj.center
            mx, my = self.iso.world_to_pixel(cx, cy, self.world.terrain.ground_height(cx, cy))
        bx, by = int(mx) // BLOCK, int(my) // BLOCK
        loaded = self.loaded
        return any((bx + dx, by + dy) in loaded for dx in (-1, 0, 1) for dy in (-1, 0, 1))

    def _bake(self, bx, by):
        """Repaint one block of both layers: ground, then flat parts, then upright parts."""
        if (bx, by) not in self.loaded:
            return
        rect = pygame.Rect(bx * BLOCK, by * BLOCK, BLOCK, BLOCK)
        flat = self.iso.page((bx, by)).surface.copy()
        upright = self.upright.get((bx, by))
        if upright is None:
            upright = pygame.Surface((BLOCK, BLOCK), pygame.SRCALPHA)
        else:
            upright.fill((0, 0, 0, 0))
        flats, uprights = [], []
        born, lifted = self.born, self.lifted
        region = self._sway_region
        for depth, obj, spot in self.objects_in(rect):
            if obj.id in born or obj.id in lifted:
                continue                                      # fading in, or bending: drawn live
            if obj.species is not None and (spot[0] != obj.age or spot[7] != obj.size):
                old_rect = spot[8]
                spot = self._spot(obj)
                if spot[8] != old_rect:
                    self.touch(spot[8].union(old_rect))
            if region and self._sways(obj, spot):
                continue                                      # swaying in the wind: drawn live
            art, pos = spot[6], (spot[8].x - rect.x, spot[8].y - rect.y)
            flats.append((art.flat, pos))
            uprights.append((art.upright, pos))
        flat.fblits(flats)
        upright.fblits(uprights)
        self.flat[(bx, by)], self.upright[(bx, by)] = flat, upright

    def _bake_some(self, cam):
        """Repaint changed blocks for up to BAKE_BUDGET seconds, the ones on screen first."""
        if not self.dirty:
            return
        deadline = min(time.perf_counter() + BAKE_BUDGET, self._work_until)
        view = pygame.Rect(int(cam.left) - BLOCK, int(cam.top) - BLOCK,
                           int(W / cam.zoom) + 2 * BLOCK, int(H / cam.zoom) + 2 * BLOCK)
        on_screen = [b for b in self.dirty if view.collidepoint(b[0] * BLOCK, b[1] * BLOCK)]
        for b in on_screen + [b for b in self.dirty if b not in on_screen]:
            self.dirty.discard(b)
            self._bake(*b)
            if time.perf_counter() > deadline:
                break

    # --- keeping up with the world ---

    def _sync(self):
        """Find out what changed in the world since last frame and mark it for repainting."""
        world, now = self.world, self.now
        for p in world.removed:                               # deaths
            spot = self._spots.pop(p.id, None)
            if spot is not None:
                self.touch(spot[8])
                if self.fades and p.id not in self.born:
                    self.ghosts.append((p, spot, now))
            self.born.pop(p.id, None)
            self.lifted.pop(p.id, None)
        if world.added or world.removed:
            self._sway_stale = True
        for p in world.added:                                 # births (far away: painted when loaded)
            if p.alive and self._near_loaded(p):
                spot = self._spot(p)
                if self.fades:
                    self.born[p.id] = (p, now)
                else:
                    self.touch(spot[8])
        world.added.clear()
        world.removed.clear()
        for thing in world.changed_things:                    # logs, markers
            old = self._spots.pop(thing.id, None)
            if old is not None:
                self.touch(old[8])
            if world.things[thing.y][thing.x] is thing and self._near_loaded(thing):
                self.touch(self._spot(thing)[8])
        world.changed_things.clear()

        # Plants that had their daily update since last frame may look different now (grown,
        # flowering, autumn colors). The world lists their slots.
        count = world.updated_count
        objs = world.store.objs
        if count > 1000:
            updated = ()
        else:
            updated = [objs[i] for batch in world.updated for i in batch.tolist()]
            updated = [p for p in updated if p is not None]
        world.updated.clear()
        world.updated_count = 0
        spots = self._spots
        if count > 1000:                                      # very fast: just repaint everything
            self.dirty.update(self.loaded)
        elif len(updated) > 200:
            # Fast: mark where they are; their new looks are fetched when the block is repainted.
            for p in updated:
                spot = spots.get(p.id)
                if spot is not None and p.alive and spot[0] != p.age:
                    self.touch(spot[8])
        else:
            # Slow (live speed): check each one now, so a changed look can fade in.
            for p in updated:
                spot = spots.get(p.id)
                if not p.alive or spot is None or (spot[0] == p.age and spot[7] == p.size):
                    continue
                if (int(spot[1]) // BLOCK, int(spot[2]) // BLOCK) not in self.loaded:
                    continue                                  # (far away: looked at again when it's painted)
                old_art, old_rect = spot[5], spot[8]
                spot = self._spot(p)
                if spot[5] is not old_art:
                    self.touch(old_rect)
                    if p.id not in self.born:
                        self.touch(spot[8])
                        if self.fades:
                            self.old_looks.append((p, old_art, old_rect, now))

        # Fades that finished: births get baked in; the rest just stop being drawn.
        if not self.fades:
            for p, _ in self.born.values():
                if p.id in spots:
                    self.touch(spots[p.id][8])
            self.born.clear()
            self.ghosts.clear()
            self.old_looks.clear()
            return
        done = [i for i, (p, t) in self.born.items() if now - t >= config.FADE_TIME]
        for i in done:
            self.born.pop(i)
            if i in spots:
                self.touch(spots[i][8])
        self.ghosts = [g for g in self.ghosts if now - g[2] < config.FADE_TIME][-3000:]
        self.old_looks = [o for o in self.old_looks if now - o[3] < config.FADE_TIME][-3000:]

    # --- scaled sprites, for the few things drawn live ---

    def scaled(self, surf, zoom):
        """surf cropped to its visible pixels and scaled up by zoom, cached until the zoom changes.
        Returns (image or None if surf is empty, x offset, y offset of the crop in screen pixels)."""
        if zoom != self._scaled_zoom:
            self._scaled.clear()
            self._scaled_zoom = zoom
        hit = self._scaled.get(id(surf))
        if hit is None:
            rect = surf.get_bounding_rect()
            if rect.w == 0:
                img = None
            else:
                img = pygame.transform.scale(surf.subsurface(rect),
                                             (max(1, round(rect.w * zoom)), max(1, round(rect.h * zoom))))
                if pygame.display.get_surface() is not None:
                    img = img.convert_alpha()
            hit = self._scaled[id(surf)] = (surf, img, rect.x * zoom, rect.y * zoom)  # keep surf alive
        return hit[1], hit[2], hit[3]

    def blit_at_anchor(self, surf, anchor, sx, sy, zoom, alpha=255, cache=True):
        """Draw surf so that its anchor pixel lands on screen point (sx, sy)."""
        if cache:
            img, ox, oy = self.scaled(surf, zoom)
            if img is None:
                return
        else:                                   # one-off images (would just fill up the cache)
            w, h = surf.get_size()
            img, ox, oy = pygame.transform.scale(surf, (max(1, round(w * zoom)), max(1, round(h * zoom)))), 0, 0
        pos = (round(sx - anchor[0] * zoom + ox), round(sy - anchor[1] * zoom + oy))
        if alpha >= 255:
            self.screen.blit(img, pos)
        elif alpha > 0:
            img.set_alpha(alpha)
            self.screen.blit(img, pos)
            img.set_alpha(255)        # (not None: that would turn off its transparency: a black box)

    def _fade(self, since):
        """0 -> 1 over FADE_TIME seconds since `since`."""
        return min(1.0, (self.now - since) / config.FADE_TIME)

    # --- plants bending as you walk through them ---

    def _update_bend(self, dt, player):
        """Push the low plants around the character: each leans away (a spring, so it sways back
        with a little wobble once you've passed). Plants start and stop being drawn live as they
        get pushed and settle; their blocks are repainted right away so nothing is drawn twice."""
        world = self.world
        tx, ty = player.tile
        pushed = {}
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                p = world.plant_at(tx + dx, ty + dy) if world.in_bounds(tx + dx, ty + dy) else None
                if p is None or p.id in pushed or p.id in self.born or p.species.form not in BENDY:
                    continue
                cx, cy = p.center
                d = math.hypot(cx - player.x, cy - player.y)
                if d < BEND_REACH:
                    side = (cx - cy) - (player.x - player.y)              # screen left/right of you
                    side = 1 if side > 0.05 else -1 if side < -0.05 else (1 if p.id % 2 else -1)
                    pushed[p.id] = (p, side * BENDY[p.species.form] * (1 - d / BEND_REACH) ** 0.5)
        changed = []
        for pid, (p, target) in pushed.items():
            if pid not in self.lifted and pid in self._spots:
                self.lifted[pid] = [p, 0.0, 0.0]
                changed.append(pid)
        for pid, state in list(self.lifted.items()):
            p, lean, speed = state
            target = pushed[pid][1] if pid in pushed else 0.0
            speed += ((target - lean) * SPRING - speed * DAMPING) * dt
            lean += speed * dt
            state[1], state[2] = lean, speed
            if pid not in pushed and abs(lean) < 0.25 and abs(speed) < 0.8:
                del self.lifted[pid]
                changed.append(pid)
        blocks = set()
        for pid in changed:
            spot = self._spots.get(pid)
            if spot is not None:
                blocks.update(self.blocks_in(spot[8]))
        for b in blocks:
            self.dirty.discard(b)
            self._bake(*b)

    # --- wind ---

    def _sways(self, obj, spot):
        """Is this one of the low plants swaying in the wind right now (left out of the bake)?"""
        return (obj.species is not None and obj.species.form in BENDY
                and (int(spot[1]) // BLOCK, int(spot[2]) // BLOCK) in self._sway_region)

    def _bendy_in(self, b):
        """The low plants anchored in block b, as (depth, plant, spot)."""
        out = []
        for d, obj, spot in self.objects_in(pygame.Rect(b[0] * BLOCK, b[1] * BLOCK, BLOCK, BLOCK)):
            if obj.species is not None and obj.species.form in BENDY \
                    and (int(spot[1]) // BLOCK, int(spot[2]) // BLOCK) == b:
                out.append((d, obj, spot))
        return out

    def _update_wind(self, dt, player):
        """Ease toward today's wind, and move the swaying region along with the character."""
        c = self.world.climate
        k = 1 - math.exp(-dt / 2.5)
        target = c.wind if self.speed < 1 else 0.0              # (at high speed nobody sees it)
        self.wind += (target - self.wind) * k
        da = (c.wind_dir - self._wind_angle + math.pi) % (2 * math.pi) - math.pi
        self._wind_angle += da * k
        # Screen direction: tile x runs down-right, tile y down-left.
        self.wind_x = (math.cos(self._wind_angle) - math.sin(self._wind_angle)) / math.sqrt(2)
        if self.wind > SWAY_MIN:
            px, py = self.iso.world_to_pixel(player.x, player.y, player.z)
            anchor = (round(px / 64), round(py / 64))
            if anchor == self._sway_anchor:
                region = self._sway_region
            else:
                self._sway_anchor = anchor
                region = frozenset(self.blocks_in(pygame.Rect(anchor[0] * 64 - SWAY_HALF[0], anchor[1] * 64 - SWAY_HALF[1],
                                                              2 * SWAY_HALF[0], 2 * SWAY_HALF[1])))
        else:
            region, self._sway_anchor = frozenset(), None
        if region != self._sway_region:
            # Repaint where the plants of blocks that joined or left are (they may hang over).
            # The ones that left must be repainted now (or they'd vanish for a moment); the ones
            # that joined can wait a frame or two (at the region's edge they hardly sway, so
            # being drawn twice for a moment doesn't show).
            blocks, later = set(), set()
            for group, out in ((self._sway_region - region, blocks), (region - self._sway_region, later)):
                for b in group:
                    out.add(b)
                    for d, obj, spot in self._bendy_in(b):
                        out.update(self.blocks_in(spot[8]))
            for b in later - blocks:
                if b in self.loaded:
                    self.dirty.add(b)
            self._sway_region = region
            if region:
                xs = [b[0] for b in region]
                ys = [b[1] for b in region]
                self._sway_rect = pygame.Rect(min(xs) * BLOCK, min(ys) * BLOCK,
                                              (max(xs) - min(xs) + 1) * BLOCK, (max(ys) - min(ys) + 1) * BLOCK)
            view = self._view_rect                   # repaint the ones on screen now, the rest soon
            for b in blocks:
                if view.colliderect((b[0] * BLOCK, b[1] * BLOCK, BLOCK, BLOCK)):
                    self.dirty.discard(b)
                    self._bake(*b)
                elif b in self.loaded:
                    self.dirty.add(b)
            self._sway_stale = True
            self._sway_built = -99.0
        if region and self._sway_stale and self.now - self._sway_built > 1.0:
            self._sway_stale = False
            self._sway_built = self.now
            items = [it for b in region for it in self._bendy_in(b)]
            items.sort(key=lambda it: it[0])
            self._sway_list = [(obj, spot) for d, obj, spot in items]
            self._sway_arrays()
        elif not region:
            self._sway_list = []

    def _sway_arrays(self):
        """Numbers for the swaying plants as arrays, so the leans are worked out all at once."""
        items = self._sway_list
        n = len(items)
        f = lambda fn: np.array([fn(p, s) for p, s in items], np.float32) if n else np.zeros(0, np.float32)
        cx, cy = f(lambda p, s: p.center[0]), f(lambda p, s: p.center[1])
        a = self._wind_angle
        self._sway_angle = a
        self._sw_along = cx * math.cos(a) + cy * math.sin(a)
        self._sw_across = -cx * math.sin(a) + cy * math.cos(a)
        self._sw_phase = f(lambda p, s: p.id * 1.7)
        self._sw_amp = f(lambda p, s: BENDY[p.species.form])
        sx, sy = f(lambda p, s: s[1]), f(lambda p, s: s[2])
        r = self._sway_rect
        edge = np.minimum(np.minimum(sx - r.left, r.right - sx), np.minimum(sy - r.top, r.bottom - sy))
        self._sw_amp *= np.clip(edge / SWAY_EDGE, 0, 1)
        self._sw_box = np.array([(s[8].left, s[8].top, s[8].right, s[8].bottom) for p, s in items],
                                np.int32).reshape(-1, 4)

    def wind_lean(self, plant, spot, now):
        """How far (art pixels at the tip) the wind pushes a plant right now: a steady push plus
        gusts that travel across the map in the wind's direction, and a little flutter."""
        w = self.wind
        if w <= SWAY_MIN:
            return 0.0
        cx, cy = plant.center
        a = self._wind_angle
        along = cx * math.cos(a) + cy * math.sin(a)               # tiles, along the wind
        across = -cx * math.sin(a) + cy * math.cos(a)
        g = math.sin(along * 0.55 - now * (1.2 + 1.6 * w) + 0.8 * math.sin(across * 0.3))
        gust = max(0.0, g) ** 2
        flutter = math.sin(now * (5 + w * 4) + plant.id * 1.7) * 0.35
        strength = (w - SWAY_MIN) / (1 - SWAY_MIN)
        lean = BENDY[plant.species.form] * strength * (self.wind_x * (0.45 + 1.1 * gust) + flutter)
        r = self._sway_rect
        if r is not None and self._sway_region:
            edge = min(spot[1] - r.left, r.right - spot[1], spot[2] - r.top, r.bottom - spot[2])
            lean *= max(0.0, min(1.0, edge / SWAY_EDGE))
        return lean

    def _sway_draws(self, src):
        """(flat, upright) blit lists, on the canvas, for the plants swaying in view. The leans
        are the same sum as wind_lean, for all of them at once."""
        if not self._sway_list:
            return (), ()
        if abs(self._wind_angle - self._sway_angle) > 0.05:      # the wind turned: new gust lines
            self._sway_arrays()
        box = self._sw_box
        show = np.flatnonzero((box[:, 2] > src.left) & (box[:, 0] < src.right)
                              & (box[:, 3] > src.top) & (box[:, 1] < src.bottom))
        w, now = self.wind, self.now
        if w <= SWAY_MIN:
            lean = np.zeros(len(show), np.int32)
        else:
            g = np.sin(self._sw_along[show] * 0.55 - now * (1.2 + 1.6 * w) + 0.8 * np.sin(self._sw_across[show] * 0.3))
            gust = np.maximum(g, 0) ** 2
            flutter = np.sin(now * (5 + w * 4) + self._sw_phase[show]) * 0.35
            strength = (w - SWAY_MIN) / (1 - SWAY_MIN)
            lean = np.rint(self._sw_amp[show] * strength * (self.wind_x * (0.45 + 1.1 * gust) + flutter))
            lean = np.clip(lean, -4, 4).astype(np.int32)
        flats, uprights = [], []
        born, lifted, items, bent = self.born, self.lifted, self._sway_list, self._bent_art
        left, top = src.left, src.top
        for i, l in zip(show.tolist(), lean.tolist()):
            p, spot = items[i]
            if not p.alive or p.id in born or p.id in lifted:
                continue
            art = bent(spot[6], l)
            pos = (round(spot[1] - art.anchor[0]) - left, round(spot[2] - art.anchor[1]) - top)
            flats.append((art.flat, pos))
            uprights.append((art.upright, pos))
        return flats, uprights

    def _bent_art(self, art, lean):
        """The picture with its upright part sheared sideways: the tips move most, the base not
        at all. Cached per picture and whole-pixel lean."""
        lean = max(-4, min(4, lean))
        if lean == 0:
            return art
        key = (id(art), lean)
        hit = self._bent.get(key)
        if hit is None:
            if len(self._bent) > 4000:
                self._bent.clear()
            w, h = art.upright.get_size()
            top = art.upright.get_bounding_rect().top
            height = max(1, art.anchor[1] - top)
            hit = Art.__new__(Art)
            hit.anchor = (art.anchor[0] + 4, art.anchor[1])
            hit.flat = pygame.Surface((w + 8, h), pygame.SRCALPHA)
            hit.flat.blit(art.flat, (4, 0))
            hit.upright = pygame.Surface((w + 8, h), pygame.SRCALPHA)
            for y in range(top, h):
                up = max(0.0, (art.anchor[1] - y) / height)
                hit.upright.blit(art.upright, (4 + round(lean * up ** 1.5), y), (0, y, w, 1))
            self._bent[key] = (art, hit)                      # (keep art alive: the key is its id)
            return hit
        return hit[1]

    # --- drawing ---

    def draw(self, cam, player, hover_tiles):
        z = cam.zoom
        now = time.perf_counter()
        dt = min(0.1, now - self.now)
        self.now = now
        self._sync()
        self._update_bend(dt, player)
        self._load(cam)                                       # (what must be done this frame...)
        self._view_rect = pygame.Rect(int(cam.left), int(cam.top), int(W / z) + 1, int(H / z) + 1)
        self._update_wind(dt, player)
        self._work_until = now + FRAME_WORK                   # (...then the rest takes turns)
        self._repaints = 2                                    # out-of-date overlay pages repainted this frame
        self._bake_some(cam)
        if time.perf_counter() < self._work_until:
            self._prefetch(cam)
        self.atmosphere.wind = self.wind * self.wind_x
        self.atmosphere.update(dt, self.world, player, self.speed)
        _, day = self.atmosphere.light_color(self.world)
        dn = self.atmosphere.daynight
        # After dark the character takes out a flashlight (on at dusk, away at dawn).
        night = (1 - day) * dn
        self.flashlight = night > (0.3 if self.flashlight else 0.4) and not player.sitting
        self.atmosphere.flashlight = self.flashlight
        self.atmosphere.facing = player.facing
        self.life.update(dt, now, self.world, player, cam, day * dn + (1 - dn), (1 - day) * dn,
                         self.world.climate.weather in (CLEAR, CLOUDY))
        self.fire_fx.update(dt, now, self.world, pygame.Rect(int(cam.left), int(cam.top), int(W / z), int(H / z)))
        self.atmosphere.smoke_target = min(0.7, self.fire_fx.count / 500) * (1.0 if self.speed <= 1 else 0.0)
        view = pygame.Rect(int(cam.left) - BLOCK, int(cam.top) - BLOCK,
                           int(W / z) + 2 * BLOCK, int(H / z) + 2 * BLOCK)
        self.shadows.update(sun_for(self.world, self.atmosphere.daynight < 0.5), now, view)
        self.screen.fill(config.SKY)
        self._draw_layers(cam, hover_tiles, dt)

        # Live: fading plants and the character, back to front.
        live = []
        for p, t in self.born.values():
            spot = self._spots.get(p.id)
            if spot is not None:
                live.append((spot[3], spot, spot[6], int(255 * self._fade(t))))
        for p, spot, t in self.ghosts:
            live.append((spot[3], spot, spot[6], int(255 * (1 - self._fade(t)))))
        for p, art, rect, t in self.old_looks:
            spot = self._spots.get(p.id)
            if spot is not None:
                live.append((spot[3], spot, self._behind_hills(p, art, spot[1], spot[2]),
                             int(255 * (1 - self._fade(t)))))
        for p, lean, _ in self.lifted.values():
            spot = self._spots.get(p.id)
            if spot is not None:
                lean += self.wind_lean(p, spot, now)
                live.append((spot[3], spot, self._bent_art(spot[6], round(lean)), 255))
        view = pygame.Rect(cam.left - REACH_SIDE, cam.top - 20, W / z + 2 * REACH_SIDE, H / z + REACH_UP)
        live = [item for item in live if view.colliderect(item[1][8])]
        live.sort(key=lambda it: it[0])
        left, top = cam.left, cam.top
        for _, spot, art, alpha in live:
            self.blit_at_anchor(art.flat, art.anchor, (spot[1] - left) * z, (spot[2] - top) * z, z, alpha)
        player_depth = player.x + player.y
        player_drawn = False
        for depth, spot, art, alpha in live:
            if not player_drawn and depth > player_depth:
                self._draw_player(cam, player)
                player_drawn = True
            self.blit_at_anchor(art.upright, art.anchor, (spot[1] - left) * z, (spot[2] - top) * z, z, alpha)
        if not player_drawn:
            self._draw_player(cam, player)
        self._draw_in_front(cam, player)
        self._draw_critters(cam, now)
        self.fire_fx.draw(self.screen, cam, now)
        self.life.draw_air(self.screen, cam, now)

        px, py = cam.to_screen(*self.iso.world_to_pixel(player.x, player.y, player.z))
        camp = self.fire_fx.camp
        if camp is not None:
            fx, fy = cam.to_screen(camp[2], camp[3])
            flicker = 0.9 + 0.06 * math.sin(now * 8.1) + 0.04 * math.sin(now * 19.7)
            self.atmosphere.campfire = (fx, fy, (0.85 if camp[4] == "burning" else 0.25) * flicker)
        else:
            self.atmosphere.campfire = None
        self.atmosphere.draw(self.screen, self.world, (px, py), z)
        self.life.draw_glow(self.screen, cam, now)
        lens = self.player_sprites.lens(player.facing) if self.flashlight else None
        if lens is not None:                          # the lit lens, after the night tint
            bob = self.player_sprites.bob(player.moving, player.walk_time)
            lx, ly = px + lens[0] * z, py + (lens[1] + bob) * z
            p_ = max(1, round(z))
            self.screen.fill((255, 248, 210), (round(lx), round(ly), p_, p_))
        self.fire_fx.draw_glow(self.screen, cam, now, (1 - day) * dn)

    def _draw_layers(self, cam, hover_tiles, dt):
        """Compose the visible patch of the flat layer, snow, overlay, tile highlight and the
        upright layer at art resolution, then scale it up once (with sub-pixel scrolling)."""
        z, left, top = cam.zoom, cam.left, cam.top
        ix, iy = math.floor(left), math.floor(top)
        size = (math.ceil(W / z) + 2, math.ceil(H / z) + 2)
        if self._canvas is None or self._canvas.get_size() != size:
            self._canvas = pygame.Surface(size)
        canvas = self._canvas
        canvas.fill(config.SKY)
        src = pygame.Rect(ix, iy, *size)
        blocks = self.blocks_in(src)
        pos = {b: (b[0] * BLOCK - ix, b[1] * BLOCK - iy) for b in blocks}
        canvas.fblits([(self.flat[b], pos[b]) for b in blocks if b in self.flat])
        self._draw_water_tint(canvas, blocks, pos)
        self._draw_riverbeds(canvas, blocks, pos)
        sway_flats, sway_uprights = self._sway_draws(src)
        if sway_flats:
            canvas.fblits(sway_flats)
        self._draw_wear(canvas, blocks, pos)
        self._draw_scorch(canvas, blocks, pos)
        self._draw_snow(canvas, blocks, pos, dt)
        self._draw_signs(canvas, ix, iy)
        self._draw_wrack(canvas, ix, iy)
        self._draw_flood(canvas, blocks, pos)
        self.life.draw_water(canvas, src, self.now, self._snow_offset or 0.0)
        self.life.draw_surf(canvas, src, self.world.shore.wave_clock, self.world.shore.tide(self.world.time) if self.speed < 0.5 else 0.5)   # (fast: no strobing)
        self.shadows.draw(canvas, src, self.atmosphere.shadow_strength(self.world), self.now)
        if self.overlay:
            canvas.fblits([(self.iso.overlay_page(self.overlay, self.world, b), pos[b]) for b in blocks])
        if hover_tiles:
            self._draw_outline(canvas, ix, iy, hover_tiles)
        xray = self.overlay == "Underground"          # looking below ground: the plants fade back
        ups = [(self.upright[b], pos[b]) for b in blocks if b in self.upright]
        if xray:
            faded = {id(surf): surf for surf, _ in (sway_uprights or []) + ups}.values()
            for surf in faded:
                surf.set_alpha(XRAY_ALPHA)
        if sway_uprights:
            canvas.fblits(sway_uprights)              # (under the other upright things: they're low)
        canvas.fblits(ups)
        if xray:
            for surf in faded:
                surf.set_alpha(255)
        scaled = pygame.transform.scale(canvas, (round(size[0] * z), round(size[1] * z)))
        self.screen.blit(scaled, (round((ix - left) * z), round((iy - top) * z)))

    def _page(self, pages, b):
        pg = pages.get(b)
        if pg is None:
            pg = pages[b] = [pygame.Surface((BLOCK, BLOCK), pygame.SRCALPHA), None, False]
        return pg

    def _overlay_page(self, pages, b, key, paint):
        """An overlay page (snow, burn scars, water tint...) for block b, repainted for `key` if
        it's out of date. A page never painted is painted now; out-of-date ones only a couple
        per frame (the rest show their old look a moment longer), so a moving snowline or a
        change in the water doesn't repaint every block on screen in one frame."""
        pg = self._page(pages, b)
        if pg[1] != key and (pg[1] is None or self._repaints > 0):
            if pg[1] is not None:
                self._repaints -= 1
            pg[2], pg[1] = paint(b, pg[0]), key
        return pg

    def _overlays(self):
        """[(pages, key, paint)] for the overlays showing right now (for painting ahead)."""
        out = []
        iso = self.iso
        if self._snow_key is not None and iso.snow_anywhere(self._snow_key):
            k = self._snow_key
            out.append((self._snow_pages, k, lambda b, surf: iso.snow_page(b, surf, k)))
        if self._scorch_any:
            out.append((self._scorch_pages, self._scorch_key, self._paint_scorch))
        if getattr(self, "_wear_any", False):
            out.append((self._wear_pages, self._wear_key, self._paint_wear))
        if self._tint_any:
            out.append((self._tint_pages, self._tint_key, self._paint_tint))
        if self._bed_dry is not None:
            out.append((self._bed_pages, self._bed_key, lambda b, surf: iso.paint_riverbed(b, surf, self._bed_dry)))
        if self._flood_level > 0.02 and self._flood_depth is not None:
            out.append((self._flood_pages, self._flood_key, self._paint_flood))
        return out

    def _paint_scorch(self, b, surf):
        return self.iso.paint_tile_page(b, surf, self._scorch_char, (38, 32, 28), 205, patchy=0.35)

    def _paint_tint(self, b, surf):
        water = self.world.water
        return self.iso.paint_water_tint(b, surf, water.mud_map, water.algae_map)

    def _paint_flood(self, b, surf):
        return self.iso.paint_tile_page(b, surf, self._flood_depth, self._flood_color, 225, patchy=0.15)

    def _warm_overlays(self, b, deadline):
        """Paint block b's overlay pages ahead of time (from _prefetch)."""
        for pages, key, paint in self._overlays():
            pg = self._page(pages, b)
            if pg[1] != key:
                pg[2], pg[1] = paint(b, pg[0]), key
            if time.perf_counter() > deadline:
                return

    def _draw_snow(self, canvas, blocks, pos, dt):
        """Snow lies where it's below freezing. The temperature offset eases along (so the
        snowline glides instead of jumping at midnight), and the blocks are repainted at most a few
        times a second, only when the snowline has moved by half a degree."""
        c = self.world.climate
        target = c.seasonal_offset(self.world.time) + c.anomaly + c.snow_bias(self.world.time)
        if self._snow_offset is None:
            self._snow_offset = target
        self._snow_offset += (target - self._snow_offset) * (1 - math.exp(-dt / 3))
        if self.speed > 1:
            self._snow_offset = target                   # fast: just follow the seasons
        key = round(self._snow_offset * 2) / 2
        if key != self._snow_key and self.now - self._snow_built > 0.25:
            self._snow_key, self._snow_built = key, self.now
        key = self._snow_key
        if not self.iso.snow_anywhere(key):
            return
        iso = self.iso
        for b in blocks:
            pg = self._overlay_page(self._snow_pages, b, key, lambda b, surf: iso.snow_page(b, surf, key))
            if pg[2]:
                canvas.blit(pg[0], pos[b])

    def _draw_signs(self, canvas, ix, iy):
        """Animal signs on the ground (sim/signs.py): tracks, droppings, feathers, a pellet,
        the remains of a kill, a squirrel's midden. Tiny, like the real ones: you have to look."""
        signs = self.world.critters.signs
        if not signs:
            return
        cw, ch = canvas.get_size()
        spots = self._sign_spots
        if len(spots) > 3 * len(signs) + 500:
            spots.clear()
        h = self.world.terrain.ground_height
        draws = []
        for sg in signs.values():
            p = spots.get(sg.id)
            if p is None:                              # (one behind a hill or a wall: out of sight)
                p = spots[sg.id] = (False if self.iso.occlusion[sg.y, sg.x] > 2 else
                                    self.iso.world_to_pixel(sg.x + 0.5, sg.y + 0.5, h(sg.x + 0.5, sg.y + 0.5)))
            if p is False:
                continue
            x, y = p[0] - ix, p[1] - iy
            if -8 < x < cw + 8 and -8 < y < ch + 8:
                art = self._sign_picture(sg)
                draws.append((art, (round(x) - art.get_width() // 2, round(y) - art.get_height() // 2)))
        if draws:
            canvas.fblits(draws)

    def _draw_wrack(self, canvas, ix, iy):
        """What the sea washed up along the beach (sim/shore.py): shells, kelp, driftwood, trash."""
        wrack = self.world.shore.wrack
        if not wrack:
            return
        cw, ch = canvas.get_size()
        art = self.__dict__.setdefault("_wrack_art", {})
        spots = self.__dict__.setdefault("_wrack_spots", {})
        if len(spots) > 3 * len(wrack) + 300:
            spots.clear()
        h = self.world.terrain.ground_height
        draws = []
        for key, wr in wrack.items():
            p = spots.get(key)
            if p is None:
                p = spots[key] = self.iso.world_to_pixel(wr.x + 0.5, wr.y + 0.5, h(wr.x + 0.5, wr.y + 0.5))
            x, y = p[0] - ix, p[1] - iy
            if -12 < x < cw + 12 and -8 < y < ch + 8:
                img = art.get((wr.kind, wr.look % 4))
                if img is None:
                    img = art[(wr.kind, wr.look % 4)] = _wrack_picture(wr.kind, wr.look % 4)
                draws.append((img, (round(x) - img.get_width() // 2, round(y) - img.get_height() // 2)))
        if draws:
            canvas.fblits(draws)

    def _sign_picture(self, sg):
        key = (sg.type, sg.ground, sg.color, sg.who if sg.type == "tracks" else sg.shape if sg.type == "nest" else None)
        img = self._sign_art.get(key)
        if img is not None:
            return img
        img = pygame.Surface((9, 5), pygame.SRCALPHA)
        dot = img.set_at
        if sg.type == "tracks":
            snow = sg.ground == "snow"
            c = (120, 132, 168) if snow else (40, 30, 20)
            rim = (248, 250, 255) if snow else (150, 124, 92)
            big = sg.who in ("muledeer", "whitetail", "cougar", "coyote")
            for n in range(4):                         # a line of prints across the tile
                x, y = 1 + 2 * n, 3 - n
                dot((x, y), c)
                if big:
                    dot((x, y + 1) if y < 4 else (x + 1, y), c)
                if y > 0:
                    dot((x, y - 1), rim)               # (the pressed-up edge catches the light)
        elif sg.type == "scat":
            for p in ((3, 2), (4, 2), (5, 3), (4, 3), (6, 3)):
                dot(p, (36, 26, 16))
            dot((4, 1), (150, 128, 96))
            dot((5, 2), (96, 78, 56))
        elif sg.type == "feathers":
            c = sg.color
            light = tuple(min(255, v + 60) for v in c)
            for p in ((2, 1), (3, 2), (4, 3)):
                dot(p, c)
            dot((5, 1), light)
            dot((6, 2), c)
        elif sg.type == "pellet":
            for p in ((3, 2), (4, 2), (5, 2)):
                dot(p, (150, 144, 132))
            dot((4, 3), (98, 92, 84))
            dot((4, 1), (205, 200, 188))
        elif sg.type == "remains":
            c = sg.color
            light = tuple(min(255, v + 70) for v in c)
            for p in ((1, 2), (3, 1), (4, 3), (6, 2), (7, 4), (2, 4)):
                dot(p, light)
            dot((5, 1), c)
            dot((3, 3), c)
        elif sg.type == "midden":
            for x in range(1, 8):
                dot((x, 3), (62, 42, 26))
            for x in range(2, 7):
                dot((x, 2), (176, 134, 86))
            for p in ((3, 1), (5, 1), (2, 4), (6, 4), (4, 3)):
                dot(p, (206, 166, 112))
        elif sg.type == "browse":                     # pale bitten ends on twigs
            for p in ((2, 3), (3, 2), (4, 1), (6, 3), (6, 2)):
                dot(p, (92, 66, 42))
            for p in ((4, 0), (6, 1), (2, 2)):
                dot(p, (226, 206, 160))
            dot((5, 4), (70, 112, 52))
        elif sg.type == "chips":                      # pale fresh wood chips
            for p in ((1, 3), (3, 2), (4, 4), (6, 3), (7, 2), (5, 1)):
                dot(p, (232, 210, 160))
            for p in ((2, 4), (5, 3)):
                dot(p, (160, 128, 84))
        elif sg.type == "cone":                       # a stripped core and scattered scales
            for p in ((4, 1), (4, 2), (4, 3)):
                dot(p, (140, 100, 62))
            dot((4, 0), (196, 160, 110))
            for p in ((2, 3), (6, 4), (6, 2), (1, 4)):
                dot(p, (104, 70, 40))
        elif sg.type == "nest":
            if sg.shape == "canid":                   # a dark burrow mouth, earth fanned out
                for p in ((3, 1), (4, 1), (5, 1), (3, 2), (4, 2), (5, 2)):
                    dot(p, (24, 16, 10))
                for x in range(1, 8):
                    dot((x, 3), (150, 112, 72))
                for p in ((2, 4), (4, 4), (6, 4), (7, 2)):
                    dot(p, (176, 136, 90))
                dot((1, 2), (230, 224, 210))          # (a bone)
            elif sg.shape == "duck" or sg.shape == "rabbit":   # a hollow lined with down or fur
                for x in range(2, 7):
                    dot((x, 3), (118, 96, 64))
                    dot((x, 1), (118, 96, 64))
                for x in range(3, 6):
                    dot((x, 2), (238, 232, 214))
                dot((2, 2), (118, 96, 64))
                dot((6, 2), (118, 96, 64))
            else:                                     # a cup of grass and twigs
                for x in range(2, 7):
                    dot((x, 3), (104, 80, 50))
                for x in range(1, 8, 2):
                    dot((x, 2), (150, 124, 80))
                for p in ((3, 2), (5, 2)):
                    dot(p, (60, 44, 28))
                dot((4, 1), (150, 190, 210))          # (an egg peeping out)
        self._sign_art[key] = img
        return img

    def _draw_wear(self, canvas, blocks, pos):
        """Your camp spots: grass flattened and then worn to packed, bare earth round the chair
        (sim/camp.py), repainted once a day as it wears in or heals over."""
        world = self.world
        if not getattr(world, "wear_version", 0):
            return
        key = world.wear_version
        if key != self._wear_key:
            self._wear_key = key
            self._wear_any = bool((world.wear > 0.02).any())
        if not self._wear_any:
            return
        for b in blocks:
            pg = self._overlay_page(self._wear_pages, b, self._wear_key, self._paint_wear)
            if pg[2]:
                canvas.blit(pg[0], pos[b])

    def _paint_wear(self, b, surf):
        return self.iso.paint_tile_page(b, surf, self.world.wear ** 1.2, (164, 142, 110), 225, patchy=0.25)

    def _draw_scorch(self, canvas, blocks, pos):
        """Burn scars: black ash where a fire just went through, fading to brown and then gone
        as the ground greens up over about a year and a half. Repainted when tiles finish
        burning (at most every second or so) and once a day as the scars fade."""
        fires = self.world.fires
        if fires.last_burn < -1e8:
            return
        key = (fires.version, self.world.day)
        if key != self._scorch_key and (self._scorch_key is None or self._scorch_key[1] != key[1]
                                        or self.now - getattr(self, "_scorch_built", 0) > 1.0):
            from sim.fire import RECENT_DAYS
            age = self.world.time - fires.burned_day
            self._scorch_char = (np.clip(1 - age / RECENT_DAYS, 0, 1) ** 0.8).astype(np.float32)
            self._scorch_any = bool((self._scorch_char > 0.004).any())
            self._scorch_key, self._scorch_built = key, self.now
        if not self._scorch_any:
            return
        for b in blocks:
            pg = self._overlay_page(self._scorch_pages, b, self._scorch_key, self._paint_scorch)
            if pg[2]:
                canvas.blit(pg[0], pos[b])

    def _draw_water_tint(self, canvas, blocks, pos):
        """Muddy and algae-green water (sim/water.py), repainted when it has visibly changed."""
        water = self.world.water
        if water.version != self._tint_key:
            self._tint_key = water.version
            self._tint_any = bool((water.mud_map > 0.05).any() or (water.algae_map > 0.05).any())
        if not self._tint_any:
            return
        for b in blocks:
            pg = self._overlay_page(self._tint_pages, b, self._tint_key, self._paint_tint)
            if pg[2]:
                canvas.blit(pg[0], pos[b])

    def _draw_riverbeds(self, canvas, blocks, pos):
        """Gravel bars and dry beds where the rivers have shrunk (sim/rivers.py). Repainted
        (the blocks in view) when the water has visibly changed."""
        rivers = self.world.rivers
        if rivers.version != self._bed_key:
            self._bed_key = rivers.version
            dry = rivers.bed_dryness()
            self._bed_dry = dry if (dry > 0.02).any() else None
        if self._bed_dry is None:
            return
        dry = self._bed_dry
        for b in blocks:
            pg = self._overlay_page(self._bed_pages, b, self._bed_key, lambda b, surf: self.iso.paint_riverbed(b, surf, dry))
            if pg[2]:
                canvas.blit(pg[0], pos[b])

    def _draw_flood(self, canvas, blocks, pos):
        """Floodwater: muddy water over the low ground beside rivers and lakes, deeper (more
        opaque) the lower the ground. Repainted when the level has moved a little."""
        floods = self.world.floods
        level = floods.level_at(self.world.time) if self.speed < 1 else self.world.climate.flood
        if level <= 0.02 and self._flood_level <= 0.02:
            return
        if self._flood_depth is None or abs(level - self._flood_level) > 0.03 or (level <= 0.02 < self._flood_level):
            depth = np.clip((level - floods.rank) * 2.5, 0, 1)
            self._flood_depth = np.where(np.isfinite(depth), depth, 0).astype(np.float32)
            clear = min(1.0, max(0.0, 1 - self.world.climate.runoff / 9))      # clears as it drains
            self._flood_color = tuple(int(a + (b - a) * clear) for a, b in zip((116, 124, 112), (76, 116, 142)))
            self._flood_level = level
            self._flood_key += 1
        if self._flood_level <= 0.02:
            return
        for b in blocks:
            pg = self._overlay_page(self._flood_pages, b, self._flood_key, self._paint_flood)
            if pg[2]:
                canvas.blit(pg[0], pos[b])

    def _draw_outline(self, canvas, ix, iy, tiles):
        """Outline the hovered tiles, following the hills (each edge is sampled several times)."""
        x0, y0 = min(t[0] for t in tiles), min(t[1] for t in tiles)
        x1, y1 = max(t[0] for t in tiles) + 1, max(t[1] for t in tiles) + 1
        steps = 4 * (x1 - x0)
        edge = ([(x0 + (x1 - x0) * k / steps, y0) for k in range(steps)]
                + [(x1, y0 + (y1 - y0) * k / steps) for k in range(steps)]
                + [(x1 - (x1 - x0) * k / steps, y1) for k in range(steps)]
                + [(x0, y1 - (y1 - y0) * k / steps) for k in range(steps)])
        h = self.world.terrain.surface_height
        points = []
        for x, y in edge:
            mx, my = self.iso.world_to_pixel(x, y, h(x, y) + 0.05)
            points.append((mx - ix, my - iy))
        pygame.draw.lines(canvas, config.HIGHLIGHT, True, points, 1)

    def _draw_in_front(self, cam, player):
        """Things in front of the character (it was drawn on top of the upright layer) are drawn
        again over it: small ones solid, tall ones (trees, the lab) see-through so you stay visible."""
        mx, my = self.iso.world_to_pixel(player.x, player.y, player.z)
        you = pygame.Rect(round(mx - 5), round(my - 15), 10, 16)
        depth = player.x + player.y
        z, left, top = cam.zoom, cam.left, cam.top
        for d, obj, spot in self.objects_in(you):
            if d <= depth or obj.id in self.born or obj.id in self.lifted:
                continue
            art = spot[6]                       # (drawing it over its own baked copy changes nothing elsewhere)
            tall = obj.tall if obj.species is None else obj.species.height >= 3
            self.blit_at_anchor(art.upright, art.anchor, (spot[1] - left) * z, (spot[2] - top) * z, z,
                                SEE_THROUGH if tall else 255)

    def _perch_spot(self, plant, seed):
        """Where a bird sits in this plant's crown: (dx, alt) in art pixels from its base."""
        art = self.plant_art.get(plant, 1.0, self.world.season_look(plant))
        rect = art.upright.get_bounding_rect()
        if not rect.w:
            rect = art.flat.get_bounding_rect()
        if not rect.w:
            return 0.0, 4.0
        ax, ay = art.anchor
        top = 0.15 + 0.3 * ((seed * 7.3) % 1)
        return rect.left + rect.w * (0.2 + 0.6 * seed) - ax, ay - (rect.top + rect.h * top)

    def _draw_critters(self, cam, now):
        """The animals: sitting, hopping and flying, with a shadow under the fliers."""
        c = self.world.critters
        z, left, top = cam.zoom, cam.left, cam.top
        view = pygame.Rect(cam.left - 20, cam.top - 40, W / z + 40, H / z + 80)
        self.critter_hits = []
        t = self.world.terrain
        phase = self.world.climate.phase(self.world.time)
        winter = phase >= 0.72 or phase < 0.06                # (winter coats)
        for s in c.living():
            x, y = float(c.x[s]), float(c.y[s])
            mx, my = self.iso.world_to_pixel(x, y, t.ground_height(x, y))
            if not view.collidepoint(mx, my):
                continue
            kind = c.kinds[c.kind[s]]
            mode = int(c.mode[s])
            if kind.moves in SEA_MOVES:               # (sim/critter_sea.py)
                if int(c.pose[s]) == DIVE or (kind.active == "tide" and not self.world.shore.pools_out(self.world.time)):
                    continue                          # under the water, or under a rock
                iy_, ix_ = min(t.sea.shape[0] - 1, int(y)), min(t.sea.shape[1] - 1, int(x))
                if t.sea[iy_, ix_]:
                    mx, my = self.iso.world_to_pixel(x, y, t.surface_height(x, y))
                if kind.moves == "swim":
                    frame = ("swim" if math.sin(now * 2.5 + s) > 0 else "sit") if kind.shape == "porpoise" else                         ("swim" if t.sea[iy_, ix_] else "sit")
                elif kind.moves == "scuttle" and mode == FLY:
                    frame = "run_a" if math.sin(now * 20 + s) > 0 else "run_b"
                else:
                    frame = "sit"
            elif kind.moves == "run":                   # a rabbit or deer: standing, grazing, running, lying up
                pose = int(c.pose[s])
                if pose == RUN:
                    frame = "run_a" if math.sin(now * (14 if kind.shape == "rabbit" else 9) + s) > 0 else "run_b"
                elif pose == GRAZE:
                    frame = "graze"
                else:
                    frame = "lie" if int(c.act[s]) == CB.REST and int(c.mode[s]) != FLY else "sit"
            elif kind.moves == "climb":               # a squirrel: sitting, bounding, or up a trunk
                pose = int(c.pose[s])
                frame = ("climb" if pose == CLIMB else
                         ("run_a" if math.sin(now * 16 + s) > 0 else "run_b") if pose == RUN else "sit")
            elif mode == FLY:
                flap = 9 if kind.shape == "heron" else 22          # (a heron's slow, deep wingbeats)
                frame = "up" if math.sin(now * flap + s) > 0 else "down"
                ix_, iy_ = min(t.width - 1, max(0, int(x))), min(t.height - 1, max(0, int(y)))
                if self.iso.occlusion[iy_, ix_] <= 0:             # (its shadow, unless the ground is out of sight)
                    sh = self.critter_art.shadow
                    self.blit_at_anchor(sh, (1, 0), (mx - left) * z, (my - top) * z, z)
            elif kind.shape == "sandpiper" and mode != FLY:
                if t.sea[min(t.sea.shape[0] - 1, int(y)), min(t.sea.shape[1] - 1, int(x))]:
                    mx, my = self.iso.world_to_pixel(x, y, t.surface_height(x, y))   # (on sand the tide has bared)
                run = int(c.pose[s]) == RUN
                frame = ("run_a" if math.sin(now * 40 + s) > 0 else "run_b") if run else "sit"   # (legs a blur)
            elif kind.shape == "woodpecker" and mode == PERCH:
                frame = "cling"
            elif kind.shape == "duck" and t.is_water[min(t.is_water.shape[0] - 1, int(y)), min(t.is_water.shape[1] - 1, int(x))]:
                frame = "swim"
            else:
                frame = "sit"
            img, anchor = self.critter_art.get(kind, frame, int(c.facing[s]), winter,
                                               c.sex[s] == FEMALE and c.age[s] >= GROWN * 0.5, c.has_antlers(s))
            px, py = mx + float(c.ox[s]), my - float(c.alt[s])
            sx, sy = (px - left) * z, (py - top) * z
            # Behind a hill or a rock wall: cut away what the ground in front hides (all of it:
            # not drawn, and not something you can point at).
            tile = (min(t.width - 1, max(0, int(x))), min(t.height - 1, max(0, int(y))))
            mask = self._hidden_mask(img.get_size(), anchor, px, py, x + y, 0.3, tile)
            if mask is not None:
                alpha = pygame.surfarray.array_alpha(img)
                if not (alpha[~mask] > 0).any():
                    continue
                img = self._cut(img, mask)
                self.blit_at_anchor(img, anchor, sx, sy, z, cache=False)
            else:
                self.blit_at_anchor(img, anchor, sx, sy, z)
            w, h = img.get_size()
            self.critter_hits.append((pygame.Rect(sx - anchor[0] * z, sy - anchor[1] * z, w * z, h * z), int(s)))

    def pick_critter(self, mx, my):
        """The animal under the mouse (a few pixels' slack: they're small), or None."""
        best, dist = None, 10.0
        for rect, s in self.critter_hits:
            d = max(abs(mx - rect.centerx) - rect.w / 2, abs(my - rect.centery) - rect.h / 2, 0)
            if d < dist:
                best, dist = s, d
        return None if best is None else self.world.critters.handle(best)

    def _draw_player(self, cam, player, alpha=255):
        z = cam.zoom
        mx, my = self.iso.world_to_pixel(player.x, player.y, player.z)
        sx, sy = cam.to_screen(mx, my)
        if player.sitting:                      # in the camp chair (it's drawn already, under you)
            img = self.player_sprites.sit[player.facing]
            self.blit_at_anchor(img, SIT_ANCHOR, sx, sy, z, alpha)
            return
        img = self.player_sprites.get(player.facing, player.moving, player.walk_time, self.flashlight)
        mask = self._hidden_mask(img.get_size(), PLAYER_ANCHOR, mx, my, player.x + player.y, 0.5, player.tile)
        if mask is None:
            shadow = self.player_sprites.shadow
            self.blit_at_anchor(shadow, (shadow.get_width() // 2, 1), sx, sy, z)
            self.blit_at_anchor(img, PLAYER_ANCHOR, sx, sy, z, alpha)
        else:                                   # partly behind a hill or a rock wall
            self.blit_at_anchor(self._cut(img, mask), PLAYER_ANCHOR, sx, sy, z, alpha, cache=False)
            # ...and the hidden part as a pale see-through silhouette, so you can still find yourself.
            ghost = img.copy()
            a = pygame.surfarray.pixels_alpha(ghost)
            a[...] = np.where(mask, (a.astype(np.uint16) * 3 // 4).astype(np.uint8), 0)
            del a
            rgb = pygame.surfarray.pixels3d(ghost)
            rgb[...] = (rgb * 0.45 + np.array([232, 236, 250]) * 0.55).astype(np.uint8)
            del rgb
            self.blit_at_anchor(ghost, PLAYER_ANCHOR, sx, sy, z, alpha, cache=False)

    # --- mouse picking ---

    def pick(self, cam, mx, my):
        """What's under the mouse? Returns (plant or thing or None, tile or None)."""
        ax, ay = cam.to_art(mx, my)
        # 1. Flowers, bushes, trees and things: test the actual pixels of their picture, front to
        #    back, so pointing at a tree's leaves finds the tree.
        point = pygame.Rect(int(ax), int(ay), 1, 1)
        for depth, obj, spot in reversed(self.objects_in(point)):
            if obj.species is not None and obj.species.form == "grass":
                continue
            art = spot[6]
            x, y = int(ax) - spot[8].left, int(ay) - spot[8].top
            w, h = art.upright.get_size()
            if 0 <= x < w and 0 <= y < h and art.upright.get_at((x, y)).a:
                return obj, None
        # 2. Otherwise: whatever is on the ground tile under the mouse.
        tile = self.iso.pixel_to_tile(ax, ay)
        if tile is None:
            return None, None
        return (self.world.thing_at(*tile) or self.world.critters.sign_at(*tile)
                or self.world.shore.at(*tile) or self.world.plant_at(*tile)), tile


def _wrack_picture(kind, look):
    """A tiny picture of something washed up (art pixels)."""
    img = pygame.Surface((13, 5), pygame.SRCALPHA)
    dot = img.set_at
    flip = look % 2 == 1
    def at(x, y, c):
        dot((12 - x if flip else x, y), c)
    if kind == "shell":
        c = [(238, 228, 214), (226, 196, 182), (214, 206, 190), (244, 240, 230)][look]
        at(6, 2, c); at(7, 2, c); at(6, 3, tuple(int(v * 0.8) for v in c))
    elif kind == "kelp":
        stalk, bulb = (92, 78, 36), (118, 98, 44)
        for x, y in ((1, 3), (2, 3), (3, 2), (4, 2), (5, 3), (6, 3), (7, 2)):
            at(x, y, stalk)
        at(8, 2, bulb); at(9, 2, bulb); at(8, 1, bulb)
        for x, y in ((10, 1), (11, 2), (10, 3), (11, 4), (12, 1)):
            at(x, y, (76, 66, 30))
    elif kind == "driftwood":
        top, under = (190, 184, 172), (140, 132, 120)
        for x in range(1, 12):
            at(x, 2, top)
            at(x, 3, under)
        at(2, 1, top); at(11, 1, (170, 162, 150)); at(0, 3, under)
    elif kind == "float":
        o = (230, 122, 48)
        for x, y in ((5, 2), (6, 2), (7, 2), (5, 3), (6, 3), (7, 3), (6, 1)):
            at(x, y, o)
        at(6, 1, (250, 190, 130)); at(7, 3, (170, 84, 30))
    elif kind == "bottle":
        g = (96, 150, 110)
        for x in range(4, 9):
            at(x, 2, g)
        at(9, 2, (70, 112, 82)); at(5, 1, (200, 232, 210))
    elif kind == "net":
        n = (70, 128, 126)
        for x in range(3, 10):
            at(x, 1 + (x % 2), n)
            at(x, 3 - (x % 2), n)
        at(10, 2, (230, 120, 50))
    return img
