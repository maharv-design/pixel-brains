"""Wildfire on screen: flames, smoke, embers and the glow of a fire at night.

Flames are little procedural sprites (a few animation frames per size) drawn on each burning
tile: a low flicker on burning grass, taller on shrubs, and on a burning tree a crown fire that
covers the whole tree. Smoke puffs rise from the fire, grow, fade and drift with the wind; hot
fires throw embers. At night each burning tile also adds a warm glow (drawn after the night
tint, like the fireflies). The simulation is in sim/fire.py; this only looks at it.
"""
import math
import random

import pygame

FRAMES = 6
FLAME_FPS = 9
CORE, YELLOW, MID, TIP = (255, 226, 120), (252, 190, 60), (240, 120, 30), (200, 56, 24)
MAX_SMOKE = 320
MAX_EMBERS = 80


def flame_sprite(w, h, seed):
    """One frame of a flame w x h art pixels: tongues tallest in the middle, white-yellow at the
    base, orange, then red tips, with a few loose bits flickering above."""
    rng = random.Random(seed)
    surf = pygame.Surface((w, h + 3), pygame.SRCALPHA)
    for c in range(w):
        mid = 1 - abs((c + 0.5) / w - 0.5) * 2              # 1 in the middle, 0 at the sides
        hc = max(1, round(h * (0.35 + 0.65 * mid) * rng.uniform(0.55, 1.0)))
        for i in range(hc):
            t = i / hc
            color = CORE if t < 0.12 else YELLOW if t < 0.38 else MID if t < 0.75 else TIP
            alpha = 225 if t < 0.85 else 160
            surf.set_at((c, h + 2 - i), (*color, alpha))
        if rng.random() < 0.3:
            surf.set_at((c, max(0, h + 2 - hc - rng.randint(1, 2))), (*TIP, 150))
    return surf


class FireFx:
    def __init__(self, renderer):
        self.r = renderer
        self.rng = random.Random(5)
        self._sprites = {}           # (w, h, frame) -> flame surface
        self._geom = {}              # (x, y) -> (anchor x, anchor y, w, h, smoke shade, hot)
        self.smoke = []              # [x, y, vx, vy, age, life, size, shade]
        self.embers = []             # [x, y, vx, vy, life]
        self.burning = []            # tiles on fire (in view)
        self.camp = None             # your campfire: (x, y, anchor x, anchor y, "burning" or "embers")
        self.count = 0               # tiles on fire anywhere
        self._halos = {}
        self._puffs = {}

    def _flame(self, w, h, frame):
        key = (w, h, frame)
        s = self._sprites.get(key)
        if s is None:
            if len(self._sprites) > 600:
                self._sprites.clear()
            s = self._sprites[key] = flame_sprite(w, h, hash(key))
        return s

    def _geometry(self, world, x, y):
        """Where and how big the flames on a tile are: a crown fire over a tree's picture, taller
        flames on shrubs and snags, a low flicker on grass and litter."""
        hit = self._geom.get((x, y))
        if hit is not None:
            return hit
        r = self.r
        bx, by = r.iso.world_to_pixel(x + 0.5, y + 0.5, world.surface_level(x, y))
        p = world.grid[y][x]
        thing = world.things[y][x]
        w, h, shade, hot = 6, 4, 200, False
        if p is not None and p.alive:
            form = p.species.form
            spot = r._spots.get(p.id)
            if form in ("tree", "conifer") and spot is not None:
                rect = spot[6].upright.get_bounding_rect()
                w = max(5, min(30, rect.w - 2))
                h = max(8, min(60, spot[6].anchor[1] - rect.top + 4))
                shade, hot = 120, True
            elif form == "bush":
                w, h, shade = 9, 10, 170
            elif form in ("grass", "flower", "fern", "sedge"):
                w, h = 8, 5
        elif thing is not None and thing.kind in ("log", "snag"):
            w, h, shade, hot = (10, 7, 150, False) if thing.kind == "log" else (6, 22, 130, True)
        hit = self._geom[(x, y)] = (bx, by, w, h, shade, hot)
        return hit

    def update(self, dt, now, world, cam_view):
        fires = world.fires
        xs, ys = fires.burning_tiles()
        self.count = len(xs)
        if not self.count:
            self.burning = []
            self._geom.clear()
        else:
            live = set(zip(xs.tolist(), ys.tolist()))
            for k in [k for k in self._geom if k not in live]:
                del self._geom[k]
            view = cam_view.inflate(80, 120)
            self.burning = []
            for x, y in live:
                g = self._geometry(world, x, y)
                if view.collidepoint(g[0], g[1]):
                    self.burning.append((x, y, g))
        # Smoke and embers rise from the fires in view and drift with the wind.
        r, rng = self.r, self.rng
        push = r.wind * r.wind_x * 16
        self.camp = None
        camp = getattr(world, "camp", None)
        f = camp.fire if camp is not None else None
        state = f.state(world.time) if f is not None else "out"
        if state != "out":
            bx, by = r.iso.world_to_pixel(f.x + 0.5, f.y + 0.5, world.surface_level(f.x, f.y))
            if cam_view.inflate(120, 160).collidepoint(bx, by):
                self.camp = (f.x, f.y, bx, by - 2, state)
                lit = state == "burning"
                if len(self.smoke) < MAX_SMOKE and rng.random() < dt * (1.6 if lit else 0.5):
                    self.smoke.append([bx + rng.uniform(-1, 1), by - (8 if lit else 3), push * 0.6 + rng.uniform(-1, 1),
                                       -rng.uniform(5, 8), 0.0, rng.uniform(4, 7), 2 if lit else 1, 190])
                if lit and len(self.embers) < MAX_EMBERS and rng.random() < dt * 0.9:
                    self.embers.append([bx + rng.uniform(-1.5, 1.5), by - 6, push + rng.uniform(-4, 4),
                                        -rng.uniform(12, 22), rng.uniform(0.5, 1.2)])
        rate = min(2.5, 300 / max(1, len(self.burning)))           # fewer puffs per tile in a big fire
        for x, y, (bx, by, w, h, shade, hot) in self.burning:
            if len(self.smoke) < MAX_SMOKE and rng.random() < dt * rate:
                self.smoke.append([bx + rng.uniform(-w / 2, w / 2), by - h * rng.uniform(0.6, 1.0),
                                   push + rng.uniform(-2, 2), -rng.uniform(6, 11), 0.0,
                                   rng.uniform(5, 9) * (1.4 if hot else 1.0), 4 + (3 if hot else 0), shade])
            if hot and len(self.embers) < MAX_EMBERS and rng.random() < dt * 1.2:
                self.embers.append([bx + rng.uniform(-w / 2, w / 2), by - h * rng.uniform(0.3, 1.0),
                                    push * 1.5 + rng.uniform(-6, 6), -rng.uniform(14, 26), rng.uniform(0.8, 1.8)])
        for s in self.smoke:
            s[0] += s[2] * dt
            s[1] += s[3] * dt
            s[2] += (push - s[2]) * dt * 0.5
            s[4] += dt
        self.smoke = [s for s in self.smoke if s[4] < s[5]]
        for e in self.embers:
            e[0] += e[2] * dt
            e[1] += e[3] * dt
            e[3] += 6 * dt
            e[4] -= dt
        self.embers = [e for e in self.embers if e[4] > 0]

    def _puff(self, size, alpha, shade, px):
        """A round puff `size` art pixels across, drawn in art pixels and scaled up (so it's as
        chunky as everything else)."""
        key = (size, alpha // 16, shade // 20, px)
        img = self._puffs.get(key)
        if img is None:
            if len(self._puffs) > 500:
                self._puffs.clear()
            small = pygame.Surface((size, size), pygame.SRCALPHA)
            v = (shade // 20) * 20
            a = (alpha // 16) * 16
            pygame.draw.circle(small, (v, max(0, v - 4), max(0, v - 8), a), (size / 2, size / 2), size / 2)
            if size >= 5:                                        # a lighter top where the sun hits it
                pygame.draw.circle(small, (min(255, v + 18), min(255, v + 14), min(255, v + 8), a),
                                   (size / 2 - 1, size / 2 - 1), size / 2 - 2)
            img = pygame.transform.scale(small, (size * px, size * px))
            self._puffs[key] = img
        return img

    def draw(self, screen, cam, now):
        """Flames, then smoke and embers (under the day/night tint)."""
        if not self.burning and not self.smoke and not self.embers and self.camp is None:
            return
        z, left, top = cam.zoom, cam.left, cam.top
        r = self.r
        if self.camp is not None:
            x, y, bx, by, state = self.camp
            if state == "burning":
                frame = int(now * FLAME_FPS) % FRAMES
                sprite = self._flame(6, 7, frame + 100)
                r.blit_at_anchor(sprite, (3, 9), (bx - left) * z, (by - top) * z, z)
            else:                                          # embers: a dull red glow, breathing
                k = 0.5 + 0.5 * math.sin(now * 1.7)
                px_ = max(1, round(z))
                for dx, dy in ((-1, 0), (0, 0), (1, 0), (0, -1)):
                    v = int(150 + 70 * k * (dx == 0))
                    screen.fill((v, int(v * 0.32), 20), ((bx + dx - left) * z, (by + dy - top) * z, px_, px_))
        for x, y, (bx, by, w, h, shade, hot) in sorted(self.burning, key=lambda b: b[0] + b[1]):
            frame = int(now * FLAME_FPS + x * 7 + y * 13) % FRAMES
            sprite = self._flame(w, h, frame)
            r.blit_at_anchor(sprite, (w // 2, h + 2), (bx - left) * z, (by - top) * z, z)
        px = max(1, round(z))
        for sx, sy, vx, vy, age, life, size, shade in self.smoke:
            k = age / life
            alpha = int(175 * min(1, k * 4) * (1 - k) ** 0.6)
            if alpha < 8:
                continue
            n = max(1, round(size + 10 * k))
            img = self._puff(n, alpha, shade, px)
            half = img.get_width() / 2
            screen.blit(img, ((sx - left) * z - half, (sy - top) * z - half))
        for ex, ey, vx, vy, life in self.embers:
            if math.sin(now * 25 + ex) > -0.3:
                screen.fill((255, 170 if life > 0.6 else 110, 50), ((ex - left) * z, (ey - top) * z, px, px))

    def _halo(self, radius, k):
        key = (radius, round(k * 8))
        img = self._halos.get(key)
        if img is None:
            if len(self._halos) > 300:
                self._halos.clear()
            img = pygame.Surface((radius * 2, radius * 2))
            for rr in range(radius, 0, -max(1, radius // 28)):
                v = int(110 * key[1] / 8 * (1 - rr / radius) ** 1.6)
                pygame.draw.circle(img, (v, int(v * 0.55), int(v * 0.2)), (radius, radius), rr)
            self._halos[key] = img
        return img

    def draw_glow(self, screen, cam, now, night):
        """The fire's light on its surroundings: strong at night, faint by day (after the tint)."""
        if self.camp is not None:
            x, y, bx, by, state = self.camp
            lit = state == "burning"
            k = (0.15 + 0.85 * night) * (1.0 if lit else 0.35)
            flicker = 0.92 + 0.05 * math.sin(now * 9.3) + 0.03 * math.sin(now * 23.1)
            radius = max(4, int((22 if lit else 10) * cam.zoom * flicker))
            halo = self._halo(radius - radius % 4, k)
            hr = halo.get_width() // 2
            screen.blit(halo, ((bx - cam.left) * cam.zoom - hr, (by - 4 - cam.top) * cam.zoom - hr),
                        special_flags=pygame.BLEND_RGB_ADD)
        if not self.burning:
            return
        k = 0.25 + 0.75 * night
        z, left, top = cam.zoom, cam.left, cam.top
        step = max(1, len(self.burning) // 120)                  # a big fire: every few tiles is plenty
        for x, y, (bx, by, w, h, shade, hot) in self.burning[::step]:
            radius = max(4, int((10 + h * 0.6) * z * (0.9 + 0.1 * math.sin(now * 11 + x))))
            halo = self._halo(radius - radius % 4, k)
            hr = halo.get_width() // 2
            screen.blit(halo, ((bx - left) * z - hr, (by - h * 0.4 - top) * z - hr), special_flags=pygame.BLEND_RGB_ADD)
