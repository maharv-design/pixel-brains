"""Light and weather on screen: day and night, clouds, rain, snow, fog and lightning.

All of it is drawn on top of the finished world picture:
  * a color the whole screen is multiplied by (white at noon, warm at dusk, deep blue at night,
    greyer under clouds), with a warm lantern glow around the character at night,
  * rain streaks or snowflakes (snow when it's below freezing where you stand),
  * fog: soft banks drifting on the wind, thin around you and thicker farther off,
  * and lightning flashes in storms.

Everything eases toward its target over a second or two, so weather rolls in instead of
switching. Day and night only show at the live speed: at 1+ days per second it would strobe,
so the light settles to plain daylight. Rain and snow show up to 1 day per second.
"""
import math
import random

import numpy as np
import pygame

import config
from sim.weather import CLOUDY, FOG, RAIN, STORM

DAY = (255, 255, 255)
GOLDEN = (255, 196, 140)
NIGHT = (58, 70, 118)
SKY_DARKEN = {CLOUDY: 0.88, RAIN: 0.78, STORM: 0.62, FOG: 0.92}
SUNNY = {CLOUDY: 0.35, RAIN: 0.15, STORM: 0.05, FOG: 0.15}
FOG_COLOR = (206, 212, 218)
FOG_CELL = 8                 # screen pixels per cell of the fog's own (smoothed) picture
FOG_NEAR = 130               # screen pixels (at the starting zoom, 4) around you where it's thin...
FOG_FAR = 560                # ...thickening out to here (zoom out and the same ground is fewer pixels)
FOG_THIN, FOG_THICK = 28, 175   # its alpha close by and far off, in the thickest banks


def mix(a, b, t):
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(3))


def smoothstep(e0, e1, x):
    t = max(0.0, min(1.0, (x - e0) / (e1 - e0)))
    return t * t * (3 - 2 * t)


class Atmosphere:
    def __init__(self, size):
        self.w, self.h = size
        self.tint = pygame.Surface(size)
        self.haze = pygame.Surface(size, pygame.SRCALPHA)
        self.rng = random.Random(3)
        # Values that ease toward their targets (0..1 unless noted).
        self.daynight = 1.0          # how much day/night shows (0 at high speeds)
        self.weather_shows = 1.0     # how much weather shows (0 at very high speeds)
        self.rain = 0.0
        self.snow = 0.0
        self.fog = 0.0
        self.dark = 1.0              # cloud brightness multiplier
        self.sunny = 1.0             # how strong sunlight (and so shadows) is: 1 clear .. ~0 overcast
        self.flash = 0.0
        self.flashlight = False      # set by the renderer: the character's flashlight is on
        self.campfire = None         # set by the renderer: (screen x, y, strength 0..1) of your campfire
        self.facing = "down"
        self._beams = {}
        self.smoke = 0.0             # wildfire smoke in the air (0..1)
        self.smoke_target = 0.0      # set by the renderer from how much is burning
        self.drops = [(self.rng.random(), self.rng.random(), self.rng.random()) for _ in range(500)]
        self.t = 0.0
        self.wind = 0.3              # the wind's push on screen (-1 left .. 1 right), set by the renderer
        self._drift = 0.0            # how far the wind has carried rain and snow so far
        self._glow = {}
        self._fog_noise = None       # two tiling layers of soft noise, the fog's banks
        self._fog_img = None

    # --- state ---

    def update(self, dt, world, player, speed):
        dt = max(0.0, dt)                               # (a clock that stepped back blends nothing)
        self.t += dt
        self._drift += dt * self.wind
        k = 1 - math.exp(-1.2 * dt)                     # about a second to blend
        ease = lambda cur, target: cur + (target - cur) * k

        self.daynight = ease(self.daynight, 1.0 if speed < 0.5 else 0.0)
        self.weather_shows = ease(self.weather_shows, 1.0 if speed <= 1 else 0.0)

        c = world.climate
        w = c.weather
        cold = world.temperature_now(*player.tile) < 0.5
        falling = {RAIN: 0.55, STORM: 0.15 if c.dry_storm else 1.0}.get(w, 0.0)   # dry storm: a few drops
        self.rain = ease(self.rain, 0.0 if cold else falling)
        self.snow = ease(self.snow, falling * 0.8 if cold else 0.0)
        self.fog = ease(self.fog, 1.0 if w == FOG else 0.0)
        self.smoke = ease(self.smoke, self.smoke_target)
        self.dark = ease(self.dark, SKY_DARKEN.get(w, 1.0))
        self.sunny = ease(self.sunny, SUNNY.get(w, 1.0))
        if w == STORM and self.weather_shows > 0.5 and self.rng.random() < dt * 0.2:
            self.flash = 1.0                             # lightning
        self.flash = max(0.0, self.flash - dt * 4)

    def light_color(self, world):
        """The color the screen is multiplied by right now."""
        c = world.climate
        tod = world.time % 1.0
        length = c.day_length(world.time)
        rise, set_ = 0.5 - length / 2, 0.5 + length / 2
        day = smoothstep(rise - 0.03, rise + 0.03, tod) * (1 - smoothstep(set_ - 0.03, set_ + 0.03, tod))
        golden = max(1 - abs(tod - rise) / 0.07, 1 - abs(tod - set_) / 0.07, 0)
        color = mix(NIGHT, mix(DAY, GOLDEN, golden * 0.8), day)
        color = mix(DAY, color, self.daynight)
        dark = 1 + (self.dark - 1) * self.weather_shows
        s = self.smoke                                   # wildfire smoke: a dim, orange sun
        smoky = (1 - 0.12 * s, 1 - 0.3 * s, 1 - 0.5 * s)
        return tuple(min(255, v * dark * k) for v, k in zip(color, smoky)), day

    def shadow_strength(self, world):
        """How strong sun shadows are right now: 0 at night or under heavy cloud, 1 in full sun."""
        _, day = self.light_color(world)
        day = day * self.daynight + (1 - self.daynight)          # fast speeds: always day
        return day * (0.8 + (self.sunny - 0.8) * self.weather_shows) * (1 - 0.9 * self.smoke)

    # --- drawing ---

    def _lantern(self, radius):
        img = self._glow.get(radius)
        if img is None:
            img = pygame.Surface((radius * 2, radius * 2))
            for r in range(radius, 0, -2):
                v = int(255 * (1 - r / radius) ** 0.6)
                pygame.draw.circle(img, (v, int(v * 0.85), int(v * 0.6)), (radius, radius), r)
            self._glow = {radius: img}
        return img

    def _pool(self, radius):
        """Firelight on the ground: a warm oval (squashed, as the ground is seen at a slant)."""
        img = self._pools.get(radius) if hasattr(self, "_pools") else None
        if img is None:
            self._pools = {}
            img = pygame.Surface((radius * 2, radius))
            for r in range(radius, 0, -2):
                v = int(255 * (1 - r / radius) ** 0.8)
                pygame.draw.ellipse(img, (v, int(v * 0.7), int(v * 0.42)), (radius - r, radius // 2 - r // 2, 2 * r, r))
            self._pools[radius] = img
        return img

    def _beam(self, facing, zoom):
        """The flashlight's light: a soft cone on the ground in the direction you face, brightest
        near you. Returns (image, its apex in the image), cached per direction and zoom."""
        key = (facing, round(zoom * 4))
        hit = self._beams.get(key)
        if hit is None:
            if len(self._beams) > 24:
                self._beams.clear()
            length = int(64 * zoom)
            dx, dy = {"right": (1, 0), "left": (-1, 0), "down": (0, 1), "up": (0, -1)}[facing]
            y, x = np.mgrid[-length:length, -length:length].astype(np.float32)
            y *= 2                                       # the ground is seen at a slant: squash it
            along = x * dx + y * dy
            across = np.abs(-x * dy + y * dx)
            dist = np.hypot(x, y)
            spread = across / np.maximum(along, 1)
            cone = np.clip(1 - spread / 0.8, 0, 1) ** 0.7 * np.clip(1 - dist / (2 * length), 0, 1) ** 1.2
            cone *= np.clip(along / (6 * zoom), 0, 1)    # starts a little in front of the lens
            v = (255 * np.where(along > 0, cone, 0)).astype(np.uint8)
            rgb = np.stack([v, (v * 0.95).astype(np.uint8), (v * 0.8).astype(np.uint8)], axis=-1)
            img = pygame.surfarray.make_surface(np.ascontiguousarray(rgb.transpose(1, 0, 2)))
            hit = self._beams[key] = (img, (length, length))
        return hit

    def draw(self, screen, world, player_pos, zoom):
        color, day = self.light_color(world)
        if color != DAY:
            self.tint.fill([int(v) for v in color])
            night = (1 - day) * self.daynight
            if night > 0.05 and self.flashlight:         # a flashlight beam, and a little light around
                beam, (ax, ay) = self._beam(self.facing, zoom)
                faded = beam.copy()
                faded.fill([int(255 * night)] * 3, special_flags=pygame.BLEND_RGB_MULT)
                self.tint.blit(faded, (player_pos[0] - ax, player_pos[1] - 6 * zoom - ay),
                               special_flags=pygame.BLEND_RGB_MAX)
                glow = self._lantern(int(12 * zoom))
                faded = glow.copy()
                faded.fill([int(170 * night)] * 3, special_flags=pygame.BLEND_RGB_MULT)
                self.tint.blit(faded, (player_pos[0] - glow.get_width() // 2,
                                       player_pos[1] - glow.get_height() // 2 - 6 * zoom),
                               special_flags=pygame.BLEND_RGB_MAX)
            elif night > 0.05:                           # a lantern glow around the character
                glow = self._lantern(int(26 * zoom))
                glow.set_alpha(None)
                faded = glow.copy()
                faded.fill([int(255 * night)] * 3, special_flags=pygame.BLEND_RGB_MULT)
                self.tint.blit(faded, (player_pos[0] - glow.get_width() // 2,
                                       player_pos[1] - glow.get_height() // 2 - 6 * zoom),
                               special_flags=pygame.BLEND_RGB_MAX)
            if night > 0.05 and self.campfire is not None:   # a pool of warm firelight round your camp
                fx, fy, strength = self.campfire
                pool = self._pool(int(70 * zoom))
                faded = pool.copy()
                faded.fill([int(255 * night * strength)] * 3, special_flags=pygame.BLEND_RGB_MULT)
                self.tint.blit(faded, (fx - pool.get_width() // 2, fy - pool.get_height() // 2),
                               special_flags=pygame.BLEND_RGB_MAX)
            screen.blit(self.tint, (0, 0), special_flags=pygame.BLEND_RGB_MULT)

        shows = self.weather_shows
        if self.smoke > 0.02:                            # wildfire smoke: a brown-orange haze
            self.haze.fill((150, 112, 80, int(110 * self.smoke)))
            screen.blit(self.haze, (0, 0))
        if self.fog * shows > 0.02:
            self._fog(screen, self.fog * shows, player_pos, zoom, color)
        if self.rain * shows > 0.02:
            self._rain(screen, self.rain * shows)
        if self.snow * shows > 0.02:
            self._snow(screen, self.snow * shows)
        if self.flash * shows > 0.01:
            self.haze.fill((235, 240, 255, int(150 * self.flash * shows)))
            screen.blit(self.haze, (0, 0))

    def _noise(self, n, cells, seed):
        """An n x n tiling field of soft value noise, 0..1, with blobs about n / cells across."""
        rng = np.random.default_rng(seed)
        grid = rng.random((cells, cells)).astype(np.float32)
        f = np.arange(n, dtype=np.float32) * cells / n
        i0 = f.astype(int)
        t = f - i0
        t = t * t * (3 - 2 * t)
        i1 = (i0 + 1) % cells
        rows = grid[i0] * (1 - t)[:, None] + grid[i1] * t[:, None]
        return rows[:, i0] * (1 - t)[None, :] + rows[:, i1] * t[None, :]

    def _fog(self, screen, amount, player_pos, zoom, light):
        """Fog: two layers of soft banks drifting with the wind at different speeds, thin where
        you stand and thicker out toward the edges of the view, lit like everything else."""
        gw, gh = self.w // FOG_CELL + 2, self.h // FOG_CELL + 2
        if self._fog_noise is None:
            self._fog_noise = (self._noise(128, 6, 11), self._noise(128, 14, 12))
        big, small = self._fog_noise
        drift = self._drift * 6 + self.t * 0.6
        ys, xs = np.mgrid[0:gh, 0:gw].astype(np.float32)
        def sample(field, dx, dy, scale):
            ix = ((xs * scale + dx).astype(int)) % field.shape[1]
            iy = ((ys * scale + dy).astype(int)) % field.shape[0]
            return field[iy, ix]
        banks = 0.65 * sample(big, drift * 1.0, self.t * 0.25, 0.55) + 0.35 * sample(small, drift * 1.8, -self.t * 0.4, 0.9)
        banks = np.clip((banks - 0.25) / 0.6, 0, 1)
        px, py = player_pos[0] / FOG_CELL, player_pos[1] / FOG_CELL
        dist = np.hypot(xs - px, (ys - py) * 1.6) * FOG_CELL * 4 / max(zoom, 0.5)
        far = np.clip((dist - FOG_NEAR) / (FOG_FAR - FOG_NEAR), 0, 1)
        far = far * far * (3 - 2 * far)
        alpha = (FOG_THIN + (FOG_THICK - FOG_THIN) * far * (0.45 + 0.55 * banks)) * amount
        rgb = [int(c * v / 255) for c, v in zip(FOG_COLOR, light)]   # grey by day, dim blue at night
        if self._fog_img is None or self._fog_img.get_size() != (gw, gh):
            self._fog_img = pygame.Surface((gw, gh), pygame.SRCALPHA)
        self._fog_img.fill((*rgb, 0))
        pygame.surfarray.pixels_alpha(self._fog_img)[:] = alpha.T.astype(np.uint8)
        big_img = pygame.transform.smoothscale(self._fog_img, (gw * FOG_CELL, gh * FOG_CELL))
        screen.blit(big_img, (-FOG_CELL // 2, -FOG_CELL // 2))

    def _rain(self, screen, amount):
        n = int(len(self.drops) * amount)
        wind = 0.1 + 0.6 * self.wind                       # slant: steeper in a strong wind
        color = (150, 170, 205)
        for i in range(n):
            x0, y0, s = self.drops[i]
            speed = 900 + 500 * s
            y = (y0 * self.h + self.t * speed) % (self.h + 40) - 20
            x = (x0 * self.w + self._drift * speed * 0.6) % self.w
            pygame.draw.line(screen, color, (x, y), (x - 14 * wind, y - 14), 1)

    def _snow(self, screen, amount):
        n = int(len(self.drops) * amount * 0.7)
        for i in range(n):
            x0, y0, s = self.drops[i]
            y = (y0 * self.h + self.t * (40 + 40 * s)) % self.h
            x = (x0 * self.w + math.sin(self.t * 1.3 + i) * 12 + self.t * 6 + self._drift * 90) % self.w
            size = 2 if s > 0.5 else 1
            screen.fill((236, 240, 248), (x, y, size * 2, size * 2))
