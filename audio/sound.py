"""The sound board: plays a sound for things that happen (sim/events.py) and keeps the
ambient loops (audio/ambience.py) at the right volume.

Which file plays for what, and how loud, is all in data/sounds.toml; the files themselves are in
assets/sounds/. A missing file just means silence for that sound (listed once at startup), so
sounds can be added one at a time. If the computer has no sound device, the game runs silent.

Sounds that happen somewhere (a tree falling) are quieter the farther away they are, gone past
`hearing` tiles, and come from the left or right speaker by where they are on screen.
"""
import math
import os
import random
import tomllib

import pygame

import config
from audio import ambience
from sim.events import KINDS

ROOT = os.path.join(os.path.dirname(__file__), "..")
TABLE = os.path.join(ROOT, "data", "sounds.toml")
FOLDER = os.path.join(ROOT, "assets", "sounds")
AMBIENT_EVERY = 0.4          # seconds between looking at the surroundings
FADE = 1.5                   # seconds for an ambient layer to fade most of the way to its level
STEP_FRAMES = 4              # walk animation frames per footstep (8 frames = two steps)


class Sound:
    """One entry of the table: a few files to pick from, and how to play them."""

    def __init__(self, name, files, volume=1.0, cooldown=0.0, limit=3, vary=0.15):
        self.name, self.files = name, files
        self.volume, self.cooldown, self.limit, self.vary = volume, cooldown, limit, vary
        self.last = -1e9
        self.playing = []                                   # channels it's playing on


class SoundBoard:
    def __init__(self, table=TABLE, folder=FOLDER):
        self.on = False
        self.muted = False
        self.problems = []
        self.sounds, self.ambient = {}, {}
        self.volume, self.hearing = 1.0, 16.0
        self.levels = {}
        self._next_look = 0.0
        self._step = None
        self._flash = 0.0
        self._thunder = []                                  # (when, distance) of thunder to come
        self.clock = 0.0
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(44100, -16, 2, 512)
            pygame.mixer.set_num_channels(32)
        except pygame.error as e:                           # no sound device: play silent
            self.problems.append(f"no sound: {e}")
            return
        self.on = config.SOUND
        self._load(table, folder)
        for p in self.problems:
            print(f"[sound] {p}")

    # --- the table ---

    def _load(self, table, folder):
        try:
            with open(table, "rb") as f:
                data = tomllib.load(f)
        except (OSError, tomllib.TOMLDecodeError) as e:
            self.problems.append(f"can't read {os.path.relpath(table, ROOT)}: {e}")
            return
        settings = data.get("settings", {})
        self.volume = float(settings.get("volume", 1.0))
        self.hearing = float(settings.get("hearing", 16))
        cache, missing = {}, []

        def load_file(name):
            if name not in cache:
                path = os.path.join(folder, name)
                try:
                    cache[name] = pygame.mixer.Sound(path)
                except (pygame.error, FileNotFoundError):
                    cache[name] = None
                    missing.append(name)
            return cache[name]

        for key, entry in data.get("events", {}).items():
            if key.split(":")[0] not in KINDS:
                self.problems.append(f'[events."{key}"]: the game never makes a "{key.split(":")[0]}" '
                                     f"event (see sim/events.py for the list)")
                continue
            files = [s for s in (load_file(n) for n in entry.get("files", [])) if s is not None]
            if files:
                self.sounds[key] = Sound(key, files, entry.get("volume", 1.0), entry.get("cooldown", 0.0),
                                         entry.get("limit", 3), entry.get("vary", 0.15))
        reserved = 0
        for name, entry in data.get("ambient", {}).items():
            if name not in ambience.LAYERS:
                self.problems.append(f"[ambient.{name}]: no such layer (audio/ambience.py has: "
                                     f"{', '.join(ambience.LAYERS)})")
                continue
            snd = load_file(entry.get("file", ""))
            if snd is not None:
                self.ambient[name] = [snd, float(entry.get("volume", 1.0)), None, 0.0]  # sound, volume, channel, now
                reserved += 1
        pygame.mixer.set_reserved(reserved)
        for i, name in enumerate(self.ambient):
            self.ambient[name][2] = pygame.mixer.Channel(i)
        if missing:
            self.problems.append(f"{len(missing)} sound file(s) not in assets/sounds yet (silent for now): "
                                 + ", ".join(sorted(missing)[:8]) + (" ..." if len(missing) > 8 else ""))

    # --- playing ---

    def toggle_mute(self):
        self.muted = not self.muted
        if self.muted:
            pygame.mixer.stop() if self.on else None
            for amb in self.ambient.values():
                amb[3] = 0.0
        return self.muted

    def play(self, kind, detail=None, at=None, player=None):
        """Play the sound for an event: "kind:detail" if the table has it, else "kind".
        `at` is (x, y) in tiles for a sound that happens somewhere (needs `player`)."""
        if not self.on or self.muted:
            return
        snd = self.sounds.get(f"{kind}:{detail}") if detail is not None else None
        snd = snd or self.sounds.get(kind)
        if snd is None or self.clock - snd.last < snd.cooldown:
            return
        snd.playing = [c for c in snd.playing if c.get_busy()]
        if len(snd.playing) >= snd.limit:
            return
        vol = snd.volume * self.volume * (1 + random.uniform(-snd.vary, snd.vary))
        pan = 0.0
        if at is not None and player is not None:
            dx, dy = at[0] + 0.5 - player.x, at[1] + 0.5 - player.y
            d = math.hypot(dx, dy)
            if d >= self.hearing:
                return
            vol *= (1 - d / self.hearing) ** 1.5
            pan = max(-1.0, min(1.0, (dx - dy) / 12))      # screen left/right follows x - y
        ch = random.choice(snd.files).play()
        if ch is None:
            return
        ch.set_volume(max(0.0, min(1.0, vol * min(1, 1 - pan))), max(0.0, min(1.0, vol * min(1, 1 + pan))))
        snd.last = self.clock
        snd.playing.append(ch)

    # --- every frame ---

    def update(self, dt, world, player, renderer, quiet=False):
        """Play what happened since last frame, footsteps, thunder, and fade the ambience.
        quiet: a book or graph is open (the world is quieter behind it)."""
        self.clock += dt
        events = world.events.drain()
        if not self.on or self.muted:
            return
        for e in events:
            self.play(e.kind, e.detail, None if e.x is None else (e.x, e.y), player)
        self._footsteps(world, player)
        self._lightning(renderer.atmosphere)
        if self.ambient:
            if self.clock >= self._next_look:
                self._next_look = self.clock + AMBIENT_EVERY
                self.levels = ambience.levels(world, player, renderer.atmosphere)
            k = 1 - math.exp(-dt * 2.5 / FADE)
            duck = 0.45 if quiet else 1.0
            for name, amb in self.ambient.items():
                snd, vol, ch, now = amb
                target = self.levels.get(name, 0.0) * vol * self.volume * duck
                now += (target - now) * k
                if now < 0.003 and target < 0.003:
                    now = 0.0
                amb[3] = now
                if now > 0 and not ch.get_busy():
                    ch.play(snd, loops=-1)
                elif now == 0 and ch.get_busy():
                    ch.stop()
                ch.set_volume(now)

    def _footsteps(self, world, player):
        if not player.moving:
            self._step = None
            return
        step = int(player.walk_time * config.WALK_ANIM_FPS) // STEP_FRAMES
        if step != self._step and self._step is not None:
            self.play("step", ambience.ground(world, player))
        self._step = step

    def _lightning(self, atmosphere):
        """Thunder a moment after each flash (as if the strike were a few km off)."""
        if atmosphere.flash > 0.9 and self._flash <= 0.9:
            self._thunder.append(self.clock + random.uniform(0.6, 3.0))
        self._flash = atmosphere.flash
        if self._thunder and self.clock >= self._thunder[0]:
            self._thunder.pop(0)
            self.play("thunder")
