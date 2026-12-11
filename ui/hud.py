"""The status bar: date, time of day, weather, speed, plant counts, news, and the controls line."""
import time

import pygame

import config
from sim.journal import CAPACITY, NOTEBOOK, near_lab
from sim.species import SPECIES
from sim.weather import WEATHER_NAMES

TEXT = (235, 235, 220)
DIM = (175, 175, 160)
NEWS = (255, 236, 160)
NEWS_SECONDS = 6
PANEL_SECONDS = 25           # the camp log stays up this long


def date_text(world):
    year = world.day // config.DAYS_PER_YEAR + 1
    return f"Year {year}, {world.climate.season()} day {world.day % (config.DAYS_PER_YEAR // 4) + 1}"


class Hud:
    def __init__(self):
        self.font = pygame.font.Font(None, 22)
        self.big = pygame.font.Font(None, 28)
        self._news = None            # (text, real time it appeared)
        self._last_log = None
        self._panel = None           # (lines, real time it appeared): the camp log
        self.small = pygame.font.Font(None, 20)

    def _text(self, screen, text, pos, color=TEXT, font=None):
        font = font or self.font
        screen.blit(font.render(text, True, (0, 0, 0)), (pos[0] + 1, pos[1] + 1))
        screen.blit(font.render(text, True, color), pos)

    def draw_status(self, screen, world, speed, paused, actual_speed, fps, overlay, player=None, journal=None):
        c = world.climate
        minutes = int((world.time % 1.0) * 24 * 60)
        date = f"{date_text(world)}    {minutes // 60:02d}:{minutes % 60:02d}"
        self._text(screen, date, (10, 8))

        # A little bar that fills up over each day, so you can see time flowing.
        bx = 10 + self.font.size(date)[0] + 10
        pygame.draw.rect(screen, (50, 52, 60), (bx, 12, 60, 8))
        pygame.draw.rect(screen, (255, 240, 150), (bx, 12, round(60 * world.day_progress), 8))

        if paused:
            pace = "PAUSED   (. = finish the day)"
        elif speed < 1:
            pace = f"Live (a day lasts {round(1 / speed / 60)} min)"
        else:
            pace = f"Speed {speed} days/sec"
            if actual_speed < speed * 0.8:
                pace += f"  (computer managing ~{actual_speed:.0f})"
        self._text(screen, pace, (bx + 75, 8))

        # Weather where you are.
        weather = WEATHER_NAMES[c.weather]
        if player is not None:
            temp = world.temperature_now(*player.tile)
            if temp < 0.5 and weather in ("Rain", "Storm"):
                weather = "Snow" if weather == "Rain" else "Blizzard"
            weather += f", {temp:.0f} \N{DEGREE SIGN}C"
        if c.drought:
            weather += ", drought"
        elif c.wetness > 0.12:
            weather += ", soaked ground"
        self._text(screen, weather, (10, 28))

        # Plant counts (just the species you've identified), wrapped onto as many lines as they need.
        y, line = 48, ""
        if journal is not None:
            line = f"Backpack {len(journal.backpack)}/{CAPACITY}    Notebook {len(journal.notebook)}/{NOTEBOOK}"
        for key, sp in SPECIES.items():
            if journal is not None and not journal.known(key):
                continue
            entry = f"{sp.name} {world.counts[key]}"
            if line and self.font.size(line + "    " + entry)[0] > config.WINDOW_W - 140:
                self._text(screen, line, (10, y), color=DIM)
                y, line = y + 18, ""
            line = f"{line}    {entry}" if line else entry
        self._text(screen, line, (10, y), color=DIM)
        self._text(screen, f"World seed {world.seed}      Overlay: {overlay or 'off'}", (10, y + 20), color=DIM)
        self._text(screen, "WASD walk  Space pause  1-6 speed  "
                           "E sample/act  R roots  Q watch  C record  V count  J journal  F marker  B camp  O overlay  M sound  N new  I details  F5 save  Esc quit", (10, config.WINDOW_H - 24), color=DIM)
        fps_text = f"FPS {fps:.0f}"
        self._text(screen, fps_text, (config.WINDOW_W - self.font.size(fps_text)[0] - 10, 8), color=DIM)

        self._draw_hint(screen, world, player, journal)

        # News: the latest thing the weather did (a storm, a drought...), shown for a few seconds.
        if c.log and c.log[-1] is not self._last_log:
            self._last_log = c.log[-1]
            if speed <= 5:                               # at high speed there'd be a flood of them
                self._news = (c.log[-1][1], time.perf_counter())
        if self._news and time.perf_counter() - self._news[1] < NEWS_SECONDS:
            text = self._news[0]
            self._text(screen, text, ((config.WINDOW_W - self.big.size(text)[0]) // 2, 118), NEWS, self.big)

    def draw_watch(self, screen, status):
        """While you watch an animal: what it's doing, and how far along your notes are."""
        if status is None:
            return
        text, progress = status
        w = max(260, self.font.size(text)[0] + 20)
        x, y = (config.WINDOW_W - w) // 2, config.WINDOW_H - 92
        self._text(screen, text, (x + (w - self.font.size(text)[0]) // 2, y), TEXT)
        pygame.draw.rect(screen, (50, 52, 60), (x, y + 20, w, 6))
        pygame.draw.rect(screen, NEWS if progress < 1 else (140, 210, 140), (x, y + 20, round(w * min(1, progress)), 6))

    def show_panel(self, lines):
        """The camp log (sim/camp.py), on a panel for a while."""
        self._panel = (lines, time.perf_counter())

    def dismiss(self):
        """Any key or click: put away the message and the camp log."""
        self._news = None
        self._panel = None

    def draw_panel(self, screen):
        if self._panel is None:
            return
        lines, at = self._panel
        lines = lines + ["", "(any key or click to close)"]
        age = time.perf_counter() - at
        if age > PANEL_SECONDS:
            self._panel = None
            return
        lh = self.small.get_linesize() + 1
        w = max(self.small.size(line)[0] for line in lines) + 28
        h = lh * len(lines) + 20
        x, y = (config.WINDOW_W - w) // 2, 150
        alpha = int(215 * min(1.0, (PANEL_SECONDS - age) / 1.5))
        box = pygame.Surface((w, h), pygame.SRCALPHA)
        box.fill((18, 20, 26, alpha))
        pygame.draw.rect(box, (255, 240, 150, alpha // 3), box.get_rect(), 1)
        screen.blit(box, (x, y))
        for n, line in enumerate(lines):
            color = NEWS if n == 0 else DIM if line.startswith(("   ", "(")) else TEXT
            self._text(screen, line, (x + 14, y + 10 + n * lh), color, self.small)

    def draw_quiet(self, screen, world):
        """Sitting still a while: just the world, and the time, faintly in a corner."""
        minutes = int((world.time % 1.0) * 24 * 60)
        text = f"{minutes // 60:02d}:{minutes % 60:02d}"
        img = self.font.render(text, True, (150, 150, 140))
        img.set_alpha(110)
        screen.blit(img, (config.WINDOW_W - img.get_width() - 14, config.WINDOW_H - img.get_height() - 10))

    def say(self, text):
        """Show a short message in the middle of the screen for a few seconds."""
        self._news = (text, time.perf_counter())

    def _draw_hint(self, screen, world, player, journal=None):
        """A quiet line near the bottom when you're at the lab with samples, standing at a fork
        or by one of your markers."""
        if player is None:
            return
        if journal is not None and (journal.backpack or journal.notebook) and near_lab(world, player):
            n, m = len(journal.backpack), len(journal.notebook)
            what = [f"the {n} sample{'s' if n != 1 else ''} in your backpack"] if n else []
            what += [f"{m} page{'s' if m != 1 else ''} of notes" if what else f"the {m} page{'s' if m != 1 else ''} of your notebook"] if m else []
            hint = f"At the lab.  Press E to study {' and '.join(what)}"
            self._text(screen, hint, ((config.WINDOW_W - self.font.size(hint)[0]) // 2, config.WINDOW_H - 52), NEWS)
            return
        tx, ty = player.tile
        near = [(tx + dx, ty + dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
        hint = None
        markers = [world.thing_at(*t) for t in near if world.in_bounds(*t)]
        markers = [m for m in markers if m is not None and m.kind == "marker"]
        if markers:
            m = markers[0]
            from sim.things import compass
            way = compass(*m.direction) if m.direction else "toward the lab"
            hint = f"Your {m.color_name} marker ({m.number}): the arrow points {way}"
        elif any(world.in_bounds(*t) and world.waters.is_ford(*t) and world.thing_at(*t) is None for t in near):
            hint = "A ford.  Point at the water and press E to lay stepping stones (3 hours)"
        elif any(t in world.trails.forks for t in near):
            hint = "A fork in the trail.  Press F to leave a marker pointing back the way you came"
        if hint:
            w = self.font.size(hint)[0]
            self._text(screen, hint, ((config.WINDOW_W - w) // 2, config.WINDOW_H - 52), NEWS)
