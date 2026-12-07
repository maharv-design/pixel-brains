"""The population graph (a page of the journal): how many grasses, flowers, trees... over the years, one line per kind.

A log scale, so the mushrooms (hundreds) and the grasses (tens of thousands) both show their ups
and downs. Winters are shaded, so you can see which kinds die back each year and which hold on."""
import math

import numpy as np
import pygame

import config
from sim.census import GROUPS

W, H = 900, 420
BG = (24, 28, 30, 228)
GRID = (70, 76, 78)
TEXT = (230, 230, 214)
DIM = (160, 160, 148)
WINTER = (60, 76, 104, 70)


class PopulationGraph:
    def __init__(self):
        self.font = pygame.font.Font(None, 20)
        self.big = pygame.font.Font(None, 28)

    def draw(self, screen, world, rect=None):
        """Draws into rect (the journal's page), or a panel in the middle of the screen."""
        if rect is None:
            rect = pygame.Rect((config.WINDOW_W - W) // 2, (config.WINDOW_H - H) // 2, W, H)
            panel = pygame.Surface(rect.size, pygame.SRCALPHA)
            panel.fill(BG)
            pygame.draw.rect(panel, (120, 126, 120), panel.get_rect(), 1)
        else:
            rect = pygame.Rect(rect)
            panel = pygame.Surface(rect.size, pygame.SRCALPHA)     # on the journal's paper
        self._draw(panel, world, *rect.size)
        screen.blit(panel, rect.topleft)

    def _draw(self, panel, world, W, H):
        panel.blit(self.big.render("Plant populations", True, TEXT), (16, 12))
        panel.blit(self.font.render("by kind, every day (log scale)", True, DIM), (210, 18))

        days, counts = world.census.table()
        px, py, pw, ph = 64, 48, W - 64 - 220, H - 48 - 40       # the plot area
        if len(days) < 2:
            panel.blit(self.font.render("Give it a day or two...", True, DIM), (px, py + 20))
            return

        d0, d1 = days[0], max(days[-1], days[0] + 30)
        top = max(1.0, counts.max())
        low = counts[counts > 0].min() if (counts > 0).any() else 1.0
        lo = float(math.floor(math.log10(max(1.0, low))))       # between the powers of ten around
        hi = float(max(lo + 1, math.ceil(math.log10(top) + 0.05)))   # the smallest and the largest

        def sx(d):
            return px + (d - d0) / (d1 - d0) * pw

        def sy(v):
            return py + ph - (np.log10(np.maximum(v, 1)) - lo) / (hi - lo) * ph

        # Winters (the last quarter of each year) shaded.
        year = config.DAYS_PER_YEAR
        shade = pygame.Surface((W, H), pygame.SRCALPHA)
        for y in range(d0 // year, d1 // year + 1):
            a, b = max(d0, y * year + 3 * year // 4), min(d1, (y + 1) * year)
            if b > a:
                shade.fill(WINTER, (sx(a), py, sx(b) - sx(a), ph))
        panel.blit(shade, (0, 0))

        # Gridlines at each power of ten, and year marks along the bottom.
        for e in range(int(lo), int(hi) + 1):
            yy = sy(10 ** e)
            pygame.draw.line(panel, GRID, (px, yy), (px + pw, yy))
            label = f"{10 ** e:,}" if e < 6 else f"{10 ** (e - 6)}M"
            t = self.font.render(label, True, DIM)
            panel.blit(t, (px - 6 - t.get_width(), yy - 7))
        step = max(1, math.ceil((d1 - d0) / year / 8))
        for y in range(d0 // year, d1 // year + 1, step):
            if y * year < d0:
                t = self.font.render(f"Year {y + 1}", True, DIM)
                panel.blit(t, (px + 3, py + ph + 6))
                continue
            xx = sx(y * year)
            pygame.draw.line(panel, GRID, (xx, py + ph), (xx, py + ph + 4))
            t = self.font.render(f"Year {y + 1}", True, DIM)
            panel.blit(t, (xx + 3, py + ph + 6))
        pygame.draw.rect(panel, GRID, (px, py, pw, ph), 1)

        # One line per kind (thinned to about one point per pixel).
        every = max(1, len(days) // pw)
        xs = sx(days[::every])
        ly = py + 4
        for g, (name, color) in enumerate(GROUPS):
            col = counts[:, g]
            if col.max() <= 0:
                continue
            ys = sy(col[::every])
            pts = list(zip(xs.tolist(), ys.tolist()))
            pygame.draw.lines(panel, color, False, pts, 2)
            # legend, with today's count and how it compares with a year ago
            now = int(col[-1])
            back = min(len(col) - 1, year)
            then = col[-1 - back]
            trend = "" if back < year or then <= 0 else f"  {100 * (now - then) / then:+.0f}%"
            pygame.draw.rect(panel, color, (px + pw + 18, ly + 4, 14, 4))
            panel.blit(self.font.render(name, True, TEXT), (px + pw + 38, ly))
            panel.blit(self.font.render(f"{now:,}{trend}", True, DIM), (px + pw + 38, ly + 15))
            ly += 40
        panel.blit(self.font.render("% = change since a year ago", True, DIM), (px + pw + 18, py + ph - 10))
