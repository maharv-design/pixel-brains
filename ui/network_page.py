"""The Underground page of the journal (PLAN.md 17): what you've worked out about the network.

Before you've found it: the clues you've noticed (mushrooms that only come up near certain
trees), and how to look (dig a root sample, R, and study it at the lab).

Once a root sample has shown threads: the fungi you've traced, your root samples, and a map.
At first the map only shows where you've dug (threads or none); trace the network in a few
samples and you can picture all of it (the Underground overlay too): each fungus's threads in
its color, hubs where big trees crowd together, and a drought signal as a pale glow moving
along them. Beside the map: how many separate networks, how many trees they link, and what's
moving right now.

The map is drawn one pixel per patch of soil (sim/network.py CELL) and scaled up, so it comes
out in crisp pixels like the rest of the game.
"""
import numpy as np
import pygame

from sim.journal import PICTURE_AFTER
from sim.network import AM, CELL, FRUIT, THREADS
from render.iso import BIOME_COLORS

TEXT = (235, 235, 220)
DIM = (150, 150, 138)
FAINT = (95, 95, 88)
GOLD = (255, 236, 160)
SCIENCE = ("Well established: fungi trade water and nutrients for plants' sugar, and most plants "
           "have a partner. The commonest kind (arbuscular) lives inside the roots of grasses and "
           "flowers and makes no mushroom. Still argued about: how many trees one fungus really links, "
           "how much sugar moves tree to tree, and whether trees warn each other. A 2023 review found "
           "these claims often overstated. Here the trees start out ignoring the warnings; evolution "
           "decides if listening pays.")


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


class NetworkPage:
    def __init__(self, font, small, head, title):
        self.font, self.small, self.head, self.title = font, small, head, title
        self.selected = 0            # 0 = every fungus you've traced, then one at a time
        self._rows = []
        self._map = None             # (key, surface)
        self._base = None

    def choices(self, journal):
        return [None] + sorted(journal.traced)

    def move(self, step, journal):
        if not journal.network_found:
            return False
        self.selected = (self.selected + step) % len(self.choices(journal))
        return True

    def click(self, pos):
        for rect, i in self._rows:
            if rect.collidepoint(pos):
                self.selected = i
                return True
        return False

    def _text(self, screen, text, pos, color=TEXT, font=None):
        screen.blit((font or self.font).render(text, True, color), pos)

    def _para(self, screen, text, x, y, width, color=TEXT, font=None):
        font = font or self.font
        for line in _wrap(font, text, width):
            self._text(screen, line, (x, y), color, font)
            y += font.get_linesize()
        return y

    def _name(self, world, journal, key):
        return world.network.name(key, journal)

    def _hosts(self, world, journal, key):
        net = world.network
        k = net.keys.index(key)
        sl = world.species_list
        trees = [sl[i] for i in np.flatnonzero(net.host[:, k]) if sl[i].form in ("tree", "conifer")]
        names = [sp.name if journal.known(sp.key) else "a tree you don't know" for sp in trees]
        if key == AM:
            names = ["most grasses, wildflowers and shrubs"] + [n for n in names if n != "a tree you don't know"]
        names = list(dict.fromkeys(names))
        return ", ".join(names[:-1]) + (" and " if len(names) > 1 else "") + names[-1] if names else "trees"

    def draw(self, screen, rect, journal, world, list_w):
        x0, y0 = rect.x - 1, rect.y - 1
        self._rows = []
        self._text(screen, "Underground", (x0 + 14, y0 + 12), GOLD, self.head)
        px, py, pw = x0 + list_w + 20, y0 + 16, rect.w - list_w - 40
        if not journal.network_found:
            self._text(screen, f"{len(journal.roots)} root sample{'s' if len(journal.roots) != 1 else ''} studied",
                       (x0 + 14, y0 + 32), DIM, self.small)
            self._draw_clues(screen, journal, world, px, py, pw)
            return
        self._text(screen, f"{len(journal.traced)} fungus network{'s' if len(journal.traced) != 1 else ''} traced",
                   (x0 + 14, y0 + 32), DIM, self.small)
        choices = self.choices(journal)
        self.selected = min(self.selected, len(choices) - 1)
        lh = self.font.get_linesize()
        y = y0 + 54
        for i, key in enumerate(choices):
            r = pygame.Rect(x0 + 8, y, list_w - 16, lh)
            self._rows.append((r, i))
            if i == self.selected:
                glow = pygame.Surface(r.size, pygame.SRCALPHA)
                glow.fill((255, 240, 150, 36))
                screen.blit(glow, r)
                pygame.draw.rect(screen, (255, 240, 150), r, 1)
            if key is None:
                self._text(screen, "All you've traced", (x0 + 24, y + 1))
            else:
                pygame.draw.rect(screen, world.network.color(key), (x0 + 18, y + 6, 8, 6))
                self._text(screen, self._name(world, journal, key), (x0 + 32, y + 1))
            y += lh
        # your root samples, newest first
        y += 14
        self._text(screen, "Root samples", (x0 + 14, y), GOLD, self.small)
        y += self.small.get_linesize() + 2
        for r in list(reversed(journal.roots))[:8]:
            found = ", ".join(self._name(world, journal, k) for k in r.threads) or "no threads"
            self._text(screen, f"{r.date.replace('Year ', 'Y').replace(' day ', ' ')}, {r.biome.lower()}",
                       (x0 + 14, y), DIM, self.small)
            self._text(screen, found, (x0 + 24, y + self.small.get_linesize()), TEXT, self.small)
            y += 2 * self.small.get_linesize() + 2
        self._para(screen, SCIENCE, x0 + 14, max(y + 8, rect.bottom - 150), list_w - 28, FAINT, self.small)

        sel = choices[self.selected]
        keys = [k for k in journal.traced if sel is None or k == sel]
        side = 220
        size = min(pw - side - 16, rect.h - 40)
        self._draw_map(screen, journal, world, keys, px, py, size)
        sx, sw = px + size + 16, pw - size - 16
        y = py
        if sel is None:
            self._text(screen, "All you've traced", (sx, y), TEXT, self.head)
            y += 30
            for k in keys:
                pygame.draw.rect(screen, world.network.color(k), (sx, y + 5, 8, 6))
                y = self._para(screen, f"{self._name(world, journal, k)}: with {self._hosts(world, journal, k)}",
                               sx + 14, y, sw - 14, TEXT, self.small) + 4
            y += 6
            y = self._para(screen, "Pick one on the left to see it alone.", sx, y, sw, DIM, self.small)
        else:
            self._text(screen, self._name(world, journal, sel), (sx, y), TEXT, self.head)
            y += 28
            y = self._para(screen, f"Partners with {self._hosts(world, journal, sel)}.", sx, y, sw, DIM, self.small)
            y += 4
            y = self._para(screen, f"Found in {journal.traced[sel]} of your root samples.", sx, y, sw, DIM, self.small)
        y += 12
        if journal.can_picture:
            for k in keys if sel is not None else []:
                s = world.network.stats(k)
                if k == AM:
                    land = float((world.network.myc[-1] > THREADS).mean())
                    rows = [("Plants with it", f"about {s['trees']}"),
                            ("Where", f"in the soil under about {land:.0%} of the land: "
                                      "patchy, short-lived links, not one big web")]
                else:
                    rows = [("Separate networks", str(s["networks"])),
                            ("Trees linked", f"about {s['trees']}"),
                            ("Biggest network", f"about {s['biggest']} trees"),
                            ("Hubs", f"{s['hubs']} spots with big trees close together")]
                rows += [
                        ("Sugar", f"reaching about {s['helping']} shaded seedlings" if s["helping"] else "nothing much moving"),
                        ("Drought signal", f"spreading through {s['signal']} patches" if s["signal"] else "quiet")]
                for label, value in rows:
                    self._text(screen, label, (sx, y), DIM, self.small)
                    y = self._para(screen, value, sx + 8, y + self.small.get_linesize(), sw - 8, TEXT, self.small) + 4
        else:
            left = PICTURE_AFTER - journal.samples_with_threads
            y = self._para(screen, f"The map shows only where you've dug so far. Find threads in {left} more root "
                                   f"sample{'s' if left != 1 else ''} and you'll be able to picture the whole "
                                   "network (and see it in the field with O).", sx, y, sw, DIM, self.small)

    def _draw_clues(self, screen, journal, world, px, py, pw):
        self._text(screen, "What's below ground?", (px, py), TEXT, self.title)
        y = py + 46
        net = world.network
        clues = []
        for key in net.keys:
            if key != AM and journal.known(key):
                clues.append(f"{self._name(world, journal, key)} only ever comes up near "
                             f"{self._hosts(world, journal, key)}. Never out in the open.")
        if not clues:
            clues.append("Some mushrooms seem to come up only near particular kinds of trees. "
                         "Identify a few and see.")
        clues.append("Every so often a tree seedling thrives in shade far too deep for it. Where does it get "
                     "the food it can't make itself?")
        self._text(screen, "What you've noticed", (px, y), GOLD, self.small)
        y += self.small.get_linesize() + 4
        for c in clues:
            self._text(screen, "-", (px, y))
            y = self._para(screen, c, px + 14, y, pw - 14) + 6
        y += 10
        hint = ("A mushroom is only where a fungus comes up to drop its spores: the fungus itself is a web of "
                "threads in the soil. Point at the ground under some trees and press R to dig a root sample, "
                "then study it at the lab to see what's down there.")
        if journal.roots:
            hint = ("Your root samples so far have shown nothing. Try under trees where those mushrooms come up: "
                    "an older stand of trees, not a young grove.")
        self._para(screen, hint, px, y, pw, DIM)

    def _draw_map(self, screen, journal, world, keys, x, y, size):
        net = world.network
        key = (world.day, tuple(keys), journal.can_picture, len(journal.roots))
        if self._map is None or self._map[0] != key:
            if self._base is None or self._base[0] != world.seed:
                t = world.terrain
                c = BIOME_COLORS[t.biome][::CELL, ::CELL].astype(np.float32) * 0.33
                water = t.is_water[::CELL, ::CELL]
                c[water] = (22, 38, 60)
                self._base = (world.seed, c)
            img = self._base[1].copy()
            if journal.can_picture:
                best = np.zeros(img.shape[:2], np.float32)
                for k in keys:
                    i = net.keys.index(k)
                    d = net.myc[i]
                    take = (d > 0.04) & (d > best)
                    a = np.clip(d / FRUIT, 0.25, 1.0)[..., None]
                    img = np.where(take[..., None], img * (1 - a) + np.array(net.color(k), np.float32) * a, img)
                    best = np.maximum(best, d)
                    hub = (net.roots[i] >= 3) & (d > 0.6)
                    img[hub] = np.minimum(255, np.array(net.color(k), np.float32) * 1.3)
                sig = np.max([net.signal[net.keys.index(k)] for k in keys], axis=0) if keys else 0
                glow = (np.asarray(sig) > 0.15) & (best > THREADS)
                img[glow] = img[glow] * 0.4 + 150
            # where you've dug: a light dot with threads, a dark one without
            for r in journal.roots:
                if r.seed != world.seed:
                    continue
                cy, cx = r.tile[1] // CELL, r.tile[0] // CELL
                if 0 <= cy < img.shape[0] and 0 <= cx < img.shape[1]:
                    hit = [k for k in r.threads if k in keys]
                    img[cy, cx] = net.color(hit[0]) if hit else (90, 90, 90)
            lx, ly = world.lab.x // CELL, world.lab.y // CELL
            img[max(0, ly - 1):ly + 2, max(0, lx - 1):lx + 2] = (240, 240, 230)
            surf = pygame.surfarray.make_surface(np.clip(img, 0, 255).astype(np.uint8).transpose(1, 0, 2))
            self._map = (key, pygame.transform.scale(surf, (size, size)))
        screen.blit(self._map[1], (x, y))
        pygame.draw.rect(screen, (110, 104, 80), (x - 1, y - 1, size + 2, size + 2), 1)
        # the key, under the map
        ly, lx = y + size + 8, x
        items = [((90, 90, 90), "dug, no threads"), ((240, 240, 230), "the lab")]
        if journal.can_picture:
            items = [(net.color(keys[0]) if len(keys) == 1 else (200, 120, 90), "threads (brighter: thicker)"),
                     ((215, 190, 185), "drought signal moving now")] + items
        else:
            items = [(net.color(keys[0]) if len(keys) == 1 else (200, 120, 90), "dug, threads found")] + items
        for color, label in items:
            pygame.draw.rect(screen, color, (lx, ly + 4, 8, 8))
            self._text(screen, label, (lx + 13, ly + 1), DIM, self.small)
            lx += self.small.size(label)[0] + 30
        self._text(screen, "lab", (x + world.lab.x * size // world.width + 6,
                                   y + world.lab.y * size // world.height - 6), TEXT, self.small)
