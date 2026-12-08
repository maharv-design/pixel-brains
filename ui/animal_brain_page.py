"""The Brains page for animals (PLAN.md 19f): G on the journal's Brains page.

An animal can't be sampled, so its brain is worked out from what you watched it do: every
choice it made while you watched (feed, rest, flee, join others), with how things were. The lab
fits a brain to those choices (sim/critter_brain.py fit), starting from its species' instinct.
Pick a reading from the list to see:

  * its network, as on the plant page: what it senses, six hidden units and what it chooses,
    links glowing by how much they push right now.
  * the situation, as sliders you can drag (hunger, danger, dark, cold, food, cover, company,
    alarm calls), with a few ready-made ones and "Where you watched it".
  * what it chooses there, beside its species' instinct; how well the reading guesses its
    choices; and in words, how it differs from the instinct and from others of its kind you've
    read (the jumpiest, the boldest), and how many hunters range where it lives.

Watch the same kind in a hawk-rich valley and in a quiet one, and compare: evolution has had
the prey there pay for every bold choice.
"""
import numpy as np
import pygame

from sim import critter_brain as CB
from sim.critters import KINDS
from sim.journal import CHECK_AFTER
from ui.brain_page import FAINT, DIM, GOLD, INSTINCT, TEXT, THIS, BrainPage, _short, _wrap

SLIDERS = [  # key (input index), label, low end, high end
    (0, "Hunger", "full", "starving"),
    (1, "Danger", "none", "right on it"),
    (2, "Dark", "day", "night"),
    (3, "Cold", "mild", "freezing"),
    (4, "Food", "none", "plenty"),
    (5, "Cover", "open", "thick"),
    (6, "Company", "alone", "a crowd"),
    (7, "Alarm calls", "quiet", "calling"),
]
PRESETS = [  # name, how it reads in a sentence, inputs
    ("You close by", "Hungry, with you close by", (0.75, 0.6, 0, 0.2, 0.6, 0.4, 0.2, 0)),
    ("Alarm call", "When an alarm call rings out", (0.5, 0, 0, 0.2, 0.5, 0.4, 0.3, 0.9)),
    ("Quiet feeding", "Feeding on a quiet day", (0.6, 0, 0, 0.2, 0.8, 0.5, 0.3, 0)),
    ("Full at nightfall", "Full, as night falls", (0.2, 0, 0.8, 0.3, 0.5, 0.5, 0.3, 0)),
    ("Winter morning", "On a cold winter morning", (0.75, 0, 0, 0.9, 0.3, 0.4, 0.6, 0)),
]
IN_SHORT = ("hunger", "danger", "dark", "cold", "food", "cover", "company", "alarm")
OUT_WORDS = {"forage": "feeding", "rest": "resting", "flee": "fleeing", "flock": "joining others"}
VERBS = {"forage": "feeds", "rest": "rests", "flee": "flees", "flock": "joins others"}
JUMPY = 0                     # the preset that tells jumpy from bold


def hunters_words(h):
    if h < 0.05:
        return "no hunters of it range where it lives"
    if h < 0.6:
        return "a few hunters of it range where it lives"
    return "many hunters of it range where it lives"


def decide(w, x):
    w1, b1, w2, b2 = (a[0] for a in CB.unpack(w[None, :]))
    h = np.tanh(x @ w1 + b1)
    return h, CB.think(w[None, :], x[None, :])[0]


def drift_words(w):
    """How this brain's choices differ from its instinct, in a sentence or two."""
    base = CB.instinct()
    found = []
    for _, phrase, v in PRESETS:
        x = np.array(v, np.float32)
        d = decide(w, x)[1] - decide(base, x)[1]
        for o, name in enumerate(CB.OUTPUTS):
            found.append((abs(float(d[o])), phrase, name, float(d[o])))
    found.sort(reverse=True)
    out, used = [], set()
    for size, phrase, name, d in found:
        if size < 0.05 or len(out) == 2:
            break
        if phrase in used:
            continue
        used.add(phrase)
        out.append(f"{phrase}, it {VERBS[name]} {size:.0%} {'more' if d > 0 else 'less'} often than its "
                   "instinct would.")
    if not out:
        out.append("So far it seems to think just like its instinct.")
    return out


class AnimalBrainPage(BrainPage):
    def __init__(self, font, small, head, title):
        super().__init__(font, small, head, title)
        self.mod, self.in_short, self.out_title = CB, IN_SHORT, "choice"
        self.x = np.array(PRESETS[0][2], np.float32)

    def readings(self, journal):
        return list(reversed(journal.animal_brains))

    def move(self, step, journal):
        n = len(journal.animal_brains)
        if not n:
            return False
        self.selected = (self.selected + step) % n
        return True

    def cycle(self, step):
        """A/D: through Where you watched it and the ready-made situations."""
        self.preset = (self.preset + 1 + step) % (len(PRESETS) + 1) - 1
        self._apply_preset()

    def _apply_preset(self, reading=None):
        if self.preset < 0:
            if reading is not None and reading.xs:
                self.x = np.array(reading.xs[-1], np.float32)
            else:
                self._shown = None
        else:
            self.x = np.array(PRESETS[self.preset][2], np.float32)

    def _slide(self, pos):
        rect, key = self._drag
        self.x[key] = max(0.0, min(1.0, (pos[0] - rect.x) / rect.w))
        self.preset = -2

    def _name(self, journal, r):
        return KINDS[r.key].name if journal.knows_animal(r.key) else "? ? ?"

    def draw(self, screen, rect, journal, world, list_w):
        x0, y0 = rect.x - 1, rect.y - 1
        reads = self.readings(journal)
        self._text(screen, "Brains: animals", (x0 + 14, y0 + 12), GOLD, self.head)
        self._text(screen, f"{len(reads)} worked out   G: plants", (x0 + 14, y0 + 32), DIM, self.small)
        px, py, pw = x0 + list_w + 20, y0 + 16, rect.w - list_w - 40
        self._rows, self._buttons, self._tracks = [], [], []
        if not reads:
            hint = ("No animal brains yet. Every animal has a small brain that picks what it does next: feed, "
                    "rest, flee, or join others of its kind. You can't take a sample of an animal, but you can "
                    "watch it (point and hold Q): every choice it makes goes in your notes, with how things were. "
                    "At the lab, a brain is worked out to fit those choices, and it shows up here. The longer you "
                    "watch, the closer the reading. Watch the same kind where hunters are many and where they're "
                    "few, and compare.")
            lh = self.font.get_linesize()
            for n, line in enumerate(_wrap(self.font, hint, pw)):
                self._text(screen, line, (px, py + 40 + n * lh), DIM)
            return
        self.selected = min(self.selected, len(reads) - 1)
        self._draw_list(screen, reads, world, x0, y0, rect.h, list_w, journal)
        r = reads[self.selected]
        if self._shown is not r:
            self._shown = r
            if self.preset < 0:
                self.preset = -1
                self._apply_preset(r)
        self._text(screen, self._name(journal, r), (px, py), TEXT, self.title)
        if not journal.knows_animal(r.key) and r.what:
            self._text(screen, f"the {r.what}", (px + self.title.size("? ? ?")[0] + 14, py + 10), DIM)
        where = (f"Watched {r.date}, {r.biome.lower()}: {len(r.ys)} choices"
                 + ("" if r.seed == world.seed else " (in an earlier world)"))
        self._text(screen, where, (px, py + 34), DIM)
        key = "links: warm pushes up, cool pushes down"
        self._text(screen, key, (px + pw - self.small.size(key)[0], py + 40), FAINT, self.small)

        x = self.x
        h, mine = decide(r.weights, x)
        _, base = decide(CB.instinct(), x)
        net_top = py + 58
        self._draw_net(screen, r.weights, x, h, mine, px, net_top, pw, 216)

        # --- the situation ---
        y = net_top + 226
        bx = px
        for p, label in [(-1, "Where you watched it")] + [(i, n) for i, (n, _, _) in enumerate(PRESETS)]:
            w = self.small.size(label)[0] + 16
            b = pygame.Rect(bx, y, w, 20)
            on = p == self.preset
            pygame.draw.rect(screen, (60, 56, 40) if on else (30, 32, 40), b)
            pygame.draw.rect(screen, GOLD if on else FAINT, b, 1)
            self._text(screen, label, (b.x + 8, b.y + 4), GOLD if on else DIM, self.small)
            self._buttons.append((b, p))
            bx += w + 6
        left_w = 330
        y += 30
        sy = y
        for i, label, lo, hi in SLIDERS:
            val = float(x[i])
            self._text(screen, label, (px, y), DIM, self.small)
            track = pygame.Rect(px + 92, y + 5, 150, 4)
            pygame.draw.rect(screen, (50, 52, 60), track)
            pygame.draw.rect(screen, (150, 140, 100), (track.x, track.y, round(track.w * val), track.h))
            knob = pygame.Rect(0, 0, 6, 12)
            knob.center = (track.x + round(track.w * val), track.centery)
            pygame.draw.rect(screen, GOLD, knob)
            self._tracks.append((track, i))
            word = lo if val < 0.34 else hi if val > 0.66 else "some"
            self._text(screen, word, (track.right + 12, y), TEXT, self.small)
            y += 20

        # --- what it chooses, beside its instinct ---
        cx, cw = px + left_w + 20, pw - left_w - 20
        y = sy
        self._text(screen, "What it chooses", (cx, y - 2), GOLD, self.small)
        lx = cx + 150
        for label, color in (("instinct", INSTINCT), ("this animal", THIS)):
            pygame.draw.rect(screen, color, (lx, y + 3, 8, 6))
            self._text(screen, label, (lx + 12, y - 1), DIM, self.small)
            lx += self.small.size(label)[0] + 28
        y += 18
        bar_w = cw - 130
        for o, name in enumerate(CB.OUTPUTS):
            self._text(screen, OUT_WORDS[name], (cx, y + 1), TEXT, self.small)
            for k, (share, color) in enumerate(((float(base[o]), INSTINCT), (float(mine[o]), THIS))):
                pygame.draw.rect(screen, (40, 42, 50), (cx + 100, y + k * 6, bar_w, 4))
                pygame.draw.rect(screen, color, (cx + 100, y + k * 6, round(bar_w * share), 4))
            self._text(screen, f"{float(mine[o]):.0%}", (cx + 106 + bar_w, y + 1), THIS, self.small)
            y += 20

        # --- in words ---
        y += 8
        lh = self.small.get_linesize()
        n = len(r.ys)
        if n >= CHECK_AFTER:
            m = n - n * 3 // 4
            lines = [(f"Fitted to {n - m} of its choices, this reading guessed {round(r.agree * m)} of the other "
                      f"{m} right; its instinct alone, {round(r.base_agree * m)}.", TEXT)]
        else:
            lines = [(f"This reading fits {round(r.agree * n)} of its {n} choices; its instinct alone, "
                      f"{round(r.base_agree * n)}. (A few more and the lab can check it on choices it held back.)", TEXT)]
        lines += [(t, TEXT) for t in drift_words(r.weights)]
        among = self._among(journal, r)
        lines.append((among[0].upper() + among[1:] + "; " + hunters_words(r.hunters) + ".", TEXT))
        if len(r.ys) < 60:
            lines.append(("Watch it longer for a closer reading (the same animal again adds to this one).", DIM))
        for text, color in lines:
            for line in _wrap(self.small, text, cw):
                self._text(screen, line, (cx, y), color, self.small)
                y += lh
            y += 2

    def _among(self, journal, r):
        """Where it stands among the others of its kind you've read: jumpy or bold."""
        same = [b for b in journal.animal_brains if b.key == r.key and len(b.ys) >= 10]
        name = KINDS[r.key].name if journal.knows_animal(r.key) else "its kind"
        if len(same) < 2 or r not in same:
            return f"the first of {name if name == 'its kind' else 'the ' + name + 's'} you've read well enough to compare"
        x = np.array(PRESETS[JUMPY][2], np.float32)
        flee = {id(b): float(decide(b.weights, x)[1][CB.FLEE]) for b in same}
        rank = sorted(same, key=lambda b: -flee[id(b)]).index(r)
        n = len(same)
        what = "the jumpiest" if rank == 0 else "the boldest" if rank == n - 1 else f"number {rank + 1} for jumpiness"
        return f"{what} of the {n} {name if name == 'its kind' else name + 's'} you've read"

    def _draw_list(self, screen, reads, world, x0, y0, h, list_w, journal=None):
        lines = [(self._name(journal, r), f"{r.biome}, {_short(r.date)}, {len(r.ys)} choices", i)
                 for i, r in enumerate(reads)]
        lh = self.small.get_linesize() * 2 + 2
        top, room = y0 + 54, (h - 54 - 4) // lh
        self.scroll = min(max(self.scroll, self.selected - room + 1), self.selected)
        self.scroll = max(0, min(self.scroll, len(lines) - room))
        for n, (name, where, i) in enumerate(lines[self.scroll:self.scroll + room]):
            y = top + n * lh
            rect = pygame.Rect(x0 + 8, y, list_w - 16, lh - 2)
            self._rows.append((rect, i))
            if i == self.selected:
                glow = pygame.Surface(rect.size, pygame.SRCALPHA)
                glow.fill((255, 240, 150, 36))
                screen.blit(glow, rect)
                pygame.draw.rect(screen, (255, 240, 150), rect, 1)
            self._text(screen, name, (x0 + 18, y + 2), TEXT, self.small)
            self._text(screen, where, (x0 + 18, y + 2 + self.small.get_linesize()), DIM, self.small)
