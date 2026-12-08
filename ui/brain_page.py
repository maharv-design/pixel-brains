"""The Brains page of the journal (PLAN.md 16): the brain inspector.

Every plant sample you study at the lab has its brain read (sim/brain.py), and lands here. Pick
one from the list to see:

  * its network, drawn as nodes and links: what it senses on the left, its five hidden units,
    and where its effort goes on the right. Links glow by how much they matter right now
    (warm = pushing up, cool = pushing down), so you can watch it think.
  * the situation, as sliders you can drag: light, dryness, frost, time of year and age, with
    a few ready-made situations (and "Where it grew", what it was sensing when you sampled it).
  * what it decides there, next to the instinct its species starts from and the old fixed
    rules (an even split), and in words how evolution has changed its mind.

Sample the same species in different places (mountains, dry plains, wet lowlands) and compare.

The network is drawn at half resolution with no smoothing and scaled up 2x, like the web of
plants, so it comes out as crisp pixels.
"""
import math

import numpy as np
import pygame

from sim import brain as B

TEXT = (235, 235, 220)
DIM = (150, 150, 138)
FAINT = (95, 95, 88)
GOLD = (255, 236, 160)
BG = (20, 22, 28)
POS = (240, 170, 90)          # a link pushing its target up
NEG = (110, 160, 230)         # ...or down
RULES = (110, 110, 104)
INSTINCT = (170, 150, 100)
THIS = (255, 226, 130)
SCALE = 2

SLIDERS = [  # key, label, low end, high end
    ("light", "Light", "deep shade", "full sun"),
    ("dry", "Dryness", "soaked", "parched"),
    ("frost", "Cold", "mild", "frost now"),
    ("year", "Time of year", "", ""),
    ("age", "Age", "seedling", "old"),
    ("net", "Network", "silent", "drought warning"),
]
SEASONS = ("spring", "summer", "autumn", "winter")
PRESETS = [  # name, how it reads in a sentence, slider values
    ("Shaded seedling", "As a seedling in shade", dict(light=0.15, dry=0.5, frost=0.2, year=0.3, age=0.05, net=0)),
    ("Dry summer", "In a dry summer", dict(light=0.9, dry=0.95, frost=0.1, year=0.35, age=0.6, net=0)),
    ("Autumn chill", "In an autumn chill", dict(light=0.7, dry=0.5, frost=0.8, year=0.62, age=0.6, net=0)),
    ("Long days", "On long summer days", dict(light=0.9, dry=0.45, frost=0.1, year=0.27, age=0.6, net=0)),
    ("Warned", "Warned of drought through its roots", dict(light=0.9, dry=0.5, frost=0.1, year=0.3, age=0.6, net=1)),
]
IN_SHORT = ("light", "dryness", "frost", "day length", "lengthening", "age", "network")
OUT_WORDS = {"grow": "growing up", "roots": "roots", "seeds": "seeds", "harden": "hardening off"}


def to_inputs(v):
    """Slider values (0..1 each) -> the brain's inputs."""
    a = 2 * math.pi * v["year"]
    return np.array([2 * v["light"] - 1, 2 * v["dry"] - 1, 2 * v["frost"] - 1,
                     math.sin(a), math.cos(a), 2 * v["age"] - 1, v.get("net", 0.0)], np.float32)


def from_inputs(x):
    year = (math.atan2(float(x[3]), float(x[4])) / (2 * math.pi)) % 1.0
    return dict(light=(x[0] + 1) / 2, dry=(x[1] + 1) / 2, frost=(x[2] + 1) / 2, year=year, age=(x[5] + 1) / 2,
                net=float(x[6]) if len(x) > 6 else 0.0)


def decide(w, x):
    """Hidden activations and effort shares of one brain w for inputs x."""
    w1, b1, w2, b2 = (a[0] for a in B.unpack(w[None, :]))
    h = np.tanh(x @ w1 + b1)
    return h, B.think(w[None, :], x[None, :])[0]


def mix(c, k, base=BG):
    return tuple(int(b + (a - b) * k) for a, b in zip(c, base))


def drift_words(w, hears=True):
    """How this brain's choices differ from the instinct, in a sentence or two. (A plant with no
    partner fungus never hears the network, so what its brain would do then doesn't count.)"""
    base = B.instinct()
    found = []
    for _, phrase, v in PRESETS:
        if v.get("net") and not hears:
            continue
        x = to_inputs(v)
        d = decide(w, x)[1] - decide(base, x)[1]
        for o, name in enumerate(B.OUTPUTS):
            found.append((abs(float(d[o])), phrase, name, float(d[o])))
    found.sort(reverse=True)
    out, used = [], set()
    for size, phrase, name, d in found:
        if size < 0.03 or len(out) == 2:
            break
        if phrase in used:
            continue
        used.add(phrase)
        out.append(f"{phrase}, it puts {size:.0%} {'more' if d > 0 else 'less'} of its effort into "
                   f"{OUT_WORDS[name]} than its instinct would.")
    if not out:
        out.append("It still thinks almost exactly like its instinct.")
    return out


class BrainPage:
    def __init__(self, font, small, head, title):
        self.font, self.small, self.head, self.title = font, small, head, title
        self.pix = pygame.font.Font(None, 16)            # drawn without smoothing at canvas size
        self.selected = 0
        self.scroll = 0
        self.values = dict(PRESETS[0][2])
        self.preset = -1                                 # -1 = where it grew
        self._shown = None                               # the reading the sliders were set for
        self._rows, self._buttons, self._tracks = [], [], []
        self._drag = None
        self.mod, self.in_short, self.out_title = B, IN_SHORT, "effort"   # (the animal page: its own)

    # --- the list ---

    def readings(self, journal):
        """Newest first, so a fresh trip to the lab is at the top."""
        return list(reversed(journal.brains))

    def move(self, step, journal):
        n = len(journal.brains)
        if not n:
            return False
        self.selected = (self.selected + step) % n
        return True

    def cycle(self, step):
        """A/D: through Where it grew and the ready-made situations."""
        self.preset = (self.preset + 1 + step) % (len(PRESETS) + 1) - 1
        self._apply_preset()

    def _apply_preset(self, reading=None):
        if self.preset < 0:
            if reading is not None:
                self.values = from_inputs(reading.senses)
            else:
                self._shown = None                       # set again at the next draw
        else:
            self.values = dict(PRESETS[self.preset][2])

    # --- input ---

    def event(self, ev):
        """True if the selection in the list changed."""
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            for rect, i in self._rows:
                if rect.collidepoint(ev.pos):
                    self.selected = i
                    return True
            for rect, p in self._buttons:
                if rect.collidepoint(ev.pos):
                    self.preset = p
                    self._apply_preset()
                    return False
            for rect, key in self._tracks:
                if rect.inflate(0, 10).collidepoint(ev.pos):
                    self._drag = (rect, key)
                    self._slide(ev.pos)
        elif ev.type == pygame.MOUSEMOTION and self._drag:
            self._slide(ev.pos)
        elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
            self._drag = None
        return False

    def _slide(self, pos):
        rect, key = self._drag
        self.values[key] = max(0.0, min(1.0, (pos[0] - rect.x) / rect.w))
        self.preset = -2                                 # your own situation

    # --- drawing ---

    def _text(self, screen, text, pos, color=TEXT, font=None):
        screen.blit((font or self.font).render(text, True, color), pos)

    def _ptext(self, canvas, text, pos, color, right=False):
        img = self.pix.render(text, False, color)
        x = pos[0] - img.get_width() if right else pos[0]
        canvas.blit(img, (x, pos[1]))

    def draw(self, screen, rect, journal, world, list_w):
        x0, y0 = rect.x - 1, rect.y - 1
        reads = self.readings(journal)
        self._text(screen, "Brains", (x0 + 14, y0 + 12), GOLD, self.head)
        self._text(screen, f"{len(reads)} read at the lab   G: animals", (x0 + 14, y0 + 32), DIM, self.small)
        px, py, pw = x0 + list_w + 20, y0 + 16, rect.w - list_w - 40
        self._rows, self._buttons, self._tracks = [], [], []
        if not reads:
            hint = ("No brains read yet. Every plant has a tiny brain that decides where its effort goes: "
                    "growing up toward the light, roots, seeds, or hardening off for the cold. Take a sample "
                    "of any plant (E), even one you already know, and study it at the lab: the lab reads "
                    "the brain inside, and it shows up here. Plants of the same species from different "
                    "places will have evolved to think differently.")
            lh = self.font.get_linesize()
            for n, line in enumerate(_wrap(self.font, hint, pw)):
                self._text(screen, line, (px, py + 40 + n * lh), DIM)
            return
        self.selected = min(self.selected, len(reads) - 1)
        self._draw_list(screen, reads, world, x0, y0, rect.h, list_w)
        r = reads[self.selected]
        if self._shown is not r:
            self._shown = r
            if self.preset < 0:
                self.preset = -1
                self._apply_preset(r)
        sp = world.species_list[world.sp_index[r.key]] if r.key in world.sp_index else None
        name = sp.name if sp else r.key
        v = world.varieties.found.get(r.variety) if r.variety else None
        if v is not None and journal.knows_variety(r.variety):
            name = v.name
        self._text(screen, name, (px, py), TEXT, self.title)
        where = f"Sampled {r.date}, {r.biome.lower()}" + ("" if r.seed == world.seed else " (in an earlier world)")
        self._text(screen, where, (px, py + 34), DIM)
        key = "links: warm pushes up, cool pushes down"
        self._text(screen, key, (px + pw - self.small.size(key)[0], py + 40), FAINT, self.small)

        x = to_inputs(self.values)
        h, mine = decide(r.weights, x)
        _, base = decide(B.instinct(), x)
        net_top = py + 58
        self._draw_net(screen, r.weights, x, h, mine, px, net_top, pw, 250)

        # --- the situation: presets and sliders ---
        y = net_top + 264
        bx = px
        for p, label in [(-1, "Where it grew")] + [(i, n) for i, (n, _, _) in enumerate(PRESETS)]:
            w = self.small.size(label)[0] + 16
            b = pygame.Rect(bx, y, w, 20)
            on = p == self.preset
            pygame.draw.rect(screen, (60, 56, 40) if on else (30, 32, 40), b)
            pygame.draw.rect(screen, GOLD if on else FAINT, b, 1)
            self._text(screen, label, (b.x + 8, b.y + 4), GOLD if on else DIM, self.small)
            self._buttons.append((b, p))
            bx += w + 6
        left_w = 330
        y += 32
        sy = y
        for key, label, lo, hi in SLIDERS:
            val = self.values[key]
            self._text(screen, label, (px, y), DIM, self.small)
            track = pygame.Rect(px + 92, y + 5, 150, 4)
            pygame.draw.rect(screen, (50, 52, 60), track)
            pygame.draw.rect(screen, (150, 140, 100), (track.x, track.y, round(track.w * val), track.h))
            knob = pygame.Rect(0, 0, 6, 12)
            knob.center = (track.x + round(track.w * val), track.centery)
            pygame.draw.rect(screen, GOLD, knob)
            self._tracks.append((track, key))
            word = SEASONS[int(val * 4) % 4] if key == "year" else (lo if val < 0.34 else hi if val > 0.66 else "middling")
            self._text(screen, word, (track.right + 12, y), TEXT, self.small)
            y += 24

        # --- what it decides, beside its instinct and the old fixed rules ---
        cx, cw = px + left_w + 20, pw - left_w - 20
        y = sy
        self._text(screen, "Where its effort goes", (cx, y - 2), GOLD, self.small)
        lx = cx + 150
        for label, color in (("rules", RULES), ("instinct", INSTINCT), ("this plant", THIS)):
            pygame.draw.rect(screen, color, (lx, y + 3, 8, 6))
            self._text(screen, label, (lx + 12, y - 1), DIM, self.small)
            lx += self.small.size(label)[0] + 28
        y += 18
        bar_w = cw - 120
        for o, name in enumerate(B.OUTPUTS):
            self._text(screen, OUT_WORDS[name], (cx, y + 4), TEXT, self.small)
            for k, (share, color) in enumerate(((0.25, RULES), (float(base[o]), INSTINCT), (float(mine[o]), THIS))):
                pygame.draw.rect(screen, (40, 42, 50), (cx + 90, y + k * 6, bar_w, 4))
                pygame.draw.rect(screen, color, (cx + 90, y + k * 6, round(bar_w * share), 4))
            self._text(screen, f"{float(mine[o]):.0%}", (cx + 96 + bar_w, y + 4), THIS, self.small)
            y += 24

        # --- in words ---
        y = sy + len(SLIDERS) * 24 + 8
        lh = self.small.get_linesize()
        change = float(np.abs(r.weights - B.instinct()).mean())
        hears = sp is not None and bool(world.network.is_host[world.sp_index[sp.key]])
        lines = drift_words(r.weights, hears) + (
            [] if hears else ["It has no partner fungus here, so it never hears the network."]) + [f"Its weights have drifted {change:.2f} on average from the instinct "
                                          f"(the first plants vary by about {B.START * 0.8:.2f})."]
        for text in lines:
            for line in _wrap(self.small, text, pw):
                self._text(screen, line, (px, y), TEXT if text is not lines[-1] else DIM, self.small)
                y += lh

    def _draw_list(self, screen, reads, world, x0, y0, h, list_w):
        lines = []
        for i, r in enumerate(reads):
            sp = world.species_list[world.sp_index[r.key]] if r.key in world.sp_index else None
            lines.append((sp.name if sp else r.key, f"{r.biome}, {_short(r.date)}", i))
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

    def _draw_net(self, screen, w, x, h, out, px, py, pw, ph):
        cw, ch = pw // SCALE, ph // SCALE
        canvas = pygame.Surface((cw, ch))
        canvas.fill(BG)
        pygame.draw.rect(canvas, (70, 66, 52), canvas.get_rect(), 1)
        M = self.mod
        w1, b1, w2, b2 = (a[0] for a in M.unpack(w[None, :]))
        cols = (int(cw * 0.25), int(cw * 0.5), int(cw * 0.72))

        def rows(n):
            return [round(20 + i * (ch - 30) / (n - 1)) for i in range(n)]

        yi, yh, yo = rows(M.NI), rows(M.NH), rows(M.NO)
        # links, glowing by how much each one pushes right now
        push1 = x[:, None] * w1                       # input i -> hidden j
        push2 = h[:, None] * w2                       # hidden j -> output o
        top = max(float(np.abs(push1).max()), float(np.abs(push2).max()), 1e-6)
        for pushes, ya, yb, xa, xb in ((push1, yi, yh, cols[0], cols[1]), (push2, yh, yo, cols[1], cols[2])):
            order = np.argsort(np.abs(pushes), axis=None)          # strongest drawn last, on top
            for flat in order:
                a, b = divmod(int(flat), pushes.shape[1])
                p = float(pushes[a, b])
                k = min(1.0, abs(p) / top) ** 0.7
                if k < 0.06:
                    continue
                pygame.draw.line(canvas, mix(POS if p > 0 else NEG, 0.15 + 0.85 * k), (xa, ya[a]), (xb, yb[b]))
        # nodes
        for i, name in enumerate(self.in_short):
            val = float(x[i])
            pygame.draw.circle(canvas, mix(POS if val > 0 else NEG, 0.25 + 0.75 * abs(val)), (cols[0], yi[i]), 4)
            pygame.draw.circle(canvas, DIM, (cols[0], yi[i]), 4, 1)
            self._ptext(canvas, name, (cols[0] - 8, yi[i] - 5), TEXT, right=True)
        for j in range(M.NH):
            val = float(h[j])
            pygame.draw.circle(canvas, mix(POS if val > 0 else NEG, 0.2 + 0.8 * abs(val)), (cols[1], yh[j]), 4)
            pygame.draw.circle(canvas, DIM, (cols[1], yh[j]), 4, 1)
        for o, name in enumerate(M.OUTPUTS):
            share = float(out[o])
            r = 3 + round(4 * share)
            pygame.draw.circle(canvas, mix(THIS, 0.2 + 0.8 * min(1, share * 2)), (cols[2], yo[o]), r)
            pygame.draw.circle(canvas, DIM, (cols[2], yo[o]), r, 1)
            self._ptext(canvas, f"{name} {share:.0%}", (cols[2] + 10, yo[o] - 5), GOLD if share == out.max() else TEXT)
        for cx, label in zip(cols, ("senses", "hidden", self.out_title)):
            self._ptext(canvas, label, (cx - self.pix.size(label)[0] // 2, 3), FAINT)
        screen.blit(pygame.transform.scale(canvas, (cw * SCALE, ch * SCALE)), (px, py))


def _short(date):
    return date.replace("Year ", "Y").replace(" day ", " ")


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
