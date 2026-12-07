"""Genes: what makes one plant a little different from another of its kind (PLAN.md 12).

Every plant carries a few genes, each an offset from its species' usual value (0 = the wild
type you'd find in a field guide). A seed gets its parent's genes with small random changes,
so over generations the genes drift, and the world sorts out which drifts pay:

  temp    - favorite temperature, in °C. Lower = hardier: sprouts in colder places and shrugs
            off frosts; higher = likes it warmer. Cold valleys and peaks pull it down.
  water   - how wet it likes the ground (on the species' 0..1 scale). Lower = drought-hardy.
  shade   - how much shade it can stand (0..1 scale). Higher = sprouts and lives under trees.
  size    - how big it grows (log scale: +0.2 = about 22% bigger). Big plants stand above the
            shade but put less into seeds.
  seeds   - how many seeds it sets (log scale). More seeds, but a shorter life.
  hue     - flower (or berry) color, a few degrees around the color wheel: a little pinker or
            deeper. Costs nothing and helps nothing, so it just wanders.
  pale    - 0 or 1: a white-flowered (or pale-berried) form. Only ever appears as a sport, like
            the rare white fireweed or white lupine you can find in real meadows.

Everything stays within what real plants of one species do (a few degrees of hardiness, a
third taller or shorter), so what you learn about a species stays true of the real one.

About one seed in a hundred is a "sport": one gene takes a big jump (much hardier, a dwarf, a
white-flowered one). Most sports don't last; a few find a place that suits them and start a
new line.

The genes are all small numbers kept in one array per plant (PlantStore.genes), so the daily
rules can use them for thousands of plants at once. After the trait genes (the first N columns)
come the weights of the plant's brain (sim/brain.py, BRAIN columns): inherited and mutated the
same way, so brains evolve too.
"""
import numpy as np

from sim import brain

NAMES = ("temp", "water", "shade", "size", "seeds", "hue", "pale")
TEMP, WATER, SHADE, SIZE, SEEDS, HUE, PALE = range(7)
N = len(NAMES)
BRAIN = slice(N, N + brain.P)    # the brain's weights
TOTAL = N + brain.P              # columns per plant
STEP = np.array([0.2, 0.01, 0.01, 0.015, 0.02, 1.5, 0.0], np.float32)    # typical change per generation
LIMIT = np.array([4.0, 0.2, 0.2, 0.35, 0.4, 30.0, 1.0], np.float32)     # how far from the wild type
LOW = -LIMIT.copy()
LOW[PALE] = 0.0
START = 2.5                     # starting plants vary this many steps around the wild type
SPORT = 0.01                    # chance a seed is a "sport": one gene takes a big jump
SPORT_JUMP = np.array([1.5, 0.08, 0.08, 0.15, 0.15, 15.0, 1.0], np.float32)
HUE_BIN = 10                    # degrees of hue drift per drawn color (keeps the art cache small)
WHITE = 100                     # the drawn color code of a white-flowered form


def mutate_traits(traits, rng):
    """Children's trait genes (the first N columns) from their parents': a small random change
    in every gene."""
    child = traits + rng.normal(0.0, 1.0, traits.shape).astype(np.float32) * STEP
    sport = np.flatnonzero(rng.random(len(child)) < SPORT)
    if len(sport):                                 # now and then an odd one: much bigger, a new color...
        gene = rng.integers(0, N, len(sport))
        child[sport, gene] += rng.choice((-1.0, 1.0), len(sport)).astype(np.float32) * SPORT_JUMP[gene]
    return np.clip(child, LOW, LIMIT)


def mutate(parents, rng):
    """Children's whole genes (traits and brain) from their parents' (rows)."""
    return np.concatenate([mutate_traits(parents[:, :N], rng), brain.mutate(parents[:, BRAIN], rng)], 1)


def wild_traits(n, rng):
    g = rng.normal(0.0, 1.0, (n, N)).astype(np.float32) * STEP * START
    return np.clip(g, LOW, LIMIT)


def wild(n, rng):
    """Genes for plants with no parent here (the starting plants, spores blowing in)."""
    return np.concatenate([wild_traits(n, rng), brain.wild(n, rng)], 1)


def hue_bin(g):
    """The drawn flower color: WHITE for a white form, else steps of HUE_BIN degrees (0 = usual)."""
    if g[PALE] >= 0.5:
        return WHITE
    return int(round(float(g[HUE]) / HUE_BIN))


def flower(color, code):
    """A flower color as drawn for a color code from hue_bin."""
    if code == WHITE:
        return tuple(round(c * 0.2 + 236 * 0.8) for c in color)     # white, with a hint of the usual
    return rotate_hue(color, code * HUE_BIN)


def rotate_hue(color, degrees):
    """A color turned around the color wheel (keeping its lightness and saturation)."""
    import colorsys
    r, g, b = (c / 255 for c in color)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    r, g, b = colorsys.hls_to_rgb((h + degrees / 360) % 1.0, l, s)
    return (round(r * 255), round(g * 255), round(b * 255))


def describe(g, sp):
    """[(label, text)] for the inspector: how this plant differs from the wild type."""
    rows = []
    t = float(g[TEMP])
    rows.append(("Cold", "as hardy as most" if abs(t) < 0.75 else
                 f"hardier ({-t:.1f} \N{DEGREE SIGN}C)" if t < 0 else f"less hardy (+{t:.1f} \N{DEGREE SIGN}C)"))
    w = float(g[WATER])
    rows.append(("Water", "usual" if abs(w) < 0.04 else "takes drought better" if w < 0 else "wants it wetter"))
    s = float(g[SHADE])
    rows.append(("Shade", "usual" if abs(s) < 0.04 else "takes more shade" if s > 0 else "wants more sun"))
    z = float(np.exp(g[SIZE]))
    rows.append(("Size", "usual" if abs(z - 1) < 0.05 else f"{100 * (z - 1):+.0f}%"))
    e = float(np.exp(g[SEEDS]))
    rows.append(("Seeds", "usual" if abs(e - 1) < 0.05 else f"{100 * (e - 1):+.0f}%"))
    if sp.flower_color:
        hb = hue_bin(g)
        rows.append(("Color", "white form" if hb == WHITE else "usual" if hb == 0 else
                     "a slightly different shade"))
    return rows
