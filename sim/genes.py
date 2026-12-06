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
  hue     - flower (or berry) color, in degrees around the color wheel. Costs nothing and helps
            nothing, so it just wanders: neighbors share a color, far-off groups drift apart.

About one seed in a hundred is a "sport": one gene takes a big jump (a dwarf, a giant, a white
or pink-flowered one among the purple). Most sports don't last; a few find a place that suits
them and start a new line.

The genes are all small numbers kept in one array per plant (PlantStore.genes), so the daily
rules can use them for thousands of plants at once.
"""
import numpy as np

NAMES = ("temp", "water", "shade", "size", "seeds", "hue")
TEMP, WATER, SHADE, SIZE, SEEDS, HUE = range(6)
N = len(NAMES)
STEP = np.array([0.5, 0.025, 0.025, 0.04, 0.05, 5.0], np.float32)       # typical change per generation
LIMIT = np.array([8.0, 0.35, 0.35, 0.6, 0.8, 180.0], np.float32)       # how far from the wild type
START = 3.0                     # starting plants vary this many steps around the wild type
SPORT = 0.01                    # chance a seed is a "sport": one gene takes a big jump
SPORT_JUMP = np.array([3.0, 0.15, 0.15, 0.3, 0.3, 120.0], np.float32)
HUE_BIN = 20                    # degrees of hue drift per drawn color (keeps the art cache small)


def mutate(parents, rng):
    """Children's genes from their parents' (rows): a small random change in every gene."""
    child = parents + rng.normal(0.0, 1.0, parents.shape).astype(np.float32) * STEP
    sport = np.flatnonzero(rng.random(len(child)) < SPORT)
    if len(sport):                                 # now and then an odd one: much bigger, a new color...
        gene = rng.integers(0, N, len(sport))
        child[sport, gene] += rng.choice((-1.0, 1.0), len(sport)).astype(np.float32) * SPORT_JUMP[gene]
    child[:, :HUE] = np.clip(child[:, :HUE], -LIMIT[:HUE], LIMIT[:HUE])
    child[:, HUE] = (child[:, HUE] + 180.0) % 360.0 - 180.0
    return child


def wild(n, rng):
    """Genes for plants with no parent here (the starting plants, spores blowing in)."""
    g = rng.normal(0.0, 1.0, (n, N)).astype(np.float32) * STEP * START
    return np.clip(g, -LIMIT, LIMIT)


def hue_bin(g):
    return int(round(float(g[HUE]) / HUE_BIN)) % (360 // HUE_BIN)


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
        rows.append(("Color", "usual" if hb == 0 else "a little off" if hb in (1, 17) else "unusual"))
    return rows
