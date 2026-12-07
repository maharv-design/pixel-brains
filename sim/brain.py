"""Plant brains (PLAN.md 15): a tiny neural network in every plant.

Plants don't think, but they do make choices. Through hormones a real plant senses its light,
water, the day length and the cold, and shifts its effort: a seedling in shade stretches up
toward the light, a plant in dry ground puts more into roots, and as autumn days shorten a
perennial hardens off before the frosts come. Botanists call this plasticity. Here it's a
neural network, small enough to read:

    inputs (what it senses)           hidden (5)          outputs (where effort goes)
      light            ─┐                                  ┌─ grow     up toward light
      dryness           │                                  ├─ roots    (drought)
      frost (how close) ├──── weights ───── ● ● ● ● ● ─────┼─ seeds
      day length        │                                  └─ harden   (cold)
      days lengthening  │
      age               │
      network signal   ─┘   (a drought warning through its roots: sim/network.py)

The outputs go through softmax: four shares that add up to 1, so more of one means less of
the others (a plant has only so much to spend). Even shares (0.25 each) behave exactly like
the fixed rules in sim/world.py. Leaning one way makes that response stronger and the others
weaker, within bounds (MIN_EFFECT .. MAX_EFFECT), so a species still behaves like itself.

Two kinds of learning shape a brain:

  * Instinct (supervised learning). Real species already have these responses, refined over
    millions of years, so a species' wild-type brain starts out knowing them: it's trained once,
    by gradient descent (backpropagation, written out below), to copy textbook plant behavior
    (`teacher`). Every first plant is that instinct plus a little random variation.
  * Evolution (neuroevolution). The weights are genes (PlantStore.brain): a seed inherits its
    parent's weights with small random changes, and plants whose brains made good choices for
    their place leave more seeds. Nobody tells them what's good; the world does. So brains
    drift apart by region: how early to harden off in the mountains, how hard to root on dry
    slopes.

Everything works on many plants at once: `think(weights, inputs)` takes one row of weights and
one row of inputs per plant.
"""
import numpy as np

INPUTS = ("light", "dryness", "frost", "day length", "days lengthening", "age", "network signal")
OUTPUTS = ("grow", "roots", "seeds", "harden")
GROW, ROOTS, SEEDS, HARDEN = range(4)
WORDS = {"grow": "growing toward the light", "roots": "roots", "seeds": "seeds",
         "harden": "hardening off for the cold"}
NI, NH, NO = len(INPUTS), 5, len(OUTPUTS)
P = NI * NH + NH + NH * NO + NO          # weights per brain (64)
MIN_EFFECT, MAX_EFFECT = 0.4, 1.6        # how much weaker / stronger a response can get
THINK_EVERY = 4                          # days between a plant's rethinks
LIFE_COST = 0.5                          # days of life a day lost at full seed effort (gained at least)

STEP = 0.06                              # typical change of each weight per generation
START = 0.3                              # how much the first plants' brains vary around the instinct
LIMIT = 3.0                              # weights stay within +-LIMIT
SHAKE = 0.02                             # chance a seed's brain gets a bigger shake...
SHAKE_SIZE = 0.25                        # ...of this size (a "sport" of the mind)


def unpack(w):
    """The four weight arrays of many brains (rows of P numbers)."""
    n = len(w)
    a = NI * NH
    w1 = w[:, :a].reshape(n, NI, NH)
    b1 = w[:, a:a + NH]
    w2 = w[:, a + NH:a + NH + NH * NO].reshape(n, NH, NO)
    b2 = w[:, a + NH + NH * NO:]
    return w1, b1, w2, b2


def think(w, x):
    """Effort shares (n, 4) for n brains w (n, P) sensing x (n, NI)."""
    w1, b1, w2, b2 = unpack(w)
    h = np.tanh(np.einsum("ni,nih->nh", x, w1) + b1)
    o = np.einsum("nh,nho->no", h, w2) + b2
    o -= o.max(axis=1, keepdims=True)
    e = np.exp(o)
    return e / e.sum(axis=1, keepdims=True)


def effects(shares):
    """How much stronger (> 1) or weaker (< 1) each response is, from the effort shares."""
    return np.clip(shares * NO, MIN_EFFECT, MAX_EFFECT)


def senses(light, dryness, frost_margin, phase, age, mature, signal=None):
    """The inputs, each scaled to about -1 .. 1 (the signal 0 .. 1: 0 is silence).
      light         0 (deep shade) .. 1 (full sun)
      dryness       how much drier the ground is than it likes (species' 0..1 scale)
      frost_margin  degrees above the temperature that hurts it (0 = frost now)
      phase         time of year, 0 .. 1 (0 = start of spring)
      age, mature   days
      signal        the drought signal heard through the underground network, 0 .. 1"""
    a = 2 * np.pi * phase
    return np.stack([
        2 * light - 1,
        np.clip(dryness * 3, -1, 1),
        np.clip(1 - frost_margin / 5, -1, 1),
        np.full_like(light, np.sin(a)),                 # day length: long in summer
        np.full_like(light, np.cos(a)),                 # days getting longer (spring) or shorter
        np.clip(age / np.maximum(mature, 1), 0, 2) - 1,
        np.zeros_like(light) if signal is None else np.clip(signal, 0, 1),
    ], 1).astype(np.float32)


def mutate(w, rng):
    child = w + rng.normal(0.0, STEP, w.shape).astype(np.float32)
    shake = rng.random(len(w)) < SHAKE
    if shake.any():
        child[shake] += rng.normal(0.0, SHAKE_SIZE, (int(shake.sum()), w.shape[1])).astype(np.float32)
    return np.clip(child, -LIMIT, LIMIT)


def wild(n, rng):
    """Brains for plants with no parent here: the instinct, each a little different."""
    return np.clip(instinct() + rng.normal(0.0, START, (n, P)), -LIMIT, LIMIT).astype(np.float32)


# --- instinct: the textbook responses, learned by gradient descent ---

def teacher(x):
    """What a textbook says a plant does, as output scores (before softmax) for inputs x:
    seedlings in shade stretch for the light; dry ground means roots; frost coming, short and
    shortening days mean hardening off; long summer days mean flowering and seed, but only once
    it's old enough to make seed. The network signal: no textbook answer (whether trees warn each
    other is still argued about), so the instinct ignores it and evolution gets to decide."""
    light, dry, frost, day, lengthening, age, signal = x.T
    shade = (1 - light) / 2
    young = 1 / (1 + np.exp(age * 6))                   # 1 for a seedling, 0 once grown
    out = np.zeros((len(x), NO))
    out[:, GROW] = 1.6 * shade * (0.4 + 0.6 * young)
    out[:, ROOTS] = 1.6 * np.maximum(dry, 0)
    out[:, HARDEN] = 1.4 * np.maximum(frost, 0) + 0.9 * np.maximum(-day, 0) + 0.5 * np.maximum(-lengthening, 0)
    out[:, SEEDS] = (1 - young) * (0.3 + 1.4 * np.maximum(day, 0)) - 1.5 * young
    return out


def _softmax(o):
    e = np.exp(o - o.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def train(steps=1500, samples=4096, rate=0.03, seed=0):
    """Train one brain to copy the teacher: plain backpropagation with the Adam optimizer.
    Returns (weights as one row of P numbers, how far off it ends up: mean |share error|)."""
    rng = np.random.default_rng(seed)
    phase = rng.random(samples)
    x = np.stack([rng.uniform(-1, 1, samples), rng.uniform(-1, 1, samples), rng.uniform(-1, 1, samples),
                  np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase), rng.uniform(-1, 1, samples),
                  rng.random(samples) * (rng.random(samples) < 0.5)], 1)
    target = _softmax(teacher(x))
    params = [rng.normal(0, 0.5, (NI, NH)), np.zeros(NH), rng.normal(0, 0.5, (NH, NO)), np.zeros(NO)]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    for t in range(1, steps + 1):
        w1, b1, w2, b2 = params
        h = np.tanh(x @ w1 + b1)                         # forward
        p = _softmax(h @ w2 + b2)
        d_out = (p - target) / samples                   # cross-entropy + softmax: the gradient is p - target
        d_h = (d_out @ w2.T) * (1 - h ** 2)              # back through tanh
        grads = [x.T @ d_h, d_h.sum(0), h.T @ d_out, d_out.sum(0)]
        for i, g in enumerate(grads):                    # Adam: momentum, scaled per weight
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            params[i] -= rate * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
    w = np.concatenate([q.ravel() for q in params]).astype(np.float32)
    err = float(np.abs(think(np.tile(w, (samples, 1)), x.astype(np.float32)) - target).mean())
    return w, err


_instinct = None


def instinct():
    """The wild-type brain every species starts from (trained the first time it's needed)."""
    global _instinct
    if _instinct is None:
        _instinct, _ = train()
    return _instinct
