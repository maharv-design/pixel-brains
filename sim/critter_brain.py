"""Animal brains (PLAN.md 19): a small neural network that picks what an animal does next.

Same idea as the plant brains (sim/brain.py), one level up: a plant shifts its effort over
days, an animal chooses an activity every second or so.

    inputs (what it senses)                     hidden (6)        outputs (what to do)
      hunger           how empty it is          ─┐                  ┌─ forage   look for food
      danger           a threat close by          │                  ├─ rest     perch, roost, sit tight
      dark             night                      ├── ● ● ● ● ● ● ──┼─ flee     get away, into cover
      cold             how cold it is            │                  └─ flock    join others of its kind
      food             how much food is about    │
      cover            trees and bushes about    │
      company          others of its kind about  │
      alarm            alarm calls it heard     ─┘

The outputs go through softmax: four scores that add up to 1. Near you an animal does the
top one (sometimes the second: animals aren't machines); away from you the shares become how
it splits its day.

Like plants, a species starts from an instinct: a brain trained once by gradient descent to copy
a textbook animal (`teacher`), and every animal is that plus a little variation. Young inherit
their parent's weights with small random changes, so evolution tunes them: how jumpy, how
hungry before it braves danger, how much it heeds the alarm calls of other species. Until
predators arrive (19e) running from things costs food and gains nothing, so expect birds to
slowly get bolder; with hawks about, the jumpy ones should do better.
"""
import numpy as np

INPUTS = ("hunger", "danger", "dark", "cold", "food", "cover", "company", "alarm")
OUTPUTS = ("forage", "rest", "flee", "flock")
FORAGE, REST, FLEE, FLOCK = range(4)
NI, NH, NO = len(INPUTS), 6, len(OUTPUTS)
P = NI * NH + NH + NH * NO + NO          # weights per brain (82)

STEP = 0.05                              # typical change of each weight per generation
START = 0.25                             # how much the first animals vary around the instinct
LIMIT = 4.0


def unpack(w):
    n = len(w)
    a = NI * NH
    return (w[:, :a].reshape(n, NI, NH), w[:, a:a + NH],
            w[:, a + NH:a + NH + NH * NO].reshape(n, NH, NO), w[:, a + NH + NH * NO:])


def think(w, x):
    """Activity scores (n, 4), adding up to 1, for brains w (n, P) sensing x (n, NI)."""
    w1, b1, w2, b2 = unpack(w)
    h = np.tanh(np.einsum("ni,nih->nh", x, w1) + b1)
    o = np.einsum("nh,nho->no", h, w2) + b2
    o -= o.max(axis=1, keepdims=True)
    e = np.exp(o)
    return e / e.sum(axis=1, keepdims=True)


def teacher(x):
    """What a textbook bird does: eats when hungry and there's food, more boldly the hungrier
    it is; rests when full, at night and in the cold; flies off from danger and at alarm calls
    (unless starving); joins its own kind when there are some about, more so in the cold."""
    hunger, danger, dark, cold, food, cover, company, alarm = x.T
    threat = np.maximum(danger, alarm * 0.8)
    out = np.zeros((len(x), NO))
    out[:, FORAGE] = 2.4 * hunger + 1.2 * food - 3.0 * dark - 1.0
    out[:, REST] = 1.6 * (1 - hunger) + 3.0 * dark + 0.6 * cold + 0.4 * cover - 0.8
    out[:, FLEE] = 6.0 * threat - 1.5 * hunger - 2.0
    out[:, FLOCK] = 1.6 * company * (0.3 + cold) - 1.2 - 2.0 * dark
    return out


def _softmax(o):
    e = np.exp(o - o.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def train(steps=1500, samples=4096, rate=0.03, seed=1):
    """One brain copying the teacher: backpropagation with Adam (as in sim/brain.py)."""
    rng = np.random.default_rng(seed)
    x = rng.random((samples, NI))
    x[:, 1] *= rng.random(samples) < 0.4               # most of the time, no danger...
    x[:, 7] *= rng.random(samples) < 0.3               # ...and no alarm calls
    x[:, 2] = rng.random(samples) < 0.35               # night or day
    target = _softmax(teacher(x))
    params = [rng.normal(0, 0.5, (NI, NH)), np.zeros(NH), rng.normal(0, 0.5, (NH, NO)), np.zeros(NO)]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    for t in range(1, steps + 1):
        w1, b1, w2, b2 = params
        h = np.tanh(x @ w1 + b1)
        p = _softmax(h @ w2 + b2)
        d_out = (p - target) / samples
        d_h = (d_out @ w2.T) * (1 - h ** 2)
        grads = [x.T @ d_h, d_h.sum(0), h.T @ d_out, d_out.sum(0)]
        for i, g in enumerate(grads):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            params[i] -= rate * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
    w = np.concatenate([q.ravel() for q in params]).astype(np.float32)
    err = float(np.abs(think(np.tile(w, (samples, 1)), x.astype(np.float32)) - target).mean())
    return w, err


_instinct = None


def instinct():
    global _instinct
    if _instinct is None:
        _instinct, _ = train()
    return _instinct


def wild(n, rng):
    return np.clip(instinct() + rng.normal(0.0, START, (n, P)), -LIMIT, LIMIT).astype(np.float32)


def mutate(w, rng):
    return np.clip(w + rng.normal(0.0, STEP, w.shape), -LIMIT, LIMIT).astype(np.float32)


# --- reading a brain from what you watched it do (PLAN.md 19f) ---
#
# An animal can't be sampled like a plant, so its brain is worked out from its choices: every
# time an animal you're watching picks what to do next, your notes say what it chose and how
# things were (how hungry it looked, how close you were, dark or light, an alarm call...).
# The lab starts from its species' instinct and nudges the weights until the brain would have
# made those choices (gradient descent on how surprised it is by each choice, the same as
# training the instinct). A pull back toward the instinct keeps a handful of choices from
# being read too much into; with more watching the choices win out, and the fitted brain
# comes closer to the real one.

PULL = 60.0                             # how hard the instinct holds: the more, the more choices it takes to move away


def fit(xs, ys, prior=None, steps=400, rate=0.03):
    """A brain fitted to choices ys (n,) made in situations xs (n, NI). Returns the weights."""
    prior = instinct() if prior is None else prior
    xs = np.asarray(xs, np.float64)
    ys = np.asarray(ys, np.int64)
    n = len(ys)
    w = prior.astype(np.float64).copy()
    if not n:
        return w.astype(np.float32)
    onehot = np.eye(NO)[ys]
    pull = PULL / (n * P) * 40           # (per weight: the instinct matters less as choices pile up)
    m, v = np.zeros_like(w), np.zeros_like(w)
    a = NI * NH
    for t in range(1, steps + 1):
        w1 = w[:a].reshape(NI, NH)
        b1 = w[a:a + NH]
        w2 = w[a + NH:a + NH + NH * NO].reshape(NH, NO)
        b2 = w[a + NH + NH * NO:]
        h = np.tanh(xs @ w1 + b1)
        p = _softmax(h @ w2 + b2)
        d_out = (p - onehot) / n
        d_h = (d_out @ w2.T) * (1 - h ** 2)
        g = np.concatenate([(xs.T @ d_h).ravel(), d_h.sum(0), (h.T @ d_out).ravel(), d_out.sum(0)])
        g += 2 * pull * (w - prior)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        w -= rate * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return np.clip(w, -LIMIT, LIMIT).astype(np.float32)


def agrees(w, xs, ys):
    """How often brain w's first choice is what the animal really did (0..1)."""
    if not len(ys):
        return 0.0
    shares = think(np.tile(w, (len(ys), 1)), np.asarray(xs, np.float32))
    return float((shares.argmax(1) == np.asarray(ys)).mean())


def probe(n=2000, seed=7):
    """A spread of everyday situations, to compare two brains on."""
    rng = np.random.default_rng(seed)
    x = rng.random((n, NI))
    x[:, 1] *= rng.random(n) < 0.4
    x[:, 7] *= rng.random(n) < 0.3
    x[:, 2] = rng.random(n) < 0.35
    return x.astype(np.float32)


def distance(a, b, xs=None):
    """How differently two brains choose: the average gap in their activity shares (0..1)."""
    xs = probe() if xs is None else xs
    return float(np.abs(think(np.tile(a, (len(xs), 1)), xs) - think(np.tile(b, (len(xs), 1)), xs)).sum(1).mean() / 2)
