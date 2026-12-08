"""The field-guide brain (PLAN.md 18): a classifier you train yourself, like a plant-ID app.

The lab tells you for certain what a sample is. Out in the field you don't carry a lab, so
your field guide names plants for you: it looks at a plant (only what's visible: its picture
in this season, and the ground it grows on) and guesses the species, with how sure it is.

It learns only from you. Every plant sample you study at the lab becomes one example: what
the plant looked like when you took it, and what the lab says it is (a label). That's
supervised learning, the same idea as real plant-ID apps (people's confirmed photos train the
model that suggests names for the next photo).

Two guides, both written out here in numpy:

  * Matching (nearest neighbors): finds the few studied samples that looked most like this
    plant and lets them vote. Works from your very first sample; needs no training.
  * Small network: a neural network (inputs -> 24 hidden -> one output per species, softmax),
    trained by gradient descent on your samples. Needs more samples before it beats matching,
    but then it generalizes better (it learns which features matter instead of weighing them
    all the same).

It's told one thing for free: what kind of plant it's looking at (a fern, a conifer, a grass),
since anyone can see that. It only chooses among the species of that kind you've studied.

And the honest parts, which are the lessons:
  * It can only name species you've studied: it has never seen the others. If a plant doesn't
    look like anything in its examples (too far from all of them) it says so: "unknown".
  * It's only as good as its examples. A species you've sampled once in summer can fool it in
    autumn, as a seedling, or as a new variety that has drifted away from the plants you
    studied (distribution shift).
  * Its scores are checked honestly: each sample is hidden from it in turn and it has to guess
    that one (cross-validation), so it isn't graded on answers it memorized.
"""
import numpy as np

# What it sees (render/looks.py measures these from the plant's picture and its spot), and how
# big a difference in each counts as "clearly different" (the distance scale).
FEATURES = (
    ("height", 8.0),       # pixels above the ground
    ("width", 6.0),
    ("fullness", 0.15),    # how much of its outline is filled in
    ("red", 25.0), ("green", 25.0), ("blue", 25.0),             # its overall color
    ("top red", 30.0), ("top green", 30.0), ("top blue", 30.0),  # the color of its top third
    ("colorful", 0.12),    # share of pixels that aren't leaf-green or bark (flowers, berries, autumn)
    ("flower red", 35.0), ("flower green", 35.0), ("flower blue", 35.0),  # the color of those pixels
    ("pale", 0.12),        # share of nearly white pixels
    ("wet ground", 0.2),
    ("shade", 0.25),
    ("warmth", 4.0),       # the spot's average temperature, °C
    ("in water", 0.5),
)
NAMES = tuple(n for n, _ in FEATURES)
SCALE = np.array([s for _, s in FEATURES], np.float32)
D = len(FEATURES)
# Features shown together on the journal page.
GROUPS = (("Size", ("height", "width")), ("Shape", ("fullness",)), ("Color", ("red", "green", "blue")),
          ("Top color", ("top red", "top green", "top blue")), ("Flowers & bright colors", ("colorful", "flower red", "flower green", "flower blue")),
          ("White", ("pale",)), ("Wet ground", ("wet ground", "in water")), ("Shade", ("shade",)),
          ("Warmth", ("warmth",)))

KEPT = 800              # examples kept (the oldest go first)
K = 3                   # matching: how many nearest samples vote
# How bold it is (you choose, on the journal page): it trusts a guess less the farther the
# plant is from every sample you've studied (by this distance scale: the average scaled
# difference per feature). Bold names more plants, and more never-seen species wrongly;
# cautious hedges more, even on plants it knows. That's the precision / recall trade-off.
BOLDNESS = {"cautious": 0.15, "balanced": 0.22, "bold": 0.3}
BOLD_ORDER = ("cautious", "balanced", "bold")
UNSURE = 0.5            # below this confidence it hedges ("Spruce?")
NO_IDEA = 0.2           # below this it says it doesn't recognize the plant at all
NET_AFTER = 30          # samples before the lab can train the small network
NET_MIN_SPECIES = 3
HIDDEN = 24
EPOCHS = 300
LEARN = 0.03
DECAY = 1e-3            # weight decay: keeps the network from memorizing
FOLDS = 5
# The animal guide (PLAN.md 19b) learns from your watched animals instead: what you could see
# of it (render/looks.py animal_look): size, colors, where it was and when.
ANIMAL_FEATURES = (
    ("size", 1.5),         # body length, art pixels
    ("back red", 30.0), ("back green", 30.0), ("back blue", 30.0),
    ("belly red", 30.0), ("belly green", 30.0), ("belly blue", 30.0),
    ("head red", 30.0), ("head green", 30.0), ("head blue", 30.0),   # mammals: the tail
    ("up high", 0.5),      # in a tree, or clinging to a trunk
    ("on water", 0.5),
    ("in the air", 0.5),
    ("dark", 0.4),         # how dark it was
    ("shade", 0.3),        # under trees, or out in the open
    ("wet ground", 0.3),
)
ANIMAL_GROUPS = (("Size", ("size",)), ("Back color", ("back red", "back green", "back blue")),
                 ("Belly color", ("belly red", "belly green", "belly blue")),
                 ("Head or tail color", ("head red", "head green", "head blue")),
                 ("Up high, on water, flying", ("up high", "on water", "in the air")), ("Time of day", ("dark",)),
                 ("Place", ("shade", "wet ground")))
KINDS = ("match", "net")
KIND_NAMES = {"match": "Matching", "net": "Small network"}


class Net:
    """inputs -> tanh hidden layer -> softmax over species. Trained with Adam (gradient descent
    with momentum), backpropagation written out by hand."""

    def __init__(self, n_in, n_out, rng):
        self.w1 = (rng.normal(0, 1, (n_in, HIDDEN)) / np.sqrt(n_in)).astype(np.float32)
        self.b1 = np.zeros(HIDDEN, np.float32)
        self.w2 = (rng.normal(0, 1, (HIDDEN, n_out)) / np.sqrt(HIDDEN)).astype(np.float32)
        self.b2 = np.zeros(n_out, np.float32)
        self.mean = np.zeros(n_in, np.float32)
        self.loss = []

    def params(self):
        return [self.w1, self.b1, self.w2, self.b2]

    def forward(self, z):
        h = np.tanh((z - self.mean) @ self.w1 + self.b1)
        logits = h @ self.w2 + self.b2
        logits -= logits.max(1, keepdims=True)
        p = np.exp(logits)
        return h, p / p.sum(1, keepdims=True)

    def train(self, z, y, epochs=EPOCHS):
        self.mean = z.mean(0)
        onehot = np.eye(self.b2.size, dtype=np.float32)[y]
        params = self.params()
        m = [np.zeros_like(q) for q in params]
        v = [np.zeros_like(q) for q in params]
        x = z - self.mean
        for t in range(1, epochs + 1):
            h, p = self.forward(z)
            if t % 10 == 0 or t == 1:
                self.loss.append(float(-np.log(p[np.arange(len(y)), y] + 1e-9).mean()))
            d2 = (p - onehot) / len(y)                    # softmax + cross-entropy gradient
            dh = (d2 @ self.w2.T) * (1 - h * h)           # back through tanh
            grads = [x.T @ dh + DECAY * self.w1, dh.sum(0), h.T @ d2 + DECAY * self.w2, d2.sum(0)]
            for i, (q, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                q -= LEARN * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)

    def predict(self, z):
        return self.forward(z)[1]


def _match_probs(zq, zx, y, n_cls, skip_self=False, same=None):
    """Matching: each query's K nearest examples vote, closer ones louder. same[i, j]: may
    query i be matched with example j (the same kind of plant). Returns (probs, distance to the
    nearest example)."""
    d = np.sqrt(((zq[:, None, :] - zx[None, :, :]) ** 2).mean(2))
    if same is not None:
        d[~same] = np.inf
    if skip_self:
        np.fill_diagonal(d, np.inf)
    k = max(1, min(K, zx.shape[0] - (1 if skip_self else 0)))
    near = np.argsort(d, 1)[:, :k]
    dn = np.take_along_axis(d, near, 1)
    w = np.where(np.isfinite(dn), 1 / (dn + 0.15), 0.0)
    p = np.zeros((len(zq), n_cls), np.float32)
    for j in range(k):
        np.add.at(p, (np.arange(len(zq)), y[near[:, j]]), w[:, j])
    p /= np.maximum(p.sum(1, keepdims=True), 1e-9)
    return p, dn[:, 0]


class Guide:
    def __init__(self, features=FEATURES, groups=GROUPS):
        self.features, self.groups = features, groups   # what it sees (plants, or animals)
        self.x = np.zeros((0, len(features)), np.float32)   # what each studied sample looked like
        self.keys = []                             # what the lab said it was
        self.forms = []                            # what kind of plant it was (anyone can see that)
        self.kind = "match"                        # which guide you carry
        self.boldness = "balanced"
        self.net = None
        self.version = 0                           # bumps whenever it learns (for caches)
        self.report = {}                           # kind -> scores (see _score)
        self.bold_report = {}                      # boldness -> {"named", "fooled"} (see _bold_score)
        self.species = []                          # the species it knows, in output order

    def __setstate__(self, state):
        """(Guides saved before the animal guide existed are plant guides.)"""
        self.features, self.groups = FEATURES, GROUPS
        self.__dict__.update(state)

    @property
    def d(self):
        return len(self.features)

    @property
    def names(self):
        return tuple(n for n, _ in self.features)

    def _z(self, x):
        return np.asarray(x, np.float32) / np.array([s for _, s in self.features], np.float32)

    # --- learning ---

    def add(self, look, key, form):
        if look is None:
            return
        self.x = np.vstack([self.x, np.asarray(look, np.float32)[None]])[-KEPT:]
        self.keys = (self.keys + [key])[-KEPT:]
        self.forms = (self.forms + [form])[-KEPT:]

    @property
    def n(self):
        return len(self.keys)

    def net_ready(self):
        return self.n >= NET_AFTER and len(set(self.keys)) >= NET_MIN_SPECIES

    def fit(self):
        """Relearn from all the examples (after a trip to the lab), and grade both guides."""
        self.version += 1
        self.species = sorted(set(self.keys))
        form_of = dict(zip(self.keys, self.forms))
        self.class_form = [form_of[k] for k in self.species]
        self.report = {}
        if not self.n:
            return
        z, y = self._data()
        self.net = None
        if self.net_ready():
            self.net = Net(self.d, len(self.species), np.random.default_rng(self.n))
            self.net.train(z, y)
        elif self.kind == "net":
            self.kind = "match"
        for kind in KINDS:
            if kind == "match" or self.net is not None:
                self.report[kind] = self._score(kind, z, y)
        self.bold_report = self._bold_score(z, y)

    def _bold_score(self, z, y):
        """For each boldness, measured on your own samples (with matching):
        named: share of samples it names right and confidently (each hidden from it in turn);
        fooled: share it confidently names as something else when their whole species is hidden
        from it (as if you'd never studied that species)."""
        same, _ = self._same(self.forms)
        sp = np.array(self.keys)
        C = len(self.species)
        own = same & ~np.eye(len(y), dtype=bool)
        new = same & (sp[:, None] != sp[None, :])
        p_own, d_own = _match_probs(z, z, y, C, same=own)
        p_new, d_new = _match_probs(z, z, y, C, same=new)
        out = {}
        for b in BOLD_ORDER:
            tau = BOLDNESS[b]
            c_own = p_own.max(1) * np.exp(-0.5 * (np.minimum(d_own, 99) / tau) ** 2)
            c_new = p_new.max(1) * np.exp(-0.5 * (np.minimum(d_new, 99) / tau) ** 2)
            out[b] = {"named": float(((c_own >= UNSURE) & (p_own.argmax(1) == y)).mean()),
                      "fooled": float((c_new >= UNSURE).mean())}
        return out

    def _data(self):
        index = {k: i for i, k in enumerate(self.species)}
        return self._z(self.x), np.array([index[k] for k in self.keys], np.int64)

    def _same(self, forms):
        """[query, example] same kind of plant, and [query, species] allowed."""
        f = np.array(forms)
        return f[:, None] == np.array(self.forms)[None], f[:, None] == np.array(self.class_form)[None]

    @staticmethod
    def _masked(p, allowed):
        p = p * allowed
        return p / np.maximum(p.sum(1, keepdims=True), 1e-9)

    def _cross_predict(self, kind, z, y):
        """Each example guessed by a guide that never saw it."""
        C = len(self.species)
        same, allowed = self._same(self.forms)
        if kind == "match":
            if len(z) < 2:
                return np.full(len(z), -1)
            p = _match_probs(z, z, y, C, skip_self=True, same=same)[0]
            return np.where(p.max(1) > 0, p.argmax(1), -1)
        guess = np.empty(len(z), np.int64)
        fold = np.arange(len(z)) % FOLDS
        for f in range(FOLDS):
            test, train = fold == f, fold != f
            net = Net(self.d, C, np.random.default_rng(f))
            net.train(z[train], y[train], EPOCHS // 2)
            guess[test] = self._masked(net.predict(z[test]), allowed[test]).argmax(1)
        return guess

    def _score(self, kind, z, y):
        """Cross-validated: how often it's right, what it mixes up, which species it's worst at,
        and what it relies on (how much worse it does when one kind of feature is scrambled)."""
        guess = self._cross_predict(kind, z, y)
        right = guess == y
        mixups = {}
        for a, b in zip(y[~right], guess[~right]):
            if b >= 0:
                pair = (self.species[a], self.species[b])
                mixups[pair] = mixups.get(pair, 0) + 1
        per = {}
        for i, key in enumerate(self.species):
            sel = y == i
            per[key] = (int(right[sel].sum()), int(sel.sum()))
        rely = {}
        rng = np.random.default_rng(7)
        base = self._fit_accuracy(kind, z, y, z)
        for label, names in self.groups:
            cols = [self.names.index(n) for n in names]
            zs = z.copy()
            zs[:, cols] = zs[rng.permutation(len(z))][:, cols]
            rely[label] = max(0.0, base - self._fit_accuracy(kind, z, y, zs))
        return {"accuracy": float(right.mean()) if len(y) else 0.0, "n": len(y),
                "mixups": sorted(mixups.items(), key=lambda kv: -kv[1]), "per": per, "rely": rely}

    def _fit_accuracy(self, kind, z, y, zq):
        same, allowed = self._same(self.forms)
        if kind == "match":
            if len(z) < 2:
                return 1.0
            p = _match_probs(zq, z, y, len(self.species), skip_self=True, same=same)[0]
            return float((p.argmax(1) == y).mean())
        return float((self._masked(self.net.predict(zq), allowed).argmax(1) == y).mean())

    # --- in the field ---

    def guess(self, look, form):
        """(species key or None, confidence 0..1, [(key, share)] top three) for a plant of this
        form. None means it doesn't recognize it: nothing you've studied looks like it."""
        if look is None or form not in self.forms:
            return None, 0.0, []
        if self.species != sorted(set(self.keys)):
            self.fit()
        zq = self._z(look)[None]
        z, y = self._data()
        same, allowed = self._same([form])
        p, nearest = _match_probs(zq, z, y, len(self.species), same=same)
        if self.kind == "net" and self.net is not None:
            p = self._masked(self.net.predict(zq), allowed)
        p = p[0]
        top = np.argsort(-p)[:3]
        tops = [(self.species[i], float(p[i])) for i in top if p[i] > 0.02]
        familiar = float(np.exp(-0.5 * (nearest[0] / BOLDNESS[self.boldness]) ** 2))
        conf = float(p[top[0]]) * familiar
        if conf < NO_IDEA:
            return None, conf, tops
        return self.species[top[0]], conf, tops

    def projection(self):
        """Every example squashed to 2D (principal components), for the journal's picture of
        what the guide sees: (points (n, 2), keys)."""
        if self.n < 3:
            return np.zeros((self.n, 2), np.float32), list(self.keys)
        z = self._z(self.x)
        z = (z - z.mean(0)) / (z.std(0) + 0.3)            # so no one measurement swamps the rest
        _, _, vt = np.linalg.svd(z, full_matrices=False)
        return z @ vt[:2].T, list(self.keys)
