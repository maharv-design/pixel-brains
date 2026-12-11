"""Make simple placeholder sounds for every file named in data/sounds.toml, so the sound
system can be heard before real recordings exist. They are built from noise and tones with
numpy: soft and plain on purpose. Replace any of them with a real recording of the same name.

    .venv\\Scripts\\python.exe tools\\make_placeholder_sounds.py          only files that are missing
    .venv\\Scripts\\python.exe tools\\make_placeholder_sounds.py --all    remake every placeholder

Files that aren't placeholders (anything not made here) are never touched.
"""
import os
import sys
import wave

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "assets", "sounds")
RATE = 22050
MADE_HERE = os.path.join(OUT, "placeholders.txt")     # the files this tool made (safe to remake)


def n_of(seconds):
    return int(seconds * RATE)


def noise(seconds, lo, hi, rng, tilt=0.0):
    """Noise with only frequencies lo..hi Hz (tilt < 0: darker). Made in the frequency domain,
    so it repeats seamlessly: good for loops."""
    n = n_of(seconds)
    spec = rng.normal(size=n // 2 + 1) + 1j * rng.normal(size=n // 2 + 1)
    f = np.fft.rfftfreq(n, 1 / RATE)
    keep = (f >= lo) & (f <= hi)
    spec *= keep * np.where(f > 0, (np.maximum(f, 1) / 1000.0) ** tilt, 0)
    x = np.fft.irfft(spec, n)
    return x / (np.abs(x).max() + 1e-9)


def env(n, attack, decay):
    """A quick rise and an exponential fall (seconds)."""
    t = np.arange(n) / RATE
    return np.minimum(1, t / max(attack, 1e-4)) * np.exp(-t / max(decay, 1e-4))


def tone(freq, seconds, decay, harmonics=(1.0,), detune=0.0):
    t = np.arange(n_of(seconds)) / RATE
    x = sum(a * np.sin(2 * np.pi * freq * (k + 1) * (1 + detune * k) * t) for k, a in enumerate(harmonics))
    return x * env(len(t), 0.004, decay)


def bell(freq, seconds=1.6, decay=0.5):
    return tone(freq, seconds, decay, (1.0, 0.0, 0.35, 0.0, 0.12), detune=0.002)


def place(out, x, at):
    """Add x into out starting at sample `at`, wrapping around the end (for loops)."""
    idx = (np.arange(len(x)) + at) % len(out)
    np.add.at(out, idx, x)


def burst(seconds, lo, hi, attack, decay, rng, tilt=0.0):
    x = noise(seconds, lo, hi, rng, tilt)
    return x * env(len(x), attack, decay)


def fade_ends(x, seconds=0.01):
    n = min(len(x) // 2, n_of(seconds))
    x[:n] *= np.linspace(0, 1, n)
    x[-n:] *= np.linspace(1, 0, n)
    return x


# --- the sounds ---

def step(kind, rng):
    if kind == "grass":
        return burst(0.18, 300, 4000, 0.005, 0.05, rng, -0.5)
    if kind == "leaves":
        x = burst(0.25, 600, 7000, 0.008, 0.07, rng)
        return x + 0.4 * burst(0.25, 2000, 9000, 0.03, 0.03, rng) * (rng.random(n_of(0.25)) < 0.05)
    if kind == "trail":
        return burst(0.15, 150, 2500, 0.003, 0.035, rng, -1.0)
    if kind == "sand":
        return burst(0.2, 1500, 8000, 0.01, 0.06, rng, 0.5) * 0.7
    if kind == "snow":
        x = burst(0.3, 400, 3000, 0.02, 0.09, rng)
        return x * (0.6 + 0.4 * (rng.random(len(x)) < 0.3))                  # crunchy
    if kind == "water":
        x = burst(0.35, 200, 2500, 0.01, 0.12, rng)
        t = np.arange(len(x)) / RATE
        return x + 0.3 * np.sin(2 * np.pi * (500 - 600 * t) * t) * env(len(x), 0.01, 0.08)
    if kind == "stone":
        return tone(rng.uniform(700, 900), 0.12, 0.025, (1, 0.5, 0.3)) + 0.3 * burst(0.12, 1000, 5000, 0.001, 0.01, rng)


def sample_snip(rng):
    x = burst(0.35, 800, 7000, 0.02, 0.1, rng)                               # rustle
    snip = burst(0.05, 2000, 9000, 0.001, 0.008, rng)
    place(x, snip * 0.8, n_of(0.18))
    return x


def water_sample(rng):
    t = np.arange(n_of(0.5)) / RATE
    x = np.zeros(len(t))
    for i, f in enumerate((380, 520, 650)):
        place(x, 0.5 * np.sin(2 * np.pi * (f + 900 * t[:n_of(0.12)]) * t[:n_of(0.12)]) * env(n_of(0.12), 0.003, 0.04),
              n_of(0.05 + 0.12 * i))
    return x + 0.25 * burst(0.5, 300, 3000, 0.05, 0.2, rng)


def clacks(n, rng, freq=(600, 1000), gap=0.22):
    x = np.zeros(n_of(gap * n + 0.4))
    for i in range(n):
        c = tone(rng.uniform(*freq), 0.2, 0.03, (1, 0.6, 0.3)) + 0.4 * burst(0.2, 800, 5000, 0.001, 0.015, rng)
        place(x, c * rng.uniform(0.6, 1), n_of(i * gap + rng.uniform(0, 0.05)))
    return x


def thunks(rng):
    x = np.zeros(n_of(1.2))
    for i in range(3):
        c = tone(rng.uniform(110, 160), 0.4, 0.08, (1, 0.5, 0.25)) + 0.5 * burst(0.4, 100, 1500, 0.002, 0.06, rng)
        place(x, c, n_of(i * 0.32))
    return x


def dig(rng):
    x = np.zeros(n_of(0.9))
    for i in range(2):
        place(x, burst(0.35, 200, 3000, 0.01, 0.08, rng, -0.5), n_of(i * 0.35))
    return x


def tick(rng, f=1400):
    return tone(f, 0.08, 0.012, (1, 0.3)) * 0.8


def nothing(rng):
    return tone(220, 0.25, 0.06, (1, 0.2)) * 0.6


def study(rng):
    x = clacks(2, rng, (1800, 2200), 0.12) * 0.5
    place(x, bell(880, 1.0, 0.25) * 0.4, n_of(0.3))
    return x


def chord(freqs, gap=0.13, rng=None):
    x = np.zeros(n_of(gap * len(freqs) + 1.8))
    for i, f in enumerate(freqs):
        place(x, bell(f), n_of(i * gap))
    return x


def book(rng, opening):
    x = burst(0.4, 300, 5000, 0.04 if opening else 0.005, 0.1, rng, -0.3)
    if not opening:
        place(x, tone(120, 0.2, 0.04, (1, 0.4)) * 0.6, 0)
    return x


def page(rng):
    n = n_of(0.35)
    x = noise(0.35, 1500, 9000, rng)
    t = np.arange(n) / n
    return x * np.sin(np.pi * t) ** 2 * 0.8


def tree_fall(rng):
    n = n_of(3.0)
    t = np.arange(n) / RATE
    creak = np.sin(2 * np.pi * (90 + 60 * np.sin(2 * np.pi * 3 * t) + 40 * t) * t)
    creak *= np.clip(t / 0.3, 0, 1) * np.clip((1.6 - t) / 0.4, 0, 1) * 0.35
    crash = burst(1.6, 40, 3000, 0.005, 0.35, rng, -1.2)
    x = creak
    place(x, crash, n_of(1.4))
    place(x, burst(0.8, 1000, 6000, 0.01, 0.2, rng) * 0.4, n_of(1.45))          # branches
    return x


def fire_start(rng):
    n = n_of(1.5)
    t = np.arange(n) / n
    return noise(1.5, 100, 4000, rng, -0.5) * np.sin(np.pi * t) ** 1.5


def fire_out(rng):
    n = n_of(1.2)
    return noise(1.2, 2000, 9000, rng) * env(n, 0.05, 0.4) * 0.6


def thunder(rng):
    n = n_of(4.0)
    x = noise(4.0, 25, 400, rng, -1.5)
    t = np.arange(n) / RATE
    rolls = 0.6 + 0.4 * np.abs(np.sin(2 * np.pi * rng.uniform(0.5, 1.2) * t))
    return x * rolls * np.minimum(1, t / 0.15) * np.exp(-t / 1.3)


def news(rng):
    return bell(660, 1.5, 0.35) * 0.7


# --- loops (all seamless: they're built to repeat) ---

def slow(seconds, cycles, phase=0.0):
    """A slow wave that fits a whole number of times into the loop."""
    t = np.arange(n_of(seconds)) / n_of(seconds)
    return 0.5 + 0.5 * np.sin(2 * np.pi * cycles * t + phase)


def rain(rng, s=12.0):
    x = noise(s, 600, 9000, rng, -0.3) * 0.6
    drops = (rng.random(n_of(s)) < 0.002) * rng.normal(size=n_of(s))
    x += np.real(np.fft.irfft(np.fft.rfft(drops) * (np.fft.rfftfreq(n_of(s), 1 / RATE) > 1500), n_of(s))) * 3
    return x


def wind(rng, s=16.0):
    return noise(s, 60, 700, rng, -1.0) * (0.35 + 0.65 * slow(s, 2) * slow(s, 5, 1.3))


def river(rng, s=12.0):
    x = noise(s, 150, 2500, rng, -0.6)
    g = noise(s, 1, 8, rng)                                  # slow gurgle
    return x * (0.7 + 0.3 * g) + 0.3 * noise(s, 2500, 6000, rng) * (g > 0.4)


def lake(rng, s=12.0):
    x = noise(s, 80, 1200, rng, -1.0)
    return x * (0.25 + 0.75 * slow(s, 4) ** 3)


def surf(rng, s=14.0):
    """Waves breaking on a beach: two slow swells a loop, each a rising roar, a crash and a long
    hiss of foam running back."""
    n = n_of(s)
    t = np.arange(n) / n
    swell = np.zeros(n)
    for k, at in enumerate((0.05, 0.55)):
        u = (t - at) % 1.0
        swell += np.where(u < 0.08, (u / 0.08) ** 2, np.exp(-(u - 0.08) * 9))
    roar = noise(s, 60, 1200, rng, -1.0)
    hiss = noise(s, 1500, 8000, rng, -0.2)
    return roar * (0.25 + 0.75 * swell) + 0.35 * hiss * np.roll(swell, n_of(0.6)) ** 2


def gull(rng, n=3):
    """A mewing keeow, then a few laughing kyows: falling, reedy whistles."""
    x = np.zeros(n_of(0.4 + 0.32 * n))
    for k in range(n + 1):
        f = rng.uniform(1300, 1600) * (1.15 if k == 0 else 1.0)
        d = 0.45 if k == 0 else 0.22
        part = sum(whistle(f * h, f * h * 0.72, d, 1 / h) for h in (1, 2, 3))
        place(x, part * 0.6, n_of(0 if k == 0 else 0.4 + (k - 1) * 0.3))
    return x


def gull_alarm(rng):
    """Short, barking ha-ha-ha."""
    x = np.zeros(n_of(0.7))
    for k in range(3):
        f = rng.uniform(1100, 1300)
        place(x, sum(whistle(f * h, f * h * 0.85, 0.1, 1 / h) for h in (1, 2, 3)) * 0.6, n_of(k * 0.2))
    return x


def twick(rng, n=2, gap=0.12, d=0.06):
    """A sanderling: sharp, liquid little notes."""
    x = np.zeros(n_of(gap * n + 0.1))
    for k in range(n):
        f = rng.uniform(3800, 4400)
        place(x, whistle(f * 1.1, f * 0.8, d, 0.7), n_of(k * gap))
    return x


def seal_grunt(rng):
    """A low grunt and a snort."""
    x = np.zeros(n_of(1.0))
    place(x, tone(110, 0.35, 0.25, (1.0, 0.6, 0.4, 0.3)) * 0.5 + burst(0.35, 80, 600, 0.03, 0.2, rng) * 0.4, 0)
    place(x, burst(0.18, 300, 3000, 0.01, 0.08, rng) * 0.5, n_of(0.5))
    return x


def puff(rng):
    """A porpoise breathing: one short, sharp puff."""
    return burst(0.2, 400, 5000, 0.005, 0.06, rng) * 0.7


def flush(rng):
    """Wings whirring off: a few soft fast noise beats."""
    x = np.zeros(n_of(0.45))
    for i in range(6):
        place(x, burst(0.05, 600, 5000, 0.004, 0.025, rng) * (1 - i / 7), n_of(i * 0.055))
    return x


def whistle(f0, f1, d, amp=1.0):
    t = np.arange(n_of(d)) / RATE
    f = f0 + (f1 - f0) * t / d
    return np.sin(2 * np.pi * np.cumsum(f) / RATE) * np.sin(np.pi * t / d) ** 2 * amp


def robin_song(rng):
    """Cheerily, cheer-up: rising and falling whistled phrases."""
    x = np.zeros(n_of(1.6))
    for k in range(5):
        f = rng.uniform(1900, 2600)
        place(x, whistle(f, f * rng.choice([0.85, 1.2]), 0.18), n_of(k * 0.3))
    return x


def robin_alarm(rng):
    """Sharp "peek!"s."""
    x = np.zeros(n_of(0.6))
    for k in range(3):
        place(x, whistle(3400, 2600, 0.06), n_of(k * 0.18))
    return x


def jay_harsh(rng, n=4, gap=0.16):
    """Harsh "shack-shack-shack": buzzy noise bursts."""
    x = np.zeros(n_of(n * gap + 0.2))
    for k in range(n):
        buzz = burst(0.11, 900, 4500, 0.005, 0.07, rng) * (0.6 + 0.4 * np.sign(np.sin(2 * np.pi * 70 * np.arange(n_of(0.11)) / RATE)))
        place(x, buzz, n_of(k * gap))
    return x


def squirrel_chatter(rng, n=22, gap=0.045):
    """A red squirrel's long, angry rattle: a fast run of dry clicks, slowing at the end."""
    x = np.zeros(n_of(n * gap * 1.4 + 0.2))
    at = 0.0
    for k in range(n):
        place(x, burst(0.018, 1800, 7000, 0.001, 0.012, rng) * (1 - 0.3 * k / n), n_of(at))
        at += gap * (1 + 0.6 * (k / n) ** 2)
    return x


def scurry(rng):
    """Claws on bark and a rustle of litter: soft quick scratches."""
    x = np.zeros(n_of(0.5))
    for k in range(8):
        place(x, burst(0.03, 1200, 6000, 0.002, 0.02, rng) * rng.uniform(0.4, 1), n_of(k * 0.05 + rng.uniform(0, 0.02)))
    return x


def snort(rng):
    """A deer's alarm snort: a sharp blast of air through the nose."""
    return burst(0.32, 250, 2600, 0.01, 0.2, rng)


def hooves(rng, n=6, gap=0.17):
    """Hooves thudding away: low, soft thumps."""
    x = np.zeros(n_of(n * gap + 0.25))
    for k in range(n):
        place(x, burst(0.07, 60, 420, 0.003, 0.05, rng) * (1 - 0.6 * k / n), n_of(k * gap + rng.uniform(0, 0.03)))
    return x


def chickadee_song(rng):
    """"Fee-bee": two clear whistles, the second lower."""
    x = np.zeros(n_of(0.9))
    place(x, whistle(3900, 3850, 0.3), 0)
    place(x, whistle(3300, 3250, 0.35), n_of(0.4))
    return x


def chickadee_alarm(rng, dees=5):
    """"Chick-a-dee-dee-dee": two quick chips, then buzzy dees (more of them for worse danger)."""
    x = np.zeros(n_of(0.3 + dees * 0.16))
    place(x, whistle(6500, 5200, 0.04), 0)
    place(x, whistle(6200, 5000, 0.04), n_of(0.07))
    t = np.arange(n_of(0.12)) / RATE
    dee = np.sin(2 * np.pi * 3500 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 90 * t)) * np.sin(np.pi * t / 0.12)
    for k in range(dees):
        place(x, dee, n_of(0.2 + k * 0.15))
    return x


def drum(rng, n=18, gap=0.045):
    """A woodpecker's drumroll on dead wood: a fast, even run of knocks."""
    x = np.zeros(n_of(n * gap + 0.2))
    for k in range(n):
        place(x, burst(0.02, 300, 1800, 0.001, 0.015, rng) * (1 - 0.4 * k / n), n_of(k * gap))
    return x


def peck(rng):
    """A few slow taps at bark."""
    x = np.zeros(n_of(0.7))
    for k in range(3):
        place(x, burst(0.02, 500, 2500, 0.001, 0.015, rng), n_of(k * rng.uniform(0.15, 0.25)))
    return x


def quack(rng, n=3):
    """A mallard's quacks: nasal, buzzy, falling."""
    x = np.zeros(n_of(n * 0.3 + 0.2))
    t = np.arange(n_of(0.2)) / RATE
    for k in range(n):
        f = 420 - 140 * t / 0.2
        q = np.sign(np.sin(2 * np.pi * np.cumsum(f) / RATE)) * np.sin(np.pi * t / 0.2) ** 0.5 * 0.5
        place(x, q * (1 - 0.2 * k), n_of(k * 0.28))
    return x


def croak(rng):
    """A heron's deep, rough "frahnk"."""
    t = np.arange(n_of(0.5)) / RATE
    f = 180 - 60 * t / 0.5
    buzz = np.sign(np.sin(2 * np.pi * np.cumsum(f) / RATE)) * (0.7 + 0.3 * rng.standard_normal(len(t)))
    return buzz * np.sin(np.pi * t / 0.5) * 0.6


def splash(rng):
    """A quick stab into water."""
    return burst(0.18, 400, 5000, 0.004, 0.12, rng)


def scream(rng):
    """A red-tailed hawk's hoarse, falling "kee-eeee-arr"."""
    t = np.arange(n_of(1.4)) / RATE
    f = 3200 - 1400 * (t / 1.4) ** 0.7
    tone_ = np.sin(2 * np.pi * np.cumsum(f) / RATE)
    hiss = rng.standard_normal(len(t)) * 0.5
    return (tone_ + hiss) * np.sin(np.pi * t / 1.4) ** 0.6 * 0.6


def kek(rng, n=7, gap=0.12):
    """A Cooper's hawk's rapid "kek-kek-kek"."""
    x = np.zeros(n_of(n * gap + 0.2))
    for k in range(n):
        place(x, whistle(1700, 1500, 0.06) + burst(0.06, 1000, 3000, 0.002, 0.05, rng) * 0.4, n_of(k * gap))
    return x


def hoot(rng):
    """A great horned owl's deep "hoo, hoo-hoo, hoo, hoo"."""
    x = np.zeros(n_of(2.6))
    for at, d in ((0.0, 0.35), (0.6, 0.18), (0.85, 0.18), (1.3, 0.4), (1.95, 0.4)):
        t = np.arange(n_of(d)) / RATE
        place(x, np.sin(2 * np.pi * 300 * t) * np.sin(np.pi * t / d) ** 1.5, n_of(at))
    return x


def bark(rng):
    """A fox's sharp bark: a short, rough yelp."""
    t = np.arange(n_of(0.25)) / RATE
    f = 900 - 500 * t / 0.25
    return (np.sin(2 * np.pi * np.cumsum(f) / RATE) + rng.standard_normal(len(t)) * 0.4) * np.exp(-t * 12) * 0.7


def yips(rng, n=6):
    """Coyote yips, rising into a short howl."""
    x = np.zeros(n_of(n * 0.16 + 1.2))
    for k in range(n):
        f = rng.uniform(900, 1300)
        place(x, whistle(f, f * 1.3, 0.1), n_of(k * 0.15))
    place(x, whistle(700, 1100, 1.0) * 0.8, n_of(n * 0.15 + 0.05))
    return x


def scuffle(rng):
    """A quick scuffle in the leaves."""
    x = np.zeros(n_of(0.6))
    for k in range(6):
        place(x, burst(0.06, 300, 4000, 0.004, 0.05, rng) * rng.uniform(0.5, 1), n_of(k * 0.08 + rng.uniform(0, 0.03)))
    return x


def birds(rng, s=14.0):
    x = np.zeros(n_of(s))
    for _ in range(18):
        f0 = rng.uniform(2200, 4200)
        notes = rng.integers(2, 6)
        start = n_of(rng.uniform(0, s))
        for k in range(notes):
            d = rng.uniform(0.05, 0.12)
            t = np.arange(n_of(d)) / RATE
            sweep = f0 * (1 + rng.choice([-0.25, 0.3]) * t / d)
            chirp = np.sin(2 * np.pi * np.cumsum(sweep) / RATE) * np.sin(np.pi * t / d) ** 2
            place(x, chirp * rng.uniform(0.3, 1), start + n_of(k * (d + 0.04)))
    return x


def crickets(rng, s=8.0):
    x = np.zeros(n_of(s))
    for c in range(3):
        f = rng.uniform(4200, 5200)
        rate = rng.uniform(2.0, 3.2)                         # chirps per second
        for i in range(int(s * rate)):
            d = 0.07
            t = np.arange(n_of(d)) / RATE
            pulse = np.sin(2 * np.pi * f * t) * (np.sin(2 * np.pi * 45 * t) > 0) * np.sin(np.pi * t / d)
            place(x, pulse * (0.5 + 0.5 * c / 2), n_of(i / rate + c * 0.13))
    return x


def frogs(rng, s=12.0):
    x = np.zeros(n_of(s))
    for _ in range(14):
        f = rng.uniform(180, 420)
        d = rng.uniform(0.18, 0.35)
        t = np.arange(n_of(d)) / RATE
        croak = np.sin(2 * np.pi * f * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 30 * t)) * np.sin(np.pi * t / d)
        croak += 0.3 * np.sin(2 * np.pi * 2 * f * t) * np.sin(np.pi * t / d)
        start = n_of(rng.uniform(0, s))
        for k in range(rng.integers(1, 3)):
            place(x, croak * rng.uniform(0.4, 1), start + n_of(k * (d + 0.1)))
    return x


def fire(rng, s=10.0):
    x = noise(s, 60, 900, rng, -1.0) * 0.5
    pops = (rng.random(n_of(s)) < 0.0015) * rng.normal(size=n_of(s))
    x += np.real(np.fft.irfft(np.fft.rfft(pops) * (np.fft.rfftfreq(n_of(s), 1 / RATE) > 800), n_of(s))) * 4
    return x


def campfire(rng, s=10.0):
    """A small fire close by: a soft breathy roar, crackles, and now and then a sharp pop."""
    x = noise(s, 80, 1500, rng, -0.8) * 0.25
    for _ in range(int(s * 9)):                                # crackles: tiny clicks in bunches
        at = n_of(rng.uniform(0, s - 0.05))
        place(x, burst(0.006, 1500, 7000, 0.0005, 0.004, rng) * rng.uniform(0.2, 0.8), at)
    for _ in range(int(s * 0.6)):                              # pops
        place(x, burst(0.02, 600, 5000, 0.001, 0.012, rng) * 1.4, n_of(rng.uniform(0, s - 0.05)))
    return x


def rustle(rng, seconds=1.2):
    """Nylon and folding aluminium: a rustle with a couple of clicks."""
    x = noise(seconds, 1500, 8000, rng) * env(n_of(seconds), 0.15, 0.5) * 0.5
    for k in range(3):
        place(x, tick(rng, rng.uniform(1800, 2600)) * 0.6, n_of(rng.uniform(0.1, seconds - 0.1)))
    return x


def creak(rng):
    """A camp chair taking your weight: a short wooden-ish creak and a cloth rustle."""
    d = 0.35
    t = np.arange(n_of(d)) / RATE
    f = rng.uniform(140, 220) * (1 + 0.3 * t / d)
    x = np.sin(2 * np.pi * np.cumsum(f) / RATE) * (np.sin(2 * np.pi * 38 * t) > 0) * np.sin(np.pi * t / d)
    return x * 0.6 + noise(d, 2000, 7000, rng) * env(n_of(d), 0.05, 0.2) * 0.3


def match(rng):
    """A match struck: a scratch, a flare, and the kindling starting to catch."""
    x = burst(0.12, 2500, 9000, 0.005, 0.08, rng)
    flare = noise(1.4, 100, 3000, rng, -0.6) * env(n_of(1.4), 0.08, 0.8)
    out = np.zeros(n_of(1.6))
    place(out, x, 0)
    place(out, flare * 0.7, n_of(0.1))
    return out


def douse(rng):
    """Water on hot coals: a long hiss settling."""
    n = n_of(1.8)
    return noise(1.8, 2500, 10000, rng) * env(n, 0.03, 0.9) * 0.7


def stick(rng):
    """A stick laid on the fire: a soft knock, then a few crackles."""
    x = np.zeros(n_of(0.8))
    place(x, tick(rng, 500) * 0.6, 0)
    for _ in range(5):
        place(x, burst(0.008, 1500, 7000, 0.0005, 0.005, rng) * 0.6, n_of(rng.uniform(0.15, 0.7)))
    return x


def all_sounds(rng):
    out = {}
    for kind in ("grass", "leaves", "trail", "sand", "snow", "water", "stone"):
        for i in range(1, 4):
            out[f"step_{kind}_{i}.wav"] = lambda kind=kind: step(kind, rng)
    out.update({
        "sample_1.wav": lambda: sample_snip(rng), "sample_2.wav": lambda: sample_snip(rng),
        "water_sample.wav": lambda: water_sample(rng), "stones.wav": lambda: clacks(3, rng),
        "jam_clear.wav": lambda: thunks(rng), "cutting.wav": lambda: dig(rng), "dig.wav": lambda: dig(rng),
        "marker.wav": lambda: tick(rng, 900), "nothing.wav": lambda: nothing(rng),
        "study.wav": lambda: study(rng),
        "identified.wav": lambda: chord((523.25, 659.25, 783.99)),          # C E G
        "variety.wav": lambda: chord((587.33, 880.0)),                      # D A
        "book_open.wav": lambda: book(rng, True), "book_close.wav": lambda: book(rng, False),
        "page_1.wav": lambda: page(rng), "page_2.wav": lambda: page(rng), "tick.wav": lambda: tick(rng),
        "tree_fall.wav": lambda: tree_fall(rng), "fire_start.wav": lambda: fire_start(rng),
        "fire_out.wav": lambda: fire_out(rng), "thunder_1.wav": lambda: thunder(rng),
        "thunder_2.wav": lambda: thunder(rng), "news.wav": lambda: news(rng),
        "flush_1.wav": lambda: flush(rng), "flush_2.wav": lambda: flush(rng),
        "robin_song.wav": lambda: robin_song(rng), "robin_alarm.wav": lambda: robin_alarm(rng),
        "jay_alarm.wav": lambda: jay_harsh(rng), "jay_call.wav": lambda: jay_harsh(rng, 2, 0.22),
        "squirrel_chatter.wav": lambda: squirrel_chatter(rng), "squirrel_rattle.wav": lambda: squirrel_chatter(rng, 12, 0.05),
        "scurry_1.wav": lambda: scurry(rng), "scurry_2.wav": lambda: scurry(rng),
        "deer_snort.wav": lambda: snort(rng), "hooves_1.wav": lambda: hooves(rng), "hooves_2.wav": lambda: hooves(rng),
        "chickadee_song.wav": lambda: chickadee_song(rng), "chickadee_alarm.wav": lambda: chickadee_alarm(rng),
        "drum.wav": lambda: drum(rng), "peck.wav": lambda: peck(rng), "woodpecker_peek.wav": lambda: robin_alarm(rng),
        "quack_1.wav": lambda: quack(rng), "quack_2.wav": lambda: quack(rng, 2), "croak.wav": lambda: croak(rng),
        "splash.wav": lambda: splash(rng),
        "hawk_scream.wav": lambda: scream(rng), "kek.wav": lambda: kek(rng), "owl_hoot.wav": lambda: hoot(rng),
        "fox_bark.wav": lambda: bark(rng), "coyote_yips.wav": lambda: yips(rng), "scuffle.wav": lambda: scuffle(rng),
        "gull_call.wav": lambda: gull(rng), "gull_mew.wav": lambda: gull(rng, 0), "gull_alarm.wav": lambda: gull_alarm(rng),
        "seal_grunt.wav": lambda: seal_grunt(rng),
        "camp_pitch.wav": lambda: rustle(rng, 1.6), "camp_pack.wav": lambda: rustle(rng, 1.3),
        "chair_creak_1.wav": lambda: creak(rng), "chair_creak_2.wav": lambda: creak(rng),
        "match_strike.wav": lambda: match(rng), "fire_douse.wav": lambda: douse(rng),
        "fire_stick_1.wav": lambda: stick(rng), "fire_stick_2.wav": lambda: stick(rng),
        "sanderling_call.wav": lambda: twick(rng), "sanderling_alarm.wav": lambda: twick(rng, 5, 0.07, 0.04), "porpoise_puff.wav": lambda: puff(rng),
    })
    loops = {"rain.wav": rain, "wind.wav": wind, "river.wav": river, "lake.wav": lake,
             "birds.wav": birds, "crickets.wav": crickets, "frogs.wav": frogs, "fire.wav": fire, "surf.wav": surf,
             "campfire.wav": campfire}
    for name, f in loops.items():
        out[name] = (lambda f=f: f(rng))
    return out, set(loops)


def save(path, x, loop):
    x = x / (np.abs(x).max() + 1e-9) * 0.8
    if not loop:
        x = fade_ends(x)
    data = (x * 32767).astype("<i2").tobytes()
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(data)


def main(remake):
    os.makedirs(OUT, exist_ok=True)
    made = set()
    if os.path.exists(MADE_HERE):
        made = {line.strip() for line in open(MADE_HERE, encoding="utf-8")
                if line.strip().endswith((".wav", ".ogg")) and not line.startswith("#")}
    rng = np.random.default_rng(7)
    sounds, loops = all_sounds(rng)
    count = 0
    for name, make in sounds.items():
        path = os.path.join(OUT, name)
        exists = os.path.exists(path)
        if exists and not (remake and name in made):
            continue                                       # a real sound, or already made
        save(path, make(), name in loops)
        made.add(name)
        count += 1
    with open(MADE_HERE, "w", encoding="utf-8") as f:
        f.write("# Placeholder sounds made by tools/make_placeholder_sounds.py (it may remake these).\n"
                "# Replace one with a real recording and remove its name from this list.\n")
        f.write("\n".join(sorted(made)) + "\n")
    print(f"made {count} placeholder sound(s) in assets/sounds")


if __name__ == "__main__":
    main("--all" in sys.argv[1:])
