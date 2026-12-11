"""Making camp: a folding chair and a small campfire you carry on every hike (PLAN.md,
"Why the game exists": waiting and watching). There's nothing to survive here. They're for
sitting still, which is how you see the most.

  B            make camp where you stand: unfold the chair, and lay a
               ring of stones with wood in front of it (if there's a clear spot, away from
               overhanging branches). Back at your camp, B packs it all up again. You carry one
               set, so there's one camp at a time.
  E on chair   sit down, or get up (walking gets you up too).
  E on fire    light it, or put it out. Not in a dry spell or a gale: a spark could start a
               wildfire. A storm puts it out, and so does rain if you're not there to shelter
               it. While you sit by it you keep it fed; left alone it burns down to embers in
               an hour or so and goes out. It never spreads.

While you sit:
  * the animals are far less wary of someone sitting still (sim/critters.py), so they come
    closer and carry on with their lives;
  * the camp log notes what happens, on the left of the screen: the animals that came by (and
    how close), what you heard, the tide turning, the weather (no clock of how long you've sat,
    and no sunrise or sunset notes: it's meant to feel unhurried);
  * after a while with no key pressed the screen goes quiet (main.py): no text at all, just the
    world, so you can leave the game running and look in now and then. A key brings it all back
    (the mouse doesn't, so a nudge of the desk won't).

Camp sites remember (Site): a spot becomes part of the land the more you use it.
  * The days you come back to sit there wear the ground (one visit a day, however long you sit,
    so leaving the game running doesn't wear it bare in an evening): in a small circle round the chair the soil packs
    down, fewer seeds take, and tall herbs get trampled, until the middle is bare earth with a
    rim of worn grass (world.wear, read by World._sprout and drawn by the renderer).
  * The animals round a spot you've sat at quietly on many days get used to you: they're
    calmer there than anywhere else (sim/critters.py).
  * A fire ring you've had a fire in for a few hours stays when you pack up: stones blackened,
    ash in the middle. Make camp near it again and you use it. A short fire leaves only a scorch
    mark, where fireweed may come up.
  * Leave a spot alone and it heals: the wear fades over months, and in a year or so the grass
    has closed over it (only an old fire ring is left).
"""
import math
import random

from sim.things import Thing, compass

HOURS = 1 / 24
FED_FOR = 1.0 * HOURS          # a fire you sit by keeps burning at least this much longer
EMBERS_FOR = 1.5 * HOURS       # ...then glows on this long once it burns down
SIT_NEAR = 2.5                 # tiles: sitting this close to the fire keeps it fed
SEE = 14                       # tiles: animals this close are noted in the camp log
HEAR = 22                      # ...and calls from this close
PACK_NEAR = 3                  # tiles: close enough to your camp to pack it up
SITE_NEAR = 3                  # tiles: making camp this close to an old spot uses it again
WEAR_RADIUS = 2.6              # tiles: how far round the chair the ground wears
VISIT_HOURS = 3                # hours sat in a day that count as a whole visit (sitting longer adds no more)
WEAR_VISITS = 10               # visits for the ground to be mostly worn (about two thirds)
CALM_VISITS = 5                # visits for the animals there to be mostly used to you
RING_AFTER = 4                 # hours of fire before the ring stays when you pack up
HEAL = 0.985                   # what's left of a spot's use after a day you weren't there (fades over months)
# Screen directions (where you face) as a step to the next tile that way on screen.
AHEAD = {"down": (1, 1), "up": (-1, -1), "right": (1, -1), "left": (-1, 1)}
UNKNOWN_CALL = "a call you don't know yet"


class Chair(Thing):
    """Your folding camp chair."""
    kind = "chair"
    name = "Your camp"

    def __init__(self, x, y, id_, facing, placed):
        super().__init__(x, y, id_)
        self.facing = facing             # which way it looks (screen: down, up, left, right)
        self.placed = placed


class Campfire(Thing):
    """A ring of stones with wood laid in it."""
    kind = "campfire"
    name = "Campfire"
    solid = True
    laid = True                          # wood laid in it (an old ring you've left has none)

    def __init__(self, x, y, id_):
        super().__init__(x, y, id_)
        self.lit_until = -1.0            # world time it burns until
        self.embers_until = -1.0         # ...and glows until

    def state(self, time):
        """"burning", "embers" or "out"."""
        if time < self.lit_until:
            return "burning"
        return "embers" if time < self.embers_until else "out"


CLOSE = 5                      # tiles: an animal this near "came close"
GROUP_HOURS = 0.75             # the same kind arriving again within this: counted in with the last
HEAR_AGAIN = 2.0               # hours before the same kind's call is noted again
VERBS = {"bird_song": "singing", "mammal_call": "calling", "drum": "drumming on a tree",
         "bird_alarm": "giving an alarm call", "mammal_alarm": "giving an alarm call"}


def short_looks(looks):
    """The first few words of what an animal looks like: "red-brown deer that raises a white
    tail as it runs" -> "red-brown deer"."""
    cut = len(looks)
    for word in (",", " with ", " that ", " standing", " clinging", " running", " rolling", " at ", " in "):
        i = looks.find(word)
        if 0 < i < cut:
            cut = i
    return looks[:cut]


def _a(words):
    return ("an " if words[:1].lower() in "aeiou" else "a ") + words


def _cap(text):
    return text[:1].upper() + text[1:]


def plural(phrase):
    """ "red-brown deer" -> "red-brown deer", "Harbor Seal" -> "Harbor Seals"."""
    head, _, w = phrase.rpartition(" ")
    low = w.lower()
    if low in ("deer", "elk", "moose", "sheep", "fish", "grouse", "quail"):
        out = w
    elif low.endswith(("s", "x", "ch", "sh")):
        out = w + "es"
    elif low.endswith("y") and low[-2:-1] not in ("a", "e", "i", "o", "u"):
        out = w[:-1] + "ies"
    else:
        out = w + "s"
    return f"{head} {out}" if head else out


class CampLog:
    """What happens while you sit, as a feed of short events: an animal coming by (and coming
    close), a call you heard, the tide turning, the weather. No times: it's for looking in on."""

    def __init__(self, world):
        self.start = world.time
        self.feed = []                   # [what, kind key, count, doing, world time]; what: came, close, heard, note
        self._seen = set()               # animal slots already noted coming by
        self._close = set()              # ...and coming close
        self._heard = {}                 # kind key -> world time last noted
        self._weather = len(world.climate.log)
        self._tide_up = None
        self._tide = None
        self._timer = 0.0

    def _add(self, what, key, doing, time):
        """A new event, or one more of the same kind counted into the last one like it."""
        for e in reversed(self.feed[-6:]):
            if e[0] == what and e[1] == key and what in ("came", "close") and (time - e[4]) * 24 < GROUP_HOURS:
                e[2] += 1
                return
        self.feed.append([what, key, 1, doing, time])
        del self.feed[:-40]

    def watch(self, world, player, events, dt):
        """Every frame while you sit: what's about (looked at a couple of times a second)."""
        t = world.time
        for e in events:
            verb = VERBS.get(e.kind)
            if verb and e.detail and math.hypot(e.x - player.x, e.y - player.y) < HEAR:
                last = self._heard.get(e.detail)
                if last is None or (t - last) * 24 > HEAR_AGAIN:
                    self._heard[e.detail] = t
                    self._add("heard", e.detail, verb, t)
        self._timer -= dt
        if self._timer > 0:
            return
        self._timer = 0.4
        c = world.critters
        live = c.living()
        for s in live[c.realized[live]].tolist():
            d = math.hypot(float(c.x[s]) - player.x, float(c.y[s]) - player.y)
            if d > SEE:
                continue
            key = c.kinds[c.kind[s]].key
            if s not in self._seen:
                self._seen.add(s)
                self._add("came", key, c.doing(s), t)
            if d < CLOSE and s not in self._close:
                self._close.add(s)
                self._add("close", key, c.doing(s), t)
        log = world.climate.log
        for entry in log[self._weather:]:
            self.feed.append(["note", None, 1, entry[1], t])
        self._weather = len(log)
        shore = world.shore
        tx, ty = player.tile
        if shore.has_sea and world.terrain.sea_dist[ty, tx] < 16:
            level = shore.tide(t)
            if self._tide is not None:
                up = level > self._tide
                if self._tide_up is not None and up != self._tide_up:
                    self.feed.append(["note", None, 1, "The tide turned and began to go out" if not up
                                      else "The tide turned and began to come in", t])
                self._tide_up = up
            self._tide = level

    def _name(self, world, journal, key):
        """What you call it: its name once the lab has named it, else a few words of its looks."""
        c = world.critters
        k = c.kinds[c.kind_index[key]]
        if journal is not None and key in journal.animals:
            return k.name, True
        return short_looks(k.looks), False

    def summary(self, world, journal, last=7):
        """The newest events as sentences (oldest first), under a heading."""
        lines = ["At camp"]
        for what, key, n, doing, _ in self.feed[-last:]:
            if what == "note":
                lines.append(doing)
                continue
            name, known = self._name(world, journal, key)
            if what == "heard":
                c = world.critters
                group = c.kinds[c.kind_index[key]].group
                who = _a(name) if known else ("a bird" if group == "bird" else "an animal") + " you don't know yet"
                lines.append(f"You heard {who} {doing}")
            elif what == "came":
                who = f"{n} {plural(name)}" if n > 1 else _cap(_a(name))
                lines.append(f"{who} came by, {doing}")
            else:
                lines.append(f"The {plural(name) if n > 1 else name} came close")
        if len(lines) == 1:
            lines.append("All quiet so far.")
        return lines


class Site:
    """A spot you've made camp: how much you've used it, and the fire ring if one stays."""

    def __init__(self, x, y, day):
        self.x, self.y = x, y            # the chair's tile
        self.use = 0.0                   # visits: days you sat here (fading while you're away)
        self.today = 0.0                 # hours sat here today (counted into use once a day)
        self.fire_hours = 0.0            # hours a fire has burned here
        self.ring = None                 # a Campfire left here (a lasting fire ring), or None
        self.first_day = self.last_day = day

    def worn(self):
        """0..1: how worn the ground is."""
        return 1 - math.exp(-self.use / WEAR_VISITS)

    def calm(self):
        """0..1: how used to you the animals round here are."""
        return 1 - math.exp(-(self.use + min(1.0, self.today / VISIT_HOURS)) / CALM_VISITS)

    def words(self):
        """How the spot looks to you (no numbers: the inspector)."""
        w = self.worn()
        if w < 0.1:
            return "A fresh spot"
        if w < 0.4:
            return "A spot you've sat at before: the grass is flattened"
        if w < 0.75:
            return "A spot you come back to: the ground is wearing bare"
        return "Your old spot: bare, packed earth, and the animals here know you"


class Camp:
    """Your camp gear, wherever it is (world.camp), and the spots you've used (sites)."""

    def __init__(self):
        self.chair = None
        self.fire = None
        self.log = None                  # CampLog while you sit
        self.rng = random.Random(4)
        self.sites = []                  # Site: every spot you've made camp that still shows
        self.site = None                 # the one you're camped at now
        self.lit = False                 # a fire was lit at this camp (a scorch mark if the ring goes)
        self._last = None                # world time of the last update

    def __setstate__(self, state):
        """Loading a save: a camp saved before camp spots were remembered gets them now (its
        chair's spot becomes the first one)."""
        self.__init__()
        self.__dict__.update(state)
        if "sites" not in state and self.chair is not None:
            self.site = Site(self.chair.x, self.chair.y, 0)
            self.sites.append(self.site)
        if self.log is not None and not hasattr(self.log, "feed"):   # (saved while sitting, before the event feed)
            log = CampLog.__new__(CampLog)
            log.__dict__.update(start=self.log.start, feed=[], _seen=set(), _close=set(), _heard={},
                                _weather=getattr(self.log, "_weather", 0), _tide_up=None, _tide=None, _timer=0.0)
            self.log = log

    # --- making and breaking camp ---

    def site_near(self, tx, ty, r=SITE_NEAR):
        best, dist = None, r + 0.01
        for site in self.sites:
            d = math.hypot(site.x - tx, site.y - ty)
            if d < dist:
                best, dist = site, d
        return best

    def pitch_or_pack(self, world, player, when):
        """B. Returns (message, event)."""
        if player.sitting:
            return "Get up first (walk, or E on the chair)", "nothing"
        if self.chair is not None:
            d = math.hypot(self.chair.x + 0.5 - player.x, self.chair.y + 0.5 - player.y)
            if d <= PACK_NEAR:
                kept = self.pack(world)
                return ("You put out the fire, fold up the chair and pack it away"
                        + (", leaving the ring of stones for next time" if kept else ""), "camp_pack")
            way = compass(self.chair.x + 0.5 - player.x, self.chair.y + 0.5 - player.y)
            return f"Your camp is still set up, {d:.0f} tiles to the {way}: pack it up there first", "nothing"
        tx, ty = player.tile
        site = self.site_near(tx, ty)
        if site is not None and (site.x, site.y) != (tx, ty) and _clear(world, site.x, site.y, chair=True) \
                and not world.trails.on_trail[site.y, site.x]:
            tx, ty = site.x, site.y                        # (back to your old spot)
        elif world.trails.on_trail[ty, tx]:
            return "Not on the trail: step off it a little way to make camp", "nothing"
        elif not _clear(world, tx, ty, chair=True):
            return "No room for your chair here: find a clear spot", "nothing"
        ring = site.ring if site is not None and site.ring is not None and world.things[site.ring.y][site.ring.x] is site.ring else None
        facing, spot = player.facing, None
        if ring is not None:                               # face the old fire ring
            dx, dy = ring.x - tx, ring.y - ty
            facing = min(AHEAD, key=lambda f: (AHEAD[f][0] - dx) ** 2 + (AHEAD[f][1] - dy) ** 2)
        else:
            order = [facing] if facing != "up" else []
            order += [f for f in ("down", "right", "left", "up") if f not in order]   # (facing away from you last)
            for f in order:
                fx, fy = tx + AHEAD[f][0], ty + AHEAD[f][1]
                if _clear(world, fx, fy, chair=False):
                    spot, facing = (fx, fy), f
                    break
        p = world.grid[ty][tx]
        if p is not None and p.alive and p.species.height < 3:
            world.remove_plant(p)                          # (flattened under the chair: nothing grows up through it)
        self.chair = world.add_thing(Chair(tx, ty, world._thing_id(), facing, when))
        if site is None or (site.x, site.y) != (tx, ty):
            site = Site(tx, ty, world.day)
            self.sites.append(site)
        self.site, self.lit = site, False
        msg = "You unfold your camp chair" if site.use < 0.5 else "You unfold your chair in your old spot"
        if ring is not None:
            self.fire = ring
            ring.laid = True                               # (fresh wood in the old ring)
            world.changed_things.append(ring)
            msg += ", by the ring of stones you left (E on it to light a fire)"
        elif spot is not None:
            p = world.grid[spot[1]][spot[0]]
            if p is not None and p.alive:
                world.remove_plant(p)                      # (a little circle cleared of grass)
            self.fire = world.add_thing(Campfire(spot[0], spot[1], world._thing_id()))
            msg += ", and lay a ring of stones with wood in front (E on it to light it)"
        else:
            msg += " (no clear spot for a fire here, under the trees)"
        return msg + ". E on the chair to sit.", "camp_pitch"

    def pack(self, world):
        """Fold it all up. A ring that's had a few hours of fire stays (returns True); a ring
        that held a fire but goes leaves a scorch mark."""
        kept = False
        f = self.fire
        if f is not None:
            f.lit_until = f.embers_until = -1.0
            if self.site is not None and self.site.fire_hours >= RING_AFTER:
                self.site.ring, kept = f, True
                f.laid = False                             # (just the blackened stones and ash)
                world.changed_things.append(f)
            else:
                world.remove_thing(f)
                if self.lit:                               # the ashes stay a while (fireweed likes them)
                    fires = world.fires
                    fires.burned_day[f.y, f.x] = world.time
                    fires.last_burn = world.time
                    fires.version += 1
        if self.chair is not None:
            world.remove_thing(self.chair)
        self.chair = self.fire = None
        self.log = None
        self.site = None
        return kept

    # --- the fire ---

    def tend_fire(self, world, ring=None):
        """E on the fire. Returns (message, event)."""
        f = self.fire
        if ring is not None and ring is not f:
            return "An old fire ring of yours. Make camp beside it (B) to light a fire", "nothing"
        if f is None:
            return "", "nothing"
        state = f.state(world.time)
        if state != "out":
            f.lit_until = f.embers_until = -1.0
            return "You drown the fire and stir the ashes until they're cold", "fire_douse"
        why = fire_danger(world)
        if why:
            return why, "nothing"
        f.lit_until = world.time + FED_FOR
        f.embers_until = f.lit_until + EMBERS_FOR
        self.lit = True
        return "You strike a match: the kindling catches, then the wood", "fire_light"

    # --- sitting ---

    def sit(self, world, player):
        c = self.chair
        player.x, player.y = c.x + 0.5, c.y + 0.5
        player.vx = player.vy = 0.0
        player.facing = c.facing
        player.sitting = True
        self.log = CampLog(world)
        return "You sit down in your camp chair", "sit"

    def stand(self, world, player, journal):
        """Get up. Returns the camp log's lines (or [])."""
        player.sitting = False
        lines = self.log.summary(world, journal) if self.log is not None else []
        self.log = None
        return lines

    def update(self, world, player, events, dt, live):
        """Every frame: the fire burns (kept fed while you sit by it), weather puts it out, the
        spot keeps count of the hours, and the log watches. Returns a message, or None."""
        msg = None
        passed = 0.0 if self._last is None else max(0.0, world.time - self._last) * 24   # hours
        self._last = world.time
        f = self.fire
        if self.site is not None:
            if player.sitting:
                self.site.today += passed
                self.site.last_day = world.day
            if f is not None and f.state(world.time) == "burning":
                self.site.fire_hours += passed
        if f is not None and f.state(world.time) == "burning":
            near = player.sitting and math.hypot(f.x + 0.5 - player.x, f.y + 0.5 - player.y) <= SIT_NEAR
            from sim.weather import RAIN, STORM
            w = world.climate.weather
            if w == STORM or (w == RAIN and not near):
                f.lit_until = -1.0
                f.embers_until = world.time + 0.2 * HOURS
                msg = "The rain put your fire out" if w == RAIN else "The storm put your fire out"
            elif near:
                f.lit_until = max(f.lit_until, world.time + FED_FOR)
                f.embers_until = f.lit_until + EMBERS_FOR
                if live and self.rng.random() < dt * 0.03:
                    world.events.emit("fire_stick", f.x + 0.5, f.y + 0.5)    # another stick on
        if player.sitting and self.log is not None:
            self.log.watch(world, player, events, dt)
        return msg

    def burning(self, world):
        """The fire's state, or None with no fire."""
        return None if self.fire is None else self.fire.state(world.time)

    # --- the land remembers ---

    def calm_at(self, x, y):
        """0..1: how used to you the animals are where you're sitting (sim/critters.py)."""
        site = self.site
        if site is None or math.hypot(site.x + 0.5 - x, site.y + 0.5 - y) > 2:
            return 0.0
        return site.calm()

    def day_step(self, world):
        """Once a day: spots you weren't at heal a little; the worn ground is worked out again
        and tramples the plants on it (world.wear)."""
        for site in self.sites:
            if site.today > 0:                             # a visit (however long: one a day)
                site.use += min(1.0, site.today / VISIT_HOURS)
                site.today = 0.0
            else:
                site.use *= HEAL
        self.sites = [s for s in self.sites if s is self.site or s.use > 0.2 or s.ring is not None]
        wear = world.wear
        wear[:] = 0.0
        r = int(math.ceil(WEAR_RADIUS))
        for site in self.sites:
            level = site.worn()
            if level < 0.02:
                continue
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    x, y = site.x + dx, site.y + dy
                    if not world.in_bounds(x, y):
                        continue
                    d = math.hypot(dx, dy)
                    v = level * max(0.0, 1 - d / WEAR_RADIUS) ** 0.6
                    if v > wear[y, x]:
                        wear[y, x] = v
        world.wear_version = getattr(world, "wear_version", 0) + 1
        # Trampled: tall herbs on worn ground go; grass hangs on until it's packed bare.
        ys, xs = (wear > 0.25).nonzero()
        for y, x in zip(ys.tolist(), xs.tolist()):
            p = world.grid[y][x]
            if p is None or not p.alive or p.species.height >= 3 or world.things[y][x] is not None:
                continue
            w = float(wear[y, x])
            risk = 0.08 * w if p.species.height >= 2 else 0.04 * max(0.0, w - 0.4)
            if self.rng.random() < risk:
                world.remove_plant(p)


def fire_danger(world):
    """Why it isn't safe to light a fire right now (or None)."""
    c = world.climate
    from sim.weather import STORM
    if c.weather == STORM:
        return "Not in a storm: the wind would throw sparks everywhere"
    if c.wind > 0.75:
        return "Too windy: a spark could carry into the dry grass and start a wildfire"
    if c.drought or c.wetness < -0.12:
        return "Too dry for a fire: the land is parched, and one spark could start a wildfire"
    return None


def _clear(world, tx, ty, chair):
    """Room for the chair (nothing but grass and low plants, no thing, no water), or for a fire
    (the same, and no tree or bush right beside it: no branches overhead)."""
    if not world.in_bounds(tx, ty) or world.terrain.is_water[ty, tx] or world.things[ty][tx] is not None:
        return False
    if not chair and world.trails.on_trail[ty, tx]:
        return False
    if world.fires.heat[ty, tx] > 0:
        return False
    p = world.grid[ty][tx]
    if p is not None and p.alive and p.species.height >= (3 if chair else 2):
        return False                                       # (a chair can stand in ferns; a fire needs bare ground or grass)
    if chair:
        return True
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if world.in_bounds(tx + dx, ty + dy):
                q = world.grid[ty + dy][tx + dx]
                if q is not None and q.alive and q.species.height >= 3:
                    return False
    return True


def camp_of(world):
    """world.camp (made the first time it's needed: worlds saved before camping lack it)."""
    camp = getattr(world, "camp", None)
    if camp is None:
        camp = world.camp = Camp()
    return camp
