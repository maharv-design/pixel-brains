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
    how close), what you heard, the sun going down or coming up, the tide turning, the weather;
  * after a while with no key pressed the screen goes quiet (main.py): no text at all, just the
    world, so you can leave the game running and look in now and then. A key brings it all back
    (the mouse doesn't, so a nudge of the desk won't).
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

    def __init__(self, x, y, id_):
        super().__init__(x, y, id_)
        self.lit_until = -1.0            # world time it burns until
        self.embers_until = -1.0         # ...and glows until

    def state(self, time):
        """"burning", "embers" or "out"."""
        if time < self.lit_until:
            return "burning"
        return "embers" if time < self.embers_until else "out"


class CampLog:
    """What happened while you sat."""

    def __init__(self, world):
        self.start = world.time
        self.seen = {}                   # animal slot -> [kind key, closest tiles, what it was doing]
        self.heard = {}                  # kind key -> times
        self.notes = []                  # (world time, text)
        self._weather = len(world.climate.log)
        self._light = _is_light(world)
        self._tide_up = None
        self._tide = None
        self._timer = 0.0

    def watch(self, world, player, events, dt):
        """Every frame while you sit: what's about (looked at a couple of times a second)."""
        for e in events:
            if e.kind in ("bird_song", "mammal_call", "drum", "bird_alarm", "mammal_alarm") and e.detail:
                if math.hypot(e.x - player.x, e.y - player.y) < HEAR:
                    self.heard[e.detail] = self.heard.get(e.detail, 0) + 1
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
            got = self.seen.get(s)
            if got is None:
                self.seen[s] = [c.kinds[c.kind[s]].key, d, c.doing(s), int(s)]
            elif d < got[1]:
                got[1] = d
        log = world.climate.log
        for entry in log[self._weather:]:
            self.notes.append((world.time, entry[1]))
        self._weather = len(log)
        light = _is_light(world)
        if light != self._light:
            self.notes.append((world.time, "The sun came up" if light else "The sun went down"))
            self._light = light
        shore = world.shore
        tx, ty = player.tile
        if shore.has_sea and world.terrain.sea_dist[ty, tx] < 16:
            level = shore.tide(world.time)
            if self._tide is not None:
                up = level > self._tide
                if self._tide_up is not None and up != self._tide_up:
                    self.notes.append((world.time, "High tide" if not up else "Low tide"))
                self._tide_up = up
            self._tide = level

    def summary(self, world, journal):
        """The log as lines of text."""
        c = world.critters
        hours = (world.time - self.start) * 24
        long_ = f"{int(hours)} h {int(hours * 60) % 60:02d} min" if hours >= 1 else f"{max(1, int(hours * 60))} min"
        lines = [f"Sitting {long_}  (since {_clock(self.start)})"]
        by_kind = {}
        for key, closest, doing, slot in self.seen.values():
            k = by_kind.setdefault(key, [0, 99.0, doing])
            k[0] += 1
            if closest < k[1]:
                k[1], k[2] = closest, doing
        names = {k.key: k for k in c.kinds}
        came = []
        for key, (n, closest, doing) in sorted(by_kind.items(), key=lambda kv: kv[1][1]):
            k = names[key]
            known = journal is not None and key in journal.animals
            what = k.name if known else f"a {k.looks}"
            came.append(f"{what}{f' (x{n})' if n > 1 else ''}, {closest:.0f} tiles off at closest, {doing}")
        if came:
            lines.append("Came by:")
            lines += ["   " + x for x in came[:7]]
            if len(came) > 7:
                lines.append(f"   ...and {len(came) - 7} more kinds")
        heard = []
        for key, n in sorted(self.heard.items(), key=lambda kv: -kv[1]):
            k = names.get(key)
            if k is None:
                continue
            known = journal is not None and key in journal.animals
            heard.append(f"{k.name if known else UNKNOWN_CALL} ({n})")
        if heard:
            lines.append("Heard: " + ", ".join(heard[:6]))
        for t, text in self.notes[-6:]:
            lines.append(f"{_clock(t)}  {text}")
        if len(lines) == 1:
            lines.append("Nothing has come close yet.")
        return lines


def _clock(time):
    m = int((time % 1.0) * 24 * 60)
    return f"{m // 60:02d}:{m % 60:02d}"


def _is_light(world):
    tod = world.time % 1.0
    half = world.climate.day_length(world.time) / 2
    return 0.5 - half < tod < 0.5 + half


class Camp:
    """Your camp gear, wherever it is (world.camp)."""

    def __init__(self):
        self.chair = None
        self.fire = None
        self.log = None                  # CampLog while you sit
        self.rng = random.Random(4)

    # --- making and breaking camp ---

    def pitch_or_pack(self, world, player, when):
        """B. Returns (message, event)."""
        if player.sitting:
            return "Get up first (walk, or E on the chair)", "nothing"
        if self.chair is not None:
            d = math.hypot(self.chair.x + 0.5 - player.x, self.chair.y + 0.5 - player.y)
            if d <= PACK_NEAR:
                self.pack(world)
                return "You put out the fire, fold up the chair and pack it away", "camp_pack"
            way = compass(self.chair.x + 0.5 - player.x, self.chair.y + 0.5 - player.y)
            return f"Your camp is still set up, {d:.0f} tiles to the {way}: pack it up there first", "nothing"
        tx, ty = player.tile
        if world.trails.on_trail[ty, tx]:
            return "Not on the trail: step off it a little way to make camp", "nothing"
        if not _clear(world, tx, ty, chair=True):
            return "No room for your chair here: find a clear spot", "nothing"
        facing = player.facing
        spot = None
        order = [facing] if facing != "up" else []
        order += [f for f in ("down", "right", "left", "up") if f not in order]   # (facing away from you last)
        for f in order:
            fx, fy = tx + AHEAD[f][0], ty + AHEAD[f][1]
            if _clear(world, fx, fy, chair=False):
                spot, facing = (fx, fy), f
                break
        self.chair = world.add_thing(Chair(tx, ty, world._thing_id(), facing, when))
        msg = "You unfold your camp chair"
        if spot is not None:
            p = world.grid[spot[1]][spot[0]]
            if p is not None and p.alive:
                world.remove_plant(p)                      # (a little circle cleared of grass)
            self.fire = world.add_thing(Campfire(spot[0], spot[1], world._thing_id()))
            msg += ", and lay a ring of stones with wood in front (E on it to light it)"
        else:
            msg += " (no clear spot for a fire here, under the trees)"
        return msg + ". E on the chair to sit.", "camp_pitch"

    def pack(self, world):
        for thing in (self.fire, self.chair):
            if thing is not None:
                world.remove_thing(thing)
        self.chair = self.fire = None
        self.log = None

    # --- the fire ---

    def tend_fire(self, world):
        """E on the fire. Returns (message, event)."""
        f = self.fire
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
        """Every frame: the fire burns (kept fed while you sit by it), weather puts it out, and
        the log watches. Returns a message, or None."""
        msg = None
        f = self.fire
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
