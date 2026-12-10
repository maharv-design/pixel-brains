"""Animals of the sea and the shore (PLAN.md, The beach and the sea), moment to moment: the
three ways they move that the land animals don't (sim/critters.py mixes this in).

  swim    - seals and porpoises live in the sea. They swim about and dive for fish (out of
            sight under the water, then up again for air). Seals haul out on the rocks and
            the beach to rest, and lollop back into the water if you come too close; a
            porpoise never leaves the sea and shows only as a fin rolling over.
  scuttle - shore crabs pick over the wet sand and rock at the water's edge and scuttle
            sideways into the water (or under a rock) when anything comes near. They come
            out as the tide goes down and hide while it's in.
  still   - sea stars sit in the tide pools, clinging to the rock, prying open mussels very
            slowly. You only see them when the tide is out.

The same brain (sim/critter_brain.py) picks forage, rest, flee or flock for them as for every
other animal; this is only how those choices look.
"""
import math

import numpy as np

from sim import critter_brain as B


class _Critters:
    """sim.critters, looked up when used (it imports this module as it loads)."""
    def __getattr__(self, name):
        import sim.critters
        return getattr(sim.critters, name)


C = _Critters()

DIVE = 4                       # pose: under the water (or under a rock): not drawn
SEA_MOVES = ("swim", "scuttle", "still")
SURFACE = {"seal": (2.0, 6.0), "porpoise": (0.8, 1.6)}      # seconds up for air...
UNDER = {"seal": (6.0, 18.0), "porpoise": (4.0, 9.0)}       # ...and down, diving for fish
WORDS = {
    "seal": {"rest_land": "hauled out on the shore, resting", "rest_sea": "bobbing upright in the water, dozing",
             "forage": "swimming, just its head showing", "dive": "diving for fish",
             "flee_land": "lolloping down to the water", "flee_sea": "slipping under the water",
             "swim": "swimming along"},
    "porpoise": {"rest_sea": "lying still at the surface", "forage": "rolling at the surface, fin showing",
                 "dive": "diving for fish", "flee_sea": "gone under, away from you", "swim": "swimming along"},
    "crab": {"rest": "tucked away under a rock", "forage": "picking over the wet sand and rock",
             "flee": "scuttling sideways for the water", "swim": "scuttling along sideways"},
    "seastar": {"rest": "clinging to the rock in a tide pool", "forage": "slowly prying open a mussel"},
}


def sea_behaviors(k):
    """Everything a sea or shore animal can be seen doing (for its journal page)."""
    words = WORDS.get(k.shape, {})
    out = list(dict.fromkeys(words.values()))
    for c in (k.calls or {}):
        out.append(C.call_behavior(k, c))
    return out


def _touching(mask):
    out = np.zeros_like(mask)
    out[1:] |= mask[:-1]
    out[:-1] |= mask[1:]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    return out & ~mask


class SeaLife:
    """Mixed into Critters."""

    def _sea_places(self):
        """Where the sea and shore animals go: the sea (and the open sea, for porpoises), the
        land at its edge (haul-outs, the strandline, a gull's roost), the water's edge for
        crabs, and the tide pools."""
        w = self.world
        t = w.terrain
        shore = w.shore
        self._sea = t.sea.copy()
        self._deep = shore.deep.copy()
        self._shoreline = shore.shoreline & ~w._thing_mask          # (not under a boulder)
        self._haulout = self._shoreline & shore.rock                 # seals like rock best
        self._edge_sea = t.sea & _touching(shore.shoreline)          # the first strip of sea
        self._crab_ground = (self._shoreline | (shore.rock & ~w._thing_mask))
        self._sea_edge_sand = self._shoreline & ~shore.rock                # wet sand the waves run up
        # ...and the sand the tide leaves bare below it (the first two strips of sea), away
        # from the rocks: where the sanderlings run after the waves.
        first = self._edge_sea & ~_touching(shore.rock)
        self._swash_sand = self._sea_edge_sand | first | (t.sea & _touching(first) & ~self._edge_sea)
        self._pools = shore.pool.copy()
        n = self.h * self.w

        def per_cell(mask):
            y, x = np.nonzero(mask)
            return np.bincount((y // C.CELL) * self.w + x // C.CELL, minlength=n).reshape(self.h, self.w)
        self._sea_per_cell = per_cell(self._sea)
        self._deep_per_cell = per_cell(self._deep)
        self._shoreline_per_cell = per_cell(self._shoreline)
        self._pool_per_cell = per_cell(self._pools)
        self._crab_per_cell = per_cell(self._crab_ground)

    def _shore_food(self, f, n):
        """Food from the sea and shore per patch: fish out at sea, shellfish along the shore
        (and sand hoppers under the kelp)."""
        shore = self.world.shore
        y, x = np.nonzero(shore.seafish if f == C.SEAFISH else shore.shellfish)
        a = shore.seafish if f == C.SEAFISH else shore.shellfish
        made = np.bincount((y // C.CELL) * self.w + x // C.CELL, a[y, x], n).reshape(self.h, self.w)
        if f == C.SHELLFISH:
            made = made + 0.3 * shore.kelp_near(self.w, self.h, C.CELL)
        else:                                          # (more after an upwelling: sim/ocean.py)
            ocean = getattr(self.world, "ocean", None)
            made = made * (ocean.richness if ocean is not None and ocean.has_sea else 1.0)
        return made

    def _sea_home(self, k):
        """Patches a sea or shore animal could live in."""
        if k.moves == "swim":
            if k.roost == "sea":
                return self._deep_per_cell > 0
            near = C._box((self._shoreline_per_cell > 0).astype(np.float32), 2) > 0
            return (self._sea_per_cell > 0) & near
        if k.moves == "still":
            return self._pool_per_cell > 0
        return self._crab_per_cell > 0

    # --- placing ---

    def _settle_sea(self, s, k):
        """Where the daily schedule leaves it: a seal hauled out or in the sea near home, a
        crab at the water's edge, a sea star in its pool."""
        hx, hy = float(self.hx[s]), float(self.hy[s])
        if k.moves == "still":
            spot = self.water_spot(hx, hy, 6, self._pools)
            if spot:
                self.hx[s], self.hy[s] = spot                  # (a sea star's pool is its home)
        elif k.moves == "scuttle":
            spot = self.water_spot(hx, hy, 6, self._crab_ground)
        else:
            out = k.roost == "shore" and self.off_hours(s)
            spot = self.water_spot(hx, hy, 8, self._haulout if out else (self._deep if k.roost == "sea" else self._sea)) \
                or self.water_spot(hx, hy, 8, self._sea)
        if spot:
            self.x[s], self.y[s] = spot
        else:
            self.x[s], self.y[s] = hx, hy
        self.mode[s], self.perch[s], self.alt[s], self.ox[s] = C.GROUND, -1, 0.0, 0.0
        self.pose[s] = C.SIT
        self.hop[s] = self.rng.uniform(0.5, 3.0)

    # --- choosing ---

    def _in_sea(self, s):
        ix = min(self._sea.shape[1] - 1, max(0, int(self.x[s])))
        iy = min(self._sea.shape[0] - 1, max(0, int(self.y[s])))
        return bool(self._sea[iy, ix])

    def _start_sea(self, s, k, choice, player, senses, now):
        x, y = float(self.x[s]), float(self.y[s])
        if k.moves == "still":
            self.timer[s] = self.rng.uniform(8.0, 20.0)       # a sea star stays where it is
            return
        self.timer[s] = self.rng.uniform(4.0, 10.0)
        if k.moves == "scuttle":
            if choice == B.FLEE:
                spot = self.water_spot(x, y, 3, self._edge_sea) or self.water_spot(x, y, 3, self._pools)
                if spot:
                    self._sea_go(s, spot)
                return
            if choice == B.REST or self.off_hours(s):
                self.pose[s] = DIVE                            # under a rock
                self.mode[s] = C.GROUND
                return
            spot = self.water_spot(x, y, 3, self._crab_ground)
            if spot:
                self._sea_go(s, spot)
            return
        # Swimmers.
        in_sea = self._in_sea(s)
        if choice == B.FLEE:
            tx_, ty_ = self._threat_xy(s, player)
            fx, fy = x - tx_, y - ty_
            n = math.hypot(fx, fy) or 1.0
            if not in_sea:                                     # into the water first
                spot = self.water_spot(x, y, 3, self._sea) or self.water_spot(x, y, 6, self._sea)
            else:
                far = self.rng.uniform(6, 10)
                spot = self.water_spot(x + fx / n * far, y + fy / n * far, 3, self._sea)
            if spot:
                self._sea_go(s, spot)
            self.timer[s] = self.rng.uniform(6.0, 12.0)
            return
        if (choice in (B.REST, B.FLOCK) or self.off_hours(s)) and k.roost == "shore":
            if not in_sea and self.rng.random() < 0.9:
                return                                         # hauled out already: stay put
            spot = None
            if choice == B.FLOCK:                              # where the others are hauled out
                kin = self.living()
                kin = kin[(self.kind[kin] == self.kind[s]) & self.realized[kin] & (kin != s)]
                if len(kin):
                    o = int(kin[int(np.argmin(np.hypot(self.x[kin] - x, self.y[kin] - y)))])
                    spot = self.water_spot(float(self.x[o]), float(self.y[o]), 2, self._haulout)
            spot = spot or self.water_spot(x, y, 6, self._haulout) or self.water_spot(x, y, 6, self._shoreline)
            if spot:
                self._sea_go(s, spot)
            return
        if choice == B.REST or self.off_hours(s):
            self.pose[s] = C.SIT                               # at the surface, still
            return
        mask = self._deep if k.roost == "sea" else self._sea
        spot = self.water_spot(x, y, 6, mask) or self.water_spot(x, y, 8, self._sea)
        if spot:
            self._sea_go(s, spot)

    def _sea_go(self, s, spot):
        self.tx[s], self.ty[s] = spot
        self.talt[s] = self.tox[s] = 0.0
        self.perch[s] = -1
        self.mode[s] = C.FLY                                    # (on the move)
        self.sx[s], self.sy[s] = self.x[s], self.y[s]
        self.dist[s] = max(0.3, math.hypot(self.tx[s] - self.x[s], self.ty[s] - self.y[s]))
        self.prog[s] = 0.0
        if (self.tx[s] - self.x[s]) - (self.ty[s] - self.y[s]) != 0:
            self.facing[s] = 1 if (self.tx[s] - self.x[s]) - (self.ty[s] - self.y[s]) > 0 else -1

    # --- moving ---

    def _move_sea(self, s, k, dt, gdt):
        self.alt[s] = 0.0
        if k.moves == "still":
            self.pose[s] = C.SIT
            if self.act[s] == B.FORAGE:
                self._eat(s, k, gdt)
            return
        fleeing = self.act[s] == B.FLEE
        if self.mode[s] == C.FLY:                              # on the way somewhere
            speed = k.run_speed if fleeing else k.hop_speed
            self.prog[s] = min(1.0, self.prog[s] + dt * speed / self.dist[s])
            u = float(self.prog[s])
            self.x[s] = self.sx[s] + (self.tx[s] - self.sx[s]) * u
            self.y[s] = self.sy[s] + (self.ty[s] - self.sy[s]) * u
            in_sea = self._in_sea(s)
            if k.moves == "swim":
                self.pose[s] = DIVE if fleeing and in_sea else C.RUN
            else:
                self.pose[s] = C.RUN
            if u >= 1:
                self.mode[s] = C.GROUND
                if k.moves == "scuttle" and (in_sea or self._pools[int(self.y[s]), int(self.x[s])]):
                    self.pose[s] = DIVE                         # gone into the water
                elif k.moves == "swim" and in_sea and fleeing:
                    self.pose[s] = DIVE
                    self.hop[s] = self.rng.uniform(8.0, 16.0)   # stays down a good while
                else:
                    self.pose[s] = C.SIT
            return
        if self.act[s] in (B.FORAGE, B.FLOCK):
            self._eat(s, k, gdt)
        self.hop[s] -= dt
        if k.moves == "scuttle":
            if self.pose[s] == DIVE:
                if self.hop[s] <= 0 and self.act[s] == B.FORAGE and not self.off_hours(s):
                    spot = self.water_spot(float(self.x[s]), float(self.y[s]), 2, self._crab_ground)
                    if spot:
                        self._sea_go(s, spot)                   # out again
                return
            if self.hop[s] <= 0:                               # a few steps sideways, a pause
                a = self.rng.uniform(0, 2 * math.pi)
                step = self.rng.uniform(0.1, 0.35) * k.hop_speed
                nx, ny = self.x[s] + math.cos(a) * step, self.y[s] + math.sin(a) * step
                ix, iy = int(nx), int(ny)
                if 0 <= iy < self._crab_ground.shape[0] and 0 <= ix < self._crab_ground.shape[1] \
                        and self._crab_ground[iy, ix]:
                    self.x[s], self.y[s] = nx, ny
                self.hop[s] = self.rng.uniform(0.6, 2.2)
            return
        # A swimmer, staying put: up for air and down for fish (foraging), or resting.
        in_sea = self._in_sea(s)
        if not in_sea:
            self.pose[s] = C.SIT                               # hauled out
            if self.rng.random() < dt * 0.02:
                self.world.events.emit("mammal_call", float(self.x[s]), float(self.y[s]), k.key)   # a grunt
            return
        if self.act[s] == B.REST and self.pose[s] != DIVE:
            return
        if self.hop[s] <= 0:
            if self.pose[s] == DIVE:
                self.pose[s] = C.SIT
                self.hop[s] = self.rng.uniform(*SURFACE.get(k.shape, (2.0, 5.0)))
                if k.shape == "porpoise":                      # a sharp puff of breath
                    self.world.events.emit("mammal_call", float(self.x[s]), float(self.y[s]), k.key)
                a = self.rng.uniform(0, 2 * math.pi)            # comes up a little way off
                nx, ny = self.x[s] + math.cos(a) * 1.5, self.y[s] + math.sin(a) * 1.5
                ix, iy = int(nx), int(ny)
                if 0 <= iy < self._sea.shape[0] and 0 <= ix < self._sea.shape[1] and self._sea[iy, ix]:
                    self.x[s], self.y[s] = nx, ny
            else:
                self.pose[s] = DIVE
                self.hop[s] = self.rng.uniform(*UNDER.get(k.shape, (5.0, 12.0)))

    # --- for the inspector ---

    def _sea_doing(self, s, k):
        words = WORDS.get(k.shape, {})
        a = int(self.act[s])
        if k.moves == "still":
            return words.get("forage" if a == B.FORAGE else "rest", "")
        if k.moves == "scuttle":
            if self.mode[s] == C.FLY:
                return words["flee"] if a == B.FLEE else words["swim"]
            return words["rest"] if self.pose[s] == DIVE else words["forage"]
        in_sea = self._in_sea(s)
        if self.mode[s] == C.FLY:
            if a == B.FLEE:
                return words.get("flee_sea" if in_sea else "flee_land", words["swim"])
            return words["swim"]
        if not in_sea:
            return words.get("rest_land", words.get("rest_sea", ""))
        if self.pose[s] == DIVE:
            return words["dive"]
        return words["forage"] if a in (B.FORAGE, B.FLOCK) else words.get("rest_sea", words["forage"])
