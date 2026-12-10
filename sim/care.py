"""What E does out in the field, depending on what you point at: take a plant sample, fill a
water jar, lay stepping stones at a ford, clear a log jam, or plant a cutting on a bare bank.

`use()` returns (message to show, hours it took)."""
import math

from sim.journal import REACH, WaterSample, forage_target

from sim.species import SPECIES

# Bank plants you can plant once you've identified them, and what you plant ("cutting" in
# their species data).
CUTTINGS = {k: sp.cutting for k, sp in SPECIES.items() if sp.cutting}
HOURS_STONES = 3
HOURS_JAM = 2
HOURS_CUTTING = 1


def tile_reach(player, tx, ty):
    return math.hypot(player.x - (tx + 0.5), player.y - (ty + 0.5)) <= REACH + 0.5


def bank_tile(world, tx, ty):
    """Bare dry ground right beside fresh water, with room for a plant?"""
    t = world.terrain
    if t.is_water[ty, tx] or world.grid[ty][tx] is not None or world.things[ty][tx] is not None:
        return False
    if world.trails.on_trail[ty, tx] or t.rocks[ty, tx] or t.wall[ty, tx]:
        return False
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            x, y = tx + dx, ty + dy
            if world.in_bounds(x, y) and t.is_water[y, x] and not t.sea[y, x]:
                return True
    return False


def best_cutting(world, journal, tx, ty):
    """The identified bank plant that would do best here, or None."""
    best, score = None, 0.0
    for key in CUTTINGS:
        if key not in world.sp_index or not journal.known(key):
            continue
        sp = world.species_list[world.sp_index[key]]
        s = world.suitability(sp, tx, ty)
        if s > score:
            best, score = sp, s
    return best


def use(world, journal, player, pointed, tile, date):
    """What E does: returns (message, hours), and tells world.events what happened (for sound)."""
    before = len(journal.backpack)
    msg, hours, event = _use(world, journal, player, pointed, tile, date)
    if event is None:                     # a sample: did one go in the backpack?
        event = ("nothing",) if len(journal.backpack) == before else None
        if event is None:
            last = journal.backpack[-1]
            x, y = last.tile
            event = (("water_sample", x, y) if isinstance(last, WaterSample)
                     else ("sample", x, y, world.species_list[world.sp_index[last.key]].form))
    world.events.emit(*event)
    return msg, hours


def _use(world, journal, player, pointed, tile, date):
    """(message, hours, event): event is (kind, x, y) for sound, or None after a sample attempt."""
    if getattr(pointed, "critter", False):
        return (f"You can't take a sample of an animal: hold Q to watch the {world.critters.looks(pointed.slot)}, "
                "or C to record a call you hear"), 0, ("nothing",)
    if getattr(pointed, "sign", False):
        from sim.fieldwork import take_sign
        msg, event = take_sign(world, journal, player, pointed, date)
        return msg, 0, (event, pointed.x, pointed.y) if event != "nothing" else ("nothing",)
    if getattr(pointed, "wrack", False):
        if not tile_reach(player, pointed.x, pointed.y):
            return "Too far away: walk closer", 0, ("nothing",)
        if not pointed.litter:
            return f"You turn over the {pointed.name().lower()} and leave it where the sea put it", 0, ("nothing",)
        world.shore.carry_off(pointed.x, pointed.y)
        n = world.shore.litter_found
        return (f"You carry off the {pointed.name().lower()} ({n} piece{'s' if n != 1 else ''} of trash "
                f"cleared off the beaches so far)"), 0, ("pick_up", pointed.x, pointed.y)
    # A plant (or a fungus in season) under the mouse: take a sample, as before.
    if pointed is not None and getattr(pointed, "species", None) is not None:
        target, why = forage_target(world, player, pointed)
        return (journal.take(world, target, date) if target else why), 0, None
    if pointed is not None and getattr(pointed, "kind", "") == "jam":
        if not tile_reach(player, pointed.x, pointed.y):
            return "Too far away: walk closer to the log jam", 0, ("nothing",)
        world.waters.clear_jam(pointed)
        return (f"{HOURS_JAM} hours of hauling: the jam's gone and the creek runs free "
                "(the pool behind it will fill in)"), HOURS_JAM, ("jam_clear", pointed.x, pointed.y)
    if pointed is not None and getattr(pointed, "kind", "") == "stones":
        return "Stepping stones: the crossing stays clear, and you keep your feet dry", 0, ("nothing",)
    if tile is None:
        return "Point at a plant to sample it, or at water to fill a sample jar", 0, ("nothing",)
    tx, ty = tile
    if not tile_reach(player, tx, ty):
        return "Too far away: walk closer", 0, ("nothing",)
    t = world.terrain
    if world.waters.is_ford(tx, ty) and world.things[ty][tx] is None:
        world.waters.lay_stones(tx, ty, date)
        return (f"{HOURS_STONES} hours hauling flat stones: the ford won't stir up mud now, "
                "and you can cross dry-footed"), HOURS_STONES, ("stones", tx, ty)
    if t.is_water[ty, tx]:
        return journal.take_water(world, tx, ty, date), 0, None
    if bank_tile(world, tx, ty):
        sp = best_cutting(world, journal, tx, ty)
        if sp is None:
            known = any(journal.known(k) for k in CUTTINGS)
            return ("None of the bank plants you know would take here" if known else
                    "Bare bank: identify a willow, dogwood or sedge and you could plant cuttings to hold it"), 0, ("nothing",)
        world.add_plant(sp, tx, ty, age=max(1, sp.mature_age // 4))
        return f"You plant {CUTTINGS[sp.key]}: its roots will hold the bank", HOURS_CUTTING, ("cutting", tx, ty)
    return "Point at a plant to sample it, or at water to fill a sample jar", 0, ("nothing",)
