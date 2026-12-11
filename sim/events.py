"""Things that happen in the game, for whatever wants to react to them (sounds, for now).

Anything can announce a happening with `world.events.emit(kind, x, y, detail)`:

    world.events.emit("tree_fall", p.x, p.y, p.species.key)
    world.events.emit("journal_open")

  kind    what happened, a short name ("tree_fall", "sample", "step"...)
  x, y    where, in tiles (None for things that aren't anywhere: the journal opening)
  detail  optional: a word that narrows it down (the species, the form, the ground...).
          The sound table can have a sound for "sample:mushroom" and a general one for
          "sample"; the most specific one that exists is played.

The sim never waits for anyone to listen. Events are kept in a short queue that the sound
board empties every frame; when nothing listens (tests, warming up a new world) old ones
simply fall off the end.

Every kind the game emits is listed in KINDS (with what it means), so data/sounds.toml can be
checked against it.
"""
from collections import deque, namedtuple

Event = namedtuple("Event", "kind x y detail")

KINDS = {
    # you
    "step": "a footstep (detail: the ground: grass, trail, sand, snow, water, stone, leaves)",
    "sample": "you took a plant sample (detail: the plant's form)",
    "water_sample": "you filled a water jar",
    "dig": "you dug a root sample",
    "stones": "you laid stepping stones at a ford",
    "jam_clear": "you cleared a log jam",
    "pick_up": "you carried off trash the sea washed up",
    "cutting": "you planted a cutting on a bank",
    "camp_pitch": "you made camp (unfolded the chair, laid a fire ring)",
    "camp_pack": "you packed up your camp",
    "sit": "you sat down in your camp chair",
    "stand": "you got up out of the chair",
    "fire_light": "you lit your campfire",
    "fire_douse": "you put your campfire out",
    "fire_stick": "a stick put on the campfire (while you sit by it)",
    "marker_place": "you left a marker",
    "marker_take": "you picked a marker back up",
    "nothing": "E did nothing (too far, nothing there)",
    # the lab and the journal
    "study": "you studied your samples at the lab",
    "identified": "a new species identified (detail: species key)",
    "journal_open": "the journal opens",
    "journal_close": "the journal closes",
    "page": "a page turns in the journal",
    # the world
    "tree_fall": "a tree falls (detail: species key)",
    "fire_start": "a wildfire starts",
    "fire_out": "the fire is out",
    "thunder": "thunder after a lightning flash",
    "variety_found": "a new local variety is recognized (detail: species key)",
    "news": "the world has news (a storm rolls in, a flood...): the message line at the top",
    "new_day": "midnight: a new day starts",
    # the animals (sim/critters.py)
    "bird_flush": "a bird flies off in a hurry (detail: its kind)",
    "bird_alarm": "a bird gives its alarm call (detail: its kind)",
    "bird_song": "a bird sings (detail: its kind)",
    "mammal_alarm": "an animal scolds or gives an alarm (detail: its kind)",
    "mammal_flee": "an animal dashes off (detail: its kind)",
    "mammal_call": "an animal calls (a squirrel's rattle; detail: its kind)",
    "drum": "a woodpecker drums on dead wood in spring (detail: its kind)",
    "peck": "a woodpecker taps at bark for grubs (detail: its kind)",
    "strike": "a heron stabs at a fish (detail: its kind)",
    "catch": "a hunter catches its prey (detail: the hunter's kind)",
}


class Events:
    def __init__(self, keep=256):
        self.queue = deque(maxlen=keep)

    def emit(self, kind, x=None, y=None, detail=None):
        self.queue.append(Event(kind, x, y, detail))

    def drain(self):
        """Every event since the last call, oldest first."""
        out = list(self.queue)
        self.queue.clear()
        return out
