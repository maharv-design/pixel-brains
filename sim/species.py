"""Plant species: just data. Each one is a set of numbers that its rules and its art read from.

A seed sprouts best where the soil, moisture, temperature and light all suit its species. That is
all it takes for biomes to fill up with "their" plants: nobody places pines on mountains,
pine seeds just only manage to sprout where it's cold enough.

These are placeholders, to be replaced with carefully chosen real-ish species later.
Later (evolution), each plant will carry its own copy of these numbers and they'll mutate.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Species:
    key: str
    name: str
    form: str            # how it's drawn: grass, sedge, flower, bush, tree, conifer, reed, fern,
                         # cushion, lily (floating pads), emergent (leafy water plants), mushroom
    size: int            # footprint when mature: 1 = one tile, 2 = a 2x2 block of tiles
    height: int          # a taller plant's seed can take over a tile from a shorter plant
    mature_age: int      # days until it can make seeds
    lifespan: tuple      # (shortest, longest) life in days
    seed_chance: float   # chance per day, once mature, to drop seeds
    seeds: int           # seeds per drop
    seed_range: int      # how far seeds land, in tiles
    soil: float          # favorite soil richness, 0 (poor) .. 1 (rich)
    water: float         # favorite moisture, 0 (dry) .. 1 (wet)
    temp: float          # favorite temperature, degrees C
    temp_range: float    # how many degrees away from its favorite it can still sprout
    shade: float         # shade tolerance, 0 (needs full sun) .. 1 (happy under a dense canopy)
    leaf_color: tuple
    flower_color: tuple = None   # flowers, or berries for bushes
    aquatic: bool = False        # can grow in shallow water as well as on wet ground (reeds)
    deep: bool = False           # aquatic and can also stand a level deeper than the shallows (bulrush)
    clear: float = 0.0           # water plants: +1 needs clear water (lilies), -1 thrives in muddy, rich water
    floating: bool = False       # only grows in lakes, rooted on the bottom, leaves on the water
                                 # (water lilies): one level deeper than the shallows, where
                                 # reeds can't reach, but not out in the deep middle
    bark_color: tuple = None     # trees: trunk color (default brown)
    crown: str = "round"         # trees: "round", "cloud" (oak: lumpy clumps), "oval" (maple: tall,
                                 # leafy texture), "narrow" (aspen), "weeping" (willow);
                                 # "gnarled" (juniper: twisted trunk, clumpy evergreen foliage);
                                 # conifers: "round" (a plain cone), "ponderosa" (pine: conical when
                                 # young, an open crown of tufts on a tall bare trunk when grown),
                                 # "spire" (spruce: narrow, drooping tiers);
                                 # bushes: "round", "spreading" (low mat), "arching" (canes), "stems";
                                 # emergent: "heart" (pickerelweed), "arrow" (arrowhead), "rush" (bulrush);
                                 # mushrooms: "agaric" (cap on a stalk), "funnel", "bracket" (on wood);
                                 # flowers: "round" (a few stems with a flower each), "spike" (fireweed);
                                 # grasses: "round" (a sod carpet), "short" (low sod), "bunch" (a tuft),
                                 # "tall", "turkeyfoot" (tall with 3-pronged heads), "plume"
    leaves: str = "herb"         # through the year: "deciduous" (autumn colors, bare in winter),
                                 # "herb" (goes straw-colored in winter), "dieback" (gone in winter),
                                 # "evergreen", or "fungus" (only shows when fruiting, in autumn)
    fall_color: tuple = None     # deciduous: autumn leaf color
    bloom: str = "summer"        # when its flowers show: "summer", "spring" (marsh marigold: early,
                                 # then just leaves) or "autumn" (rabbitbrush);
                                 # a fungus with "spring" fruits in spring instead of autumn (morel)
    annual: bool = False         # lives a single season: comes up in spring, flowers, seeds and dies
                                 # with the first frosts (its seeds wait in the soil over winter)
    bank: int = 0                # days its seeds can wait in the soil (the seed bank); 0 = they don't
    # Fungi: no light needed, and most can't live alone. Mycorrhizal ones live on the roots of
    # their host trees (and die if the trees are gone); wood rotters live in fallen logs
    # (and make them rot faster). Hosts are species keys, or "log".
    fungus: bool = False
    hosts: tuple = ()
    # Salt spray near the sea: 0 = can't take it at all (most plants), up to 1 = lives right in
    # the dunes. Plants with salt >= 0.6 are seaside specialists and only grow near the sea.
    salt: float = 0.0


SPECIES = {s.key: s for s in [
    # --- meadow ---
    Species(key="grass", name="Meadow Grass", form="grass", size=1, height=1,
            mature_age=20, lifespan=(150, 300), seed_chance=0.12, seeds=1, seed_range=1,
            soil=0.7, water=0.45, temp=16, temp_range=10, shade=0.2, leaf_color=(108, 148, 72), bank=120),
    Species(key="wildflower", name="Wildflower", form="flower", size=1, height=2,
            mature_age=25, lifespan=(60, 120), seed_chance=0.08, seeds=2, seed_range=4,
            soil=0.35, water=0.35, temp=16, temp_range=9, shade=0.25, leaf_color=(86, 128, 72), flower_color=(226, 128, 186), annual=True, bank=360),
    # Annuals: one season each. Most years they come back from the seeds waiting in the soil,
    # and after a fire, a flood or in a gap they flush up in masses.
    Species(key="sunflower", name="Common Sunflower", form="flower", size=1, height=2,
            mature_age=35, lifespan=(90, 120), seed_chance=0.06, seeds=3, seed_range=3,
            soil=0.5, water=0.3, temp=18, temp_range=9, shade=0.1, leaf_color=(96, 136, 60),
            flower_color=(242, 196, 40), annual=True, bank=360),
    Species(key="bluemary", name="Blue-eyed Mary", form="flower", size=1, height=1,
            mature_age=15, lifespan=(40, 80), seed_chance=0.1, seeds=2, seed_range=2,
            soil=0.4, water=0.45, temp=12, temp_range=9, shade=0.5, leaf_color=(92, 130, 80),
            flower_color=(110, 122, 214), bloom="spring", annual=True, bank=360),
    # Fireweed: a fire follower. Its fluffy seeds blow in from far away and take on fresh ash;
    # tall magenta spikes cover a burn for a few years, then fade as shrubs and trees shade it.
    Species(key="fireweed", name="Fireweed", form="flower", size=1, height=2,
            mature_age=40, lifespan=(300, 700), seed_chance=0.06, seeds=3, seed_range=8,
            soil=0.5, water=0.5, temp=10, temp_range=10, shade=0.15, leaf_color=(74, 112, 64),
            flower_color=(214, 72, 160), crown="spike", leaves="dieback", bank=240),
    Species(key="bush", name="Berry Bush", form="bush", size=1, height=3,
            mature_age=120, lifespan=(600, 1200), seed_chance=0.015, seeds=1, seed_range=3,
            soil=0.5, water=0.5, temp=14, temp_range=9, shade=0.5, leaf_color=(66, 108, 64), flower_color=(196, 52, 66),
            leaves="deciduous", fall_color=(176, 64, 48)),
    # Woods' rose: a thorny thicket of arching canes at meadow and forest edges, pink in summer.
    Species(key="rose", name="Woods' Rose", form="bush", size=1, height=3,
            mature_age=90, lifespan=(500, 1200), seed_chance=0.013, seeds=1, seed_range=3,
            soil=0.5, water=0.45, temp=13, temp_range=8, shade=0.35, leaf_color=(84, 124, 64),
            flower_color=(234, 122, 152), crown="arching", leaves="deciduous", fall_color=(172, 82, 56)),
    # --- broadleaf forest ---
    Species(key="oak", name="Oak Tree", form="tree", size=2, height=5,
            mature_age=400, lifespan=(2500, 5000), seed_chance=0.012, seeds=1, seed_range=5,
            soil=0.75, water=0.65, temp=15, temp_range=8, shade=0.6, leaf_color=(74, 118, 60),
            crown="cloud", leaves="deciduous", fall_color=(170, 104, 44)),
    # Bracken spreads mostly by underground runners: frequent, short-range "seeds" stand in for that.
    Species(key="fern", name="Bracken Fern", form="fern", size=1, height=2,
            mature_age=40, lifespan=(250, 500), seed_chance=0.07, seeds=1, seed_range=2,
            soil=0.7, water=0.72, temp=12, temp_range=7, shade=0.9, leaf_color=(82, 132, 58)),
    # --- wetland ---
    Species(key="cattail", name="Cattail", form="reed", size=1, height=2,
            mature_age=50, lifespan=(400, 900), seed_chance=0.06, seeds=1, seed_range=2,
            soil=0.7, water=0.95, temp=15, temp_range=11, shade=0.1, leaf_color=(104, 132, 66),
            flower_color=(110, 74, 44), aquatic=True, clear=-0.7),
    # --- dry scrub ---
    Species(key="bunchgrass", name="Bunchgrass", form="grass", size=1, height=1,
            mature_age=30, lifespan=(200, 400), seed_chance=0.08, seeds=1, seed_range=2,
            soil=0.15, water=0.2, temp=17, temp_range=12, shade=0.1, leaf_color=(176, 160, 92),
            flower_color=(196, 178, 118), crown="bunch"),
    Species(key="sage", name="Sagebrush", form="bush", size=1, height=3,
            mature_age=150, lifespan=(800, 1600), seed_chance=0.022, seeds=1, seed_range=3,
            soil=0.15, water=0.15, temp=17, temp_range=11, shade=0.15, leaf_color=(128, 146, 122),
            leaves="evergreen"),
    # Rubber rabbitbrush: gray-green, and it blooms bright yellow in autumn when the rest is done.
    Species(key="rabbitbrush", name="Rubber Rabbitbrush", form="bush", size=1, height=3,
            mature_age=80, lifespan=(600, 1400), seed_chance=0.016, seeds=1, seed_range=5,
            soil=0.15, water=0.12, temp=15, temp_range=11, shade=0.1, leaf_color=(146, 160, 132),
            flower_color=(228, 198, 60), leaves="evergreen", bloom="autumn"),
    # --- cool slopes, between broadleaf and conifer forest ---
    # Quaking aspen: a fast-growing, short-lived pioneer with white bark and a narrow crown.
    # Real aspens spread mostly by root suckers, so seeds landing close by (short range, often)
    # stand in for that and it grows in groves.
    Species(key="aspen", name="Quaking Aspen", form="tree", size=1, height=5,
            mature_age=200, lifespan=(1200, 2400), seed_chance=0.02, seeds=1, seed_range=2,
            soil=0.5, water=0.6, temp=8, temp_range=7, shade=0.15, leaf_color=(128, 160, 70),
            bark_color=(214, 210, 196), crown="narrow", leaves="deciduous", fall_color=(232, 190, 56)),
    # --- conifer forest ---
    Species(key="pine", name="Pine Tree", form="conifer", size=1, height=5,
            mature_age=350, lifespan=(2000, 4500), seed_chance=0.015, seeds=1, seed_range=4,
            soil=0.35, water=0.45, temp=4, temp_range=7, shade=0.3, leaf_color=(48, 92, 64),
            bark_color=(150, 94, 58), crown="ponderosa", leaves="evergreen"),
    # --- alpine ---
    Species(key="cushion", name="Moss Campion", form="cushion", size=1, height=1,
            mature_age=60, lifespan=(500, 1200), seed_chance=0.05, seeds=1, seed_range=2,
            soil=0.15, water=0.4, temp=-1, temp_range=6, shade=0.05, leaf_color=(96, 130, 74), flower_color=(214, 120, 178),
            leaves="evergreen"),
    Species(key="spruce", name="Engelmann Spruce", form="conifer", size=1, height=5,
            mature_age=450, lifespan=(3500, 7000), seed_chance=0.012, seeds=1, seed_range=4,
            soil=0.35, water=0.6, temp=2, temp_range=7, shade=0.75, leaf_color=(54, 88, 88),
            crown="spire", leaves="evergreen"),
    # --- more trees ---
    # Sugar maple: the shade-lover among the broadleaf trees. Its seedlings wait for years under
    # other trees, so old broadleaf forests slowly turn to maple. Brilliant red in autumn.
    Species(key="maple", name="Sugar Maple", form="tree", size=1, height=5,
            mature_age=450, lifespan=(3000, 6000), seed_chance=0.01, seeds=1, seed_range=5,
            soil=0.65, water=0.55, temp=11, temp_range=8, shade=0.85, leaf_color=(78, 124, 58),
            crown="oval", leaves="deciduous", fall_color=(206, 70, 40)),
    # Willow: fast, short-lived, sun-hungry, along lakes and rivers. Its fluffy seeds fly far
    # but only take on wet bare ground.
    Species(key="willow", name="Black Willow", form="tree", size=1, height=5,
            mature_age=200, lifespan=(1200, 2600), seed_chance=0.025, seeds=1, seed_range=6,
            soil=0.5, water=0.88, temp=13, temp_range=10, shade=0.15, leaf_color=(132, 158, 82),
            bark_color=(112, 98, 78), crown="weeping", leaves="deciduous", fall_color=(196, 184, 82)),
    # Rocky Mountain juniper: a small, gnarled, very slow and very old conifer of dry slopes.
    # Not a spire like a pine: a twisted, often forked trunk with shreddy red-brown bark and
    # lumpy clumps of scaly blue-green foliage. Birds eat its blue berries and drop the seeds far away.
    Species(key="juniper", name="Rocky Mtn Juniper", form="tree", size=1, height=4,
            mature_age=300, lifespan=(3000, 7000), seed_chance=0.006, seeds=1, seed_range=6,
            soil=0.15, water=0.15, temp=12, temp_range=9, shade=0.2, leaf_color=(76, 106, 86),
            flower_color=(104, 116, 168), bark_color=(128, 94, 76), crown="gnarled", leaves="evergreen"),
    # Common juniper: the bush version, a low spreading mat of prickly blue-green needles,
    # from open conifer forest up to above the treeline.
    Species(key="cjuniper", name="Common Juniper", form="bush", size=1, height=2,
            mature_age=150, lifespan=(2000, 5000), seed_chance=0.006, seeds=1, seed_range=5,
            soil=0.2, water=0.35, temp=3, temp_range=9, shade=0.35, leaf_color=(82, 114, 100),
            flower_color=(92, 108, 162), crown="spreading", leaves="evergreen"),
    # --- water plants ---
    # Red-osier dogwood: thickets on wet ground; its bright red stems stand out all winter.
    Species(key="dogwood", name="Red-osier Dogwood", form="bush", size=1, height=3,
            mature_age=100, lifespan=(800, 1600), seed_chance=0.018, seeds=1, seed_range=4,
            soil=0.55, water=0.8, temp=10, temp_range=10, shade=0.45, leaf_color=(74, 116, 60),
            flower_color=(236, 236, 224), bark_color=(176, 46, 40), crown="stems",
            leaves="deciduous", fall_color=(150, 50, 64)),
    Species(key="lily", name="White Water Lily", form="lily", size=1, height=1,
            mature_age=40, lifespan=(600, 1500), seed_chance=0.04, seeds=1, seed_range=2,
            soil=0.65, water=1.0, temp=18, temp_range=9, shade=0.1, leaf_color=(70, 128, 70),
            flower_color=(246, 240, 232), floating=True, leaves="dieback", clear=1.0),
    # Yellow pond-lily (spatterdock): bigger, coarser pads and yellow cup flowers; the lily of
    # cold mountain lakes, happy on poorer bottoms than the white one.
    Species(key="pondlily", name="Yellow Pond-lily", form="lily", size=1, height=1,
            mature_age=50, lifespan=(800, 2000), seed_chance=0.03, seeds=1, seed_range=2,
            soil=0.4, water=1.0, temp=14, temp_range=9, shade=0.1, leaf_color=(84, 122, 58),
            flower_color=(238, 196, 52), floating=True, leaves="dieback", clear=0.5),
    # Pickerelweed: glossy heart-shaped leaves on stalks and spikes of purple flowers, in the
    # warm, mucky shallows.
    Species(key="pickerel", name="Pickerelweed", form="emergent", size=1, height=2,
            mature_age=40, lifespan=(500, 1100), seed_chance=0.04, seeds=1, seed_range=2,
            soil=0.55, water=0.95, temp=16, temp_range=8, shade=0.2, leaf_color=(70, 130, 74),
            flower_color=(126, 96, 196), crown="heart", aquatic=True, leaves="dieback", clear=-0.4),
    # Broadleaf arrowhead: arrow-shaped leaves and white three-petaled flowers, on firmer,
    # sandier shallows and wet mud than cattails like.
    Species(key="arrowhead", name="Broadleaf Arrowhead", form="emergent", size=1, height=2,
            mature_age=35, lifespan=(400, 900), seed_chance=0.04, seeds=1, seed_range=2,
            soil=0.35, water=0.92, temp=13, temp_range=10, shade=0.25, leaf_color=(88, 140, 72),
            flower_color=(244, 244, 236), crown="arrow", aquatic=True, leaves="dieback", clear=0.3),
    # Hardstem bulrush: dark green round stems, no leaves to speak of, brown spikelets near the
    # top. Stands out in deeper water than cattails and on firm sand and gravel bottoms.
    Species(key="bulrush", name="Hardstem Bulrush", form="emergent", size=1, height=2,
            mature_age=50, lifespan=(600, 1400), seed_chance=0.025, seeds=1, seed_range=2,
            soil=0.25, water=1.0, temp=11, temp_range=11, shade=0.15, leaf_color=(58, 96, 62),
            flower_color=(120, 88, 56), crown="rush", aquatic=True, deep=True, clear=0.8),
    # Sedges look like grass but have triangular stems; water sedge makes tussocks in marshes.
    Species(key="sedge", name="Water Sedge", form="sedge", size=1, height=1,
            mature_age=30, lifespan=(400, 900), seed_chance=0.07, seeds=1, seed_range=1,
            soil=0.45, water=0.82, temp=10, temp_range=11, shade=0.3, leaf_color=(96, 126, 64),
            flower_color=(112, 92, 56), aquatic=True),
    Species(key="marigold", name="Marsh Marigold", form="flower", size=1, height=2,
            mature_age=30, lifespan=(300, 700), seed_chance=0.05, seeds=2, seed_range=2,
            soil=0.5, water=0.88, temp=8, temp_range=9, shade=0.4, leaf_color=(64, 120, 58),
            flower_color=(250, 206, 40), aquatic=True, bloom="spring"),
    # --- the plains (rolling grassland east of the mountains, like eastern Montana) ---
    # Western wheatgrass: Montana's state grass, blue-green, spreading by runners into a sod.
    Species(key="wheatgrass", name="Western Wheatgrass", form="grass", size=1, height=1,
            mature_age=35, lifespan=(400, 900), seed_chance=0.06, seeds=1, seed_range=2,
            soil=0.45, water=0.28, temp=12, temp_range=10, shade=0.1, leaf_color=(122, 152, 138),
            flower_color=(176, 170, 120), crown="round"),
    Species(key="needlegrass", name="Needle-and-Thread", form="grass", size=1, height=1,
            mature_age=40, lifespan=(400, 900), seed_chance=0.05, seeds=1, seed_range=3,
            soil=0.3, water=0.2, temp=13, temp_range=10, shade=0.1, leaf_color=(168, 166, 108),
            flower_color=(214, 206, 160), crown="plume"),
    Species(key="junegrass", name="Prairie Junegrass", form="grass", size=1, height=1,
            mature_age=30, lifespan=(300, 700), seed_chance=0.06, seeds=1, seed_range=2,
            soil=0.35, water=0.25, temp=11, temp_range=11, shade=0.15, leaf_color=(138, 160, 100),
            flower_color=(190, 186, 130), crown="bunch"),
    Species(key="coneflower", name="Purple Coneflower", form="flower", size=1, height=2,
            mature_age=60, lifespan=(500, 1200), seed_chance=0.015, seeds=1, seed_range=3,
            soil=0.4, water=0.25, temp=14, temp_range=10, shade=0.1, leaf_color=(108, 128, 80),
            flower_color=(196, 112, 172)),
    # Plains prickly pear and soapweed yucca: the odd spiny clump on dry, gravelly knolls.
    Species(key="pricklypear", name="Plains Prickly Pear", form="cactus", size=1, height=2,
            mature_age=120, lifespan=(1500, 3000), seed_chance=0.004, seeds=1, seed_range=2,
            soil=0.15, water=0.12, temp=12, temp_range=10, shade=0.05, leaf_color=(112, 146, 84),
            flower_color=(240, 208, 70), crown="pads", leaves="evergreen"),
    Species(key="yucca", name="Soapweed Yucca", form="yucca", size=1, height=3,
            mature_age=300, lifespan=(3000, 6000), seed_chance=0.004, seeds=1, seed_range=3,
            soil=0.2, water=0.15, temp=12, temp_range=10, shade=0.05, leaf_color=(122, 142, 98),
            flower_color=(238, 232, 204), leaves="evergreen"),
    # --- the coast (sand and salt spray) ---
    Species(key="beachgrass", name="American Beachgrass", form="grass", size=1, height=1,
            mature_age=40, lifespan=(300, 800), seed_chance=0.06, seeds=1, seed_range=3,
            soil=0.05, water=0.3, temp=13, temp_range=12, shade=0.05, leaf_color=(158, 172, 106),
            flower_color=(204, 190, 124), crown="tall", salt=1.0),
    Species(key="beachpea", name="Beach Pea", form="flower", size=1, height=2,
            mature_age=50, lifespan=(300, 900), seed_chance=0.04, seeds=1, seed_range=3,
            soil=0.1, water=0.35, temp=13, temp_range=12, shade=0.1, leaf_color=(102, 142, 92),
            flower_color=(172, 104, 194), salt=0.9),
    Species(key="searose", name="Beach Rose", form="bush", size=1, height=3,
            mature_age=120, lifespan=(1200, 2500), seed_chance=0.02, seeds=1, seed_range=4,
            soil=0.15, water=0.4, temp=12, temp_range=11, shade=0.15, leaf_color=(76, 126, 66),
            flower_color=(228, 96, 152), crown="arching", leaves="deciduous", fall_color=(204, 152, 60),
            salt=0.8),
    Species(key="shorepine", name="Shore Pine", form="conifer", size=1, height=5,
            mature_age=300, lifespan=(1500, 3500), seed_chance=0.014, seeds=1, seed_range=4,
            soil=0.15, water=0.45, temp=11, temp_range=8, shade=0.25, leaf_color=(54, 98, 64),
            bark_color=(116, 84, 58), crown="windswept", leaves="evergreen", salt=0.6),
    # --- mushrooms (the fungus lives for years underground; you only see it in autumn) ---
    Species(key="amanita", name="Fly Agaric", form="mushroom", size=1, height=1,
            mature_age=60, lifespan=(1500, 4000), seed_chance=0.012, seeds=1, seed_range=5,
            soil=0.4, water=0.6, temp=6, temp_range=9, shade=1.0, leaf_color=(236, 230, 214),
            flower_color=(206, 40, 32), crown="agaric", leaves="fungus",
            fungus=True, hosts=("pine", "spruce", "aspen")),
    Species(key="chanterelle", name="Chanterelle", form="mushroom", size=1, height=1,
            mature_age=60, lifespan=(1500, 4000), seed_chance=0.012, seeds=1, seed_range=5,
            soil=0.6, water=0.65, temp=13, temp_range=8, shade=1.0, leaf_color=(232, 168, 50),
            flower_color=(240, 186, 70), crown="funnel", leaves="fungus",
            fungus=True, hosts=("oak", "maple")),
    Species(key="turkeytail", name="Turkey Tail", form="mushroom", size=1, height=1,
            mature_age=40, lifespan=(400, 900), seed_chance=0.04, seeds=2, seed_range=6,
            soil=0.5, water=0.55, temp=10, temp_range=12, shade=1.0, leaf_color=(150, 96, 58),
            flower_color=(232, 220, 190), crown="bracket", leaves="fungus",
            fungus=True, hosts=("log",)),
    # Morel: a rare prize. Fire morels fruit the spring after a forest burns, then are gone.
    Species(key="morel", name="Morel", form="mushroom", size=1, height=1,
            mature_age=20, lifespan=(90, 160), seed_chance=0.004, seeds=1, seed_range=3,
            soil=0.4, water=0.6, temp=10, temp_range=10, shade=1.0, leaf_color=(226, 214, 186),
            flower_color=(104, 78, 54), crown="morel", leaves="fungus", bloom="spring",
            fungus=True, hosts=("burn",)),
    # Meadow mushroom: lives in the thatch under meadow grasses and fruits after late-summer rain.
    Species(key="meadowmush", name="Meadow Mushroom", form="mushroom", size=1, height=1,
            mature_age=30, lifespan=(300, 900), seed_chance=0.008, seeds=1, seed_range=4,
            soil=0.55, water=0.5, temp=14, temp_range=8, shade=0.3, leaf_color=(236, 232, 222),
            flower_color=(228, 220, 206), crown="agaric", leaves="fungus",
            fungus=True, hosts=("grass", "timothy", "bluestem", "bunchgrass", "wheatgrass", "junegrass")),
    # Fairy ring mushroom: one fungus grows outward through the turf, a little wider every year,
    # and its mushrooms come up in a ring at its edge. Rare: only a few rings in a world.
    Species(key="fairyring", name="Fairy Ring Mushroom", form="mushroom", size=1, height=2,
            mature_age=20, lifespan=(200, 400), seed_chance=0.0, seeds=1, seed_range=1,
            soil=0.5, water=0.45, temp=14, temp_range=10, shade=0.2, leaf_color=(222, 204, 170),
            flower_color=(204, 168, 116), crown="agaric", leaves="fungus",
            fungus=True, hosts=("ring",)),
    # --- grasses ---
    # (All grasses are height 1: they only take open ground from each other, never push each
    # other out. "Tall" is just how they look.)
    # Timothy: a tall meadow grass with stiff cylindrical seed heads.
    Species(key="timothy", name="Timothy", form="grass", size=1, height=1,
            mature_age=30, lifespan=(200, 400), seed_chance=0.06, seeds=1, seed_range=2,
            soil=0.6, water=0.55, temp=12, temp_range=9, shade=0.3, leaf_color=(98, 140, 70),
            flower_color=(178, 172, 120), crown="tall"),
    # Big bluestem: the tallgrass-prairie grass of warm, sunny, deep soils. Blue-green in summer,
    # copper-red in autumn, with three-pronged "turkey foot" seed heads.
    Species(key="bluestem", name="Big Bluestem", form="grass", size=1, height=1,
            mature_age=40, lifespan=(400, 900), seed_chance=0.05, seeds=1, seed_range=2,
            soil=0.55, water=0.35, temp=18, temp_range=9, shade=0.15, leaf_color=(104, 136, 100),
            flower_color=(132, 74, 82), crown="turkeyfoot", fall_color=(160, 86, 56)),
    # Blue grama: a short, tough sod grass of dry plains, with seed heads like eyelashes.
    Species(key="grama", name="Blue Grama", form="grass", size=1, height=1,
            mature_age=25, lifespan=(300, 700), seed_chance=0.09, seeds=1, seed_range=2,
            soil=0.25, water=0.12, temp=18, temp_range=10, shade=0.05, leaf_color=(142, 150, 98),
            flower_color=(118, 88, 70), crown="short"),
    # Pinegrass: the grass under open pine and spruce forest. Spreads by runners, rarely flowers in shade.
    Species(key="pinegrass", name="Pinegrass", form="grass", size=1, height=1,
            mature_age=40, lifespan=(400, 900), seed_chance=0.025, seeds=1, seed_range=1,
            soil=0.35, water=0.45, temp=6, temp_range=8, shade=0.65, leaf_color=(112, 142, 72)),
    # Bluejoint: a tall grass of wet meadows and marsh edges, with purplish plumes.
    Species(key="bluejoint", name="Bluejoint", form="grass", size=1, height=1,
            mature_age=30, lifespan=(400, 900), seed_chance=0.07, seeds=1, seed_range=2,
            soil=0.5, water=0.85, temp=9, temp_range=10, shade=0.3, leaf_color=(96, 128, 84),
            flower_color=(146, 116, 126), crown="plume", aquatic=True),
    # Tufted hairgrass: dense tufts with airy, silvery seed heads, in alpine and cold wet meadows.
    Species(key="hairgrass", name="Tufted Hairgrass", form="grass", size=1, height=1,
            mature_age=40, lifespan=(500, 1000), seed_chance=0.05, seeds=1, seed_range=2,
            soil=0.35, water=0.6, temp=1, temp_range=7, shade=0.2, leaf_color=(92, 124, 66),
            flower_color=(200, 186, 156), crown="bunch"),
]}
