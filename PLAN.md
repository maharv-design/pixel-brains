# Pixel Brains — Plan (v3: hike, forage, research)

An isometric pixel world where plants grow, spread, compete and **evolve** across
a living landscape, and **you hike through it** looking for them. Mountains, forests,
wetlands and dry hills each have their own plants. Every plant starts out **unknown**:
you forage a piece of it, carry it back to your lab, and study it to learn what it is.

Start tiny and keep adding layers: terrain, biomes, discovery, the lab, seasons, many species,
evolution, plant "brains", then critters.

**Goals**
1. Learn machine learning ideas by building them from scratch (Python + numpy, no ML libraries).
2. A beautiful, relaxing world to explore: forests creeping into meadows, reeds along rivers,
   cacti on dry hills, all things that *happen* rather than being placed.
3. A calm hiking/foraging game: the fun is finding something you've never seen before.
4. **The heart of it:** strengthen people's relationship with the natural world, and leave them
   more aware that animals are sentient beings, and plants alive and responsive in their own
   way. Told by the world itself, never by dialogue. See "Why the game exists" below.

**The feel: simple to play, a world that's alive.** The player's side stays small (walk, climb,
look, forage, study). The depth lives in the world itself: plants, and later animals, react to
the land, the weather and each other, whether or not you're watching, so every walk turns up
something a bit different. Think of games where the ecosystem carries on without you and you're
just a visitor in it. That reacting-to-itself part is exactly where the machine learning goes
(evolving plants, plant brains, critters that learn).

> The original critter plan is kept in [ideas/critters-plan-v1.md](ideas/critters-plan-v1.md).
> Critters come back in Phase 4 and reuse most of it.

---

## Why the game exists: the purpose and the story (Dec 2026)

**The purpose.** The game is meant to strengthen people's relationship with the natural world.
We hope players come away more aware that animals are sentient beings, able to feel pain,
fear, comfort and something like grief and joy, and that plants, in their own way, sense and
respond to the world around them. Everything else (the research, the ML, the beauty, the
calm) serves that.

**How the story is told: without words.** No dialogue, no characters explaining things, no
narrator telling the player what to feel. The story is told the way the real outdoors tells it:
through what you see animals do, what you find, what changes when you come back a year later,
and what you work out for yourself at the lab. The player should arrive at the feeling on their
own. A conclusion you reach yourself stays with you; one you're told is forgotten.

### Ground rules
- **Show, never preach.** No guilt meters, no lectures, no "did you know" pop-ups on how
  animals feel. The journal's notes stay factual, in the voice of field notes ("The doe came
  back to the place twice that evening"); the player draws the conclusion.
- **Honest science.** What the game shows matches what's known. Mammals and birds feeling
  pain, fear and pleasure is well established; the 2024 New York Declaration on Animal
  Consciousness says there's a realistic possibility of it in all vertebrates and many
  invertebrates (crabs, octopuses, insects). Plants sense light, touch and damage, warn their
  neighbors with chemicals and electrical signals, and change how they grow, but they have no
  nervous system, and whether they feel anything is an open question. So: animals feel,
  shown plainly; plants respond, shown with wonder, and the game leaves the open question open
  (as the Underground page already does with the "wood wide web").
- **No harm mechanics.** The player never hunts, traps, catches or hurts an animal, and
  research is non-invasive: you can't take a sample of an animal, only watch it (as it is now).
  That choice is itself part of the message.
- **Nature isn't sentimental.** Predators hunt and animals die; that stays, because it's true
  and because both lives matter (the fox is feeding her kits). Shown gently and briefly, never
  gory, and never with villains.
- **Calm, no fail state.** Hard moments are rare and quiet, and the world always goes on.

### Ways the world can tell it (ideas, to build over time)
- **Individuals with lives.** Every animal is already a real individual. Build on it: tell
  individuals apart by small markings (a notched ear, a scarred fin, a white feather), let the
  player follow one across seasons and years, and give each a temperament (bold or shy,
  curious or wary) that its brain really runs on. A life seen from a fox kit to the year it
  raises its own kits, and to its death in old age, is the story.
- **Feelings you can see in behavior.** Each one shown by what the animal does, the way a
  field biologist sees it:
  - *Fear and calm:* flight when startled, alarm calls, and relaxed animals that groom, preen,
    bask and doze when nothing threatens them.
  - *Bonds:* mothers keeping close to their young and calling for a lost one; mates that stay
    together; a flock waiting for a straggler.
  - *Play:* young animals chasing, tumbling and wrestling for no reason but play (fox kits,
    river otters sliding, ravens playing in the wind).
  - *Pain and healing:* an animal limping after a hunter's near-miss or a bad fall, keeping
    still, and slowly recovering over days. The player can't fix it with a button; giving it
    space helps it heal.
  - *Something like grief:* a doe returning to where her fawn was taken; crows gathering
    around a dead crow (both seen in the wild). Brief, quiet, never explained.
- **Trust is learned (where the ML comes in).** Animals learn from experience what the player
  is. Walk up fast and they flee and stay wary; sit still and watch, keep your distance, and over
  weeks some individuals let you closer. Their brains really learn this (the same kind of
  learning already in sim/critter_brain.py), so the player feels the difference between being a
  threat and being trusted, without a word said.
- **Your presence has a cost.** Flushing wintering birds makes them burn energy they need;
  disturbing hauled-out seals makes mothers leave pups. The game shows the effect quietly (a
  thinner bird, a pup calling), never as a penalty, and the player learns to move gently.
- **Plants respond.** The brain inspector already shows plants weighing light, water and cold.
  Add what they do when hurt: a browsed willow growing bitter, a damaged tree's neighbors
  readying their defenses, leaves turning toward the light, a fern curling at a frost. Wonder,
  not suffering.
- **The land's own story, over years.** The world can start a little harmed (an old burn, a
  muddy creek, trash on the beach, a quiet stretch of coast) and recover as the player learns
  and cares for it: animals coming back and, slowly, trusting. Found things tell the human side
  without characters: a faded bird band, an old collar on an aging elk, a rusted fence the
  deer step around.
- **The journal as a record of relationships.** Over time a page about an animal becomes a
  page about *that* animal: when you first saw it, the year it raised young, the winter it got
  thin, the spring it came back. The player writes the story just by paying attention.

### Checking it works (play-testing)
Ask testers afterwards, without leading them: did any animal stay with you? What did you notice
about how they behaved? Did you change how you moved around them? If they talk about individual
animals as someone rather than something, the game is doing its job.

## 0. The game: hike, forage, research

### The loop
```
 lab base ──► hike out ──► spot an unknown plant ──► forage a sample ──► hike back
    ▲                                                                       │
    └──────── study it: name, traits, where it grows, what it's good for ◄──┘
```

- **Hiking:** big hills and mountains worth climbing, valleys, rivers to wade, biomes that change
  as you go up or along. Later maybe: trails (that plants slowly reclaim), stamina on steep
  slopes, weather, a map you fill in as you explore.
- **Unknown plants:** before research, the inspector only shows what you can *see*:
  "Unknown shrub, red berries, about knee high". No name, no numbers.
- **Foraging:** walk up to a plant and take a sample (a leaf, berries, seeds, a flower).
  Different parts may teach different things. Samples go in a small backpack.
- **The lab:** a base building on the map. Studying a sample takes some time and reveals the
  species: its name, favorite soil/moisture/temperature, life span, how it spreads, and later
  whether it's edible, medicinal or poisonous.
- **Field journal:** every species you've discovered, with its picture, notes and the biomes
  you found it in. The collection is the long-term goal ("12 / 40 species found").
- **Why plants keep being new:** with evolution (Phase 2) plants drift into new varieties in
  different places, so there's always something left to discover, even in a biome you know.

### Side loops: looking after the land (no fail state)
Optional things to care for beside the main research loop. Trail upkeep is the first (see 6d);
**river and lake health** is the second. The rules for all of them:

- **Never a chore.** No meters draining by the hour, no "your lake is dying" alarms, no daily
  rounds. Things change slowly (seasons and years, not minutes), so a hike that ignores them
  costs nothing.
- **Nothing ends.** If you never touch it, the world just keeps going the way real wild land
  does: trails grow over, a lake silts up and turns marshy, a stream clears again after a flood.
  That's a different world, not a lost game. Neglect leads to a different state, never a dead one.
- **Nature does most of the work.** Harm mostly comes from natural events (floods, droughts,
  storms, later fire), and nature heals it on its own over time. What you do speeds up recovery
  or nudges which way things go.
- **You see the payoff in the world, not in a number.** Clear water, fish rising, dragonflies,
  frogs calling at dusk, lilies coming back. A number to read is there only if you study it at the lab.
- **It ties into research.** Learning what's wrong (and what helps) uses the same
  sample → lab → journal loop as plants.

**River & lake health (idea, Dec 2026).** Each lake and each stretch of river keeps a few slow
values, changed day by day by the simulation:
- *Clarity / silt:* muddy after floods and heavy rain, worst below bare, steep or burned slopes
  and where trails cross the water. Settles out over weeks; plants on the banks catch it.
- *Temperature:* banks shaded by willows, dogwood and sedges keep the water cool; open banks
  in summer warm it.
- *Nutrients & algae:* warm, still, rich water can get algae blooms in late summer, murky and
  green. Cooler water and plants that use up the nutrients keep it in check.
- *Oxygen:* high in moving, cool, clear water; drops in warm, still, algae-filled water.
- *Beds & shoreline:* silt slowly fills the shallows. Over decades a pond can turn to marsh, then
  meadow. That's natural succession, not failure.

What it changes: which water plants grow where (clear and cool helps lilies and bulrush; muddy
and rich favors cattails), how many fish rings, dragonflies and frogs you see and hear (render/life.py),
and the look of the water (clearer, browner, or greener tint).

What you can do (all optional, all light):
- *Water samples:* fill a vial at a lake or stream and study it at the lab (a new kind of
  sample in the backpack). The journal gets a page per lake and river: its health, history and
  what's affecting it. This is also how you first learn the system exists.
- *Plant the banks:* take cuttings of willow or dogwood, or sedge plugs, and plant them on bare
  banks. They shade and steady the bank over a few years. (The first "player tool": planting.)
- *Fix trail crossings:* lay stepping stones, or reroute a trail away from a muddy crossing, so it
  stops dumping silt. Ties trail upkeep to water health.
- *Logs and jams:* a fallen log in a stream makes pools (good for fish). A big jam after a flood
  can back water up into a new pond. You choose whether to clear it or let it be.
- *Later:* pulling an invasive water plant that spreads in from off the map; beavers (Phase 4)
  that build dams and make ponds of their own.

### Biomes (planned)
Biomes come from the terrain values we already make (height, moisture, temperature, soil),
so they blend into each other instead of having hard borders.

| Biome | Where | Example plants |
|---|---|---|
| Meadow | low, moist, rich | grasses, wildflowers, clover |
| Broadleaf forest | mid, moist | oak, birch, ferns, moss in shade |
| Wetland / riverbank | next to water | reeds, cattails, willows |
| Dry scrub | low moisture, poor soil | shrubs, succulents, hardy grasses |
| Conifer forest | high, cool | pines, blueberries, mushrooms |
| Alpine | highest, cold, rocky | cushion plants, lichens, small tough flowers |

### Where the ML fits the game (a priority: it should be a big part of playing)
The machine learning shouldn't just run in the background; each layer gives you something to
find, study or do. And the research theme ties it together: **learning how everything is
connected**.
- **Evolution** makes new varieties appear in different places: new things to find, each
  with a family tree in the journal showing where it split off (an Obsidian-style graph of nodes, 13b).
- **The underground network** (see section 1, milestone 17): tree roots and fungi linked through
  the soil, trading food and passing signals. Mapping it and working out what it does is the
  heart of the research. Comes before the field-guide brain.
- **The field-guide brain (core, 18):** a small classifier that you train yourself from the samples
  you've studied, so it gets better at guessing unknown plants in the field. You see why it's
  confused, and that it's wrong about things it hasn't seen enough of.
- **Breeding in the lab (21, after the ML):** a small garden at the lab where you cross plants and
  choose which seeds to keep: selection by hand, next to the natural selection happening outside.
- **Plant and animal brains** you can read with the brain inspector.

---

## 1. Where the machine learning is

Plants don't "think," so the ML arrives in layers:

| Phase | What's happening | ML idea you learn |
|---|---|---|
| **1. Simulation** | Plants follow growth rules from their genes | Not ML yet: this is the *environment* ML will learn in. |
| **2. Evolution** | Seeds inherit parent genes + small mutations. Plants that suit their spot leave more seeds. | **Genetic algorithms**: genome, mutation, selection, fitness, niches. |
| **3. Plant brains** | A tiny neural network in each plant decides how to spend energy each day (grow taller? deeper roots? make seeds now?) based on light, water, season. Its weights are inherited and evolve. | **Neural networks + neuroevolution**: inputs, weights, forward pass, learned behavior. |
| **4. Critters** | Animals eat plants and carry seeds. They evolve too. | Co-evolution, arms races, ecosystems. |

### The underground network ("wood wide web")
Real forests are connected below ground: fungal threads (mycorrhizae) wrap tree roots and link
trees to each other. The fungus gets sugar from the tree; the tree gets water and nutrients
the fungus finds. Big old "hub" trees can be linked to many younger ones, and carbon can move
between them. Some claims (trees deliberately feeding their own seedlings, warning each other
of insects through the network) are still debated by scientists. The game can show that
honestly: the field notes say what's well established and what's still argued about.

**In the game:**
- **Fungi are the network.** Each mushroom species (chanterelle, fly agaric...) fruits from an
  underground mycelium that spreads through the soil and links to its host trees. The
  mushrooms you see are just where it comes up. Fairy rings are its edge, made visible.
- **What flows through it:** sugar from trees in the sun to shaded seedlings and to the fungus;
  water and nutrients from the fungus to the trees; and signals (a tree under attack, a
  drought) that let linked trees get ready. A forest with a rich network recovers from fire,
  drought and storms faster than one without.
- **Research:** at first you can't see any of it. You learn it exists from odd clues
  (a seedling thriving in deep shade, mushrooms always near one kind of tree), then study it:
  dig a root sample, find the threads, trace which trees share a fungus. Later a lab
  instrument lets you see the network as an overlay: hub trees, links, what's moving.
  Experiments: cut a link, or plant a seedling near a hub vs. alone, and compare.
- **Where the ML is:** the network is a **graph** (trees and fungi are nodes, threads are
  links). Signals spread along it step by step, and each plant's brain (Phase 3) gets what
  it receives from the network as extra inputs. Evolution then decides whether listening and
  sharing pays off, so cooperation can evolve (or cheating: plants that take and don't give).
  It's a hands-on version of **message passing on a graph**, the idea behind graph neural
  networks.

The cool part: in Phase 2 nobody writes a fitness formula. "Fitness" is simply
*did you survive and spread here?* The same species will split into different
forms on wet valleys vs. dry hills, all on its own.

---

## 2. How plants grow "like real life"

### Life cycle
```
seed ──► sprout ──► young ──► mature ──► flowering ──► seeding ──► old ──► dies
  │                                                       │
  └───────── dormant if conditions are bad ◄──────────────┘
```

### What a plant needs (each day)
- **Light**: less if taller neighbors shade it. Shade-tolerant plants handle this better.
- **Water**: from soil moisture; deeper roots reach more.
- **Nutrients**: soil fertility. Dead plants enrich the soil they fall on.
- **Temperature**: colder at high elevation and in winter.

Plant collects energy (light × water × nutrients) → spends it on
**growing**, **maintenance**, and **seeds**. Not enough energy for long enough → it dies.

### Real-world behaviors we want to see emerge
- **Succession:** bare ground → grass & wildflowers → shrubs → trees that shade out the grass.
- **Zones:** reeds by water, moss in shade, cacti on dry slopes, pines up high.
- **Seasons:** annuals die in winter and come back from seed; deciduous trees change color and drop leaves.
- **Spreading styles:** wind seeds travel far, heavy seeds drop nearby, grasses creep with runners,
  seeds float along rivers. (Later: critters carry seeds.)
- **Booms & busts:** a drought year, then a wildflower explosion after rain.

---

## 3. Plants: "a ton of different ones"

Instead of hand-drawing hundreds of plants, every plant is defined by a **genome**:
a list of numbers. Its look and behavior come from those numbers. Variety comes from
**trade-offs**: being tall costs energy, many seeds means small weak seeds, deep roots
are expensive, etc. No single plant can be best everywhere.

### Genome (traits)
| Trait | Effect |
|---|---|
| Growth form | grass, herb/flower, fern, moss, reed, shrub, broadleaf tree, conifer, succulent, vine |
| Max height | Taller = more light, shades others, costs more energy |
| Growth speed | Fast = grabs space first, but fragile / short-lived |
| Root depth | Reaches deeper water; expensive |
| Water need / drought tolerance | Wet-lovers vs. desert plants |
| Shade tolerance | Can grow under trees? |
| Cold tolerance | Can live high up / survive winter? |
| Lifespan | Annual (1 year), biennial, perennial (many years) |
| Seed count vs. seed size | Many tiny seeds vs. a few strong ones |
| Dispersal | Drop, wind, water, runners (later: animals) |
| Leaf season | Evergreen vs. deciduous |
| Colors | Leaf color, flower color, autumn color (mutate freely: fun to watch drift) |

### Real plant data (Dec 2026)
[data/plants.xlsx](data/plants.xlsx) lists ~2,000 real species from the **USDA PLANTS Database**
(public domain): height, growth rate, lifespan, shade/drought/cold tolerance, soil needs, flower
and fruit colors and seasons, edibility, toxicity, and more. Each row also has rough **game columns**
(form, biome, favorite temperature, soil and water 0-1) guessed from those traits, plus a
"Starter picks" sheet with ~10 candidates per biome. Rebuild it with `tools/fetch_usda_plants.py`
then `tools/build_plant_sheet.py`. Plan: pick the game's species from it, then load them from
`data/plants_usda.csv` (or a hand-tuned copy) instead of hard-coding them in `sim/species.py`.

### Starter species (just gene presets)
Grass · Clover · Wildflower · Moss · Fern · Reed/Cattail · Berry Bush · Birch-like pioneer tree ·
Oak-like broadleaf tree · Pine-like conifer · Cactus/Succulent · Vine

Once evolution is on, these drift into new variants. A new species is recognized when a
group's genes get far enough from its ancestor, and it gets an auto-generated name
(e.g. *"Dwarf Violet Clover"*, *"Tall Riverside Reed"*).

---

## 4. The world

- **Isometric tile map**, about 64×64 tiles to start (bigger later).
- **Terrain height** from a noise heightmap: hills, valleys, plateaus.
- **Water:** lakes in low spots, maybe rivers. Moisture spreads out from water and flows downhill.
- **Soil:** fertility per tile (rich valleys, poor rocky peaks).
- **Climate:** temperature drops with elevation; rain varies by season and year.
- **Time:** 1 tick = 1 day; 4 seasons × 30 days = 1 year.
- **One plant per tile.** Big plants cover more: a mature oak spreads over a 2x2 block, crowding out
  smaller plants, or stays stunted if another tree is in the way. Hover any tile to see what's there.
  (Later maybe: ground layer + canopy layer so moss can live under a tree.)

### Data overlays (a dev tool, Dec 2026)
Show moisture, light, fertility, temperature, biome, the underground network... as colored
overlays (O, only with config.DEV_TOOLS). Great for checking *why* plants grow where they do,
but not part of the game: the player learns the land by walking it, sampling and the journal.
The Underground overlay used to be a reward for tracing the network ("press O"); now the map
on the journal's Underground page is that reward, and the overlay shows the whole network.

---

## 5. Graphics: isometric pixel art

> **Current look (Dec 2026):** the ground is drawn as a smooth, lit heightfield (16 small samples
> per tile, colors blended between tiles) rather than blocks, so it reads as rolling land, not a
> voxel grid. Grass grows in ragged patches that merge into meadows. The simulation underneath
> is still tile-based. The inspector is a compact panel (I for details).

**Recommendation:** isometric, drawn procedurally (by code, from each plant's genes)
rather than hand-made sprite sheets. That's what makes "a ton of plants" possible.

- Tiles are pixel diamonds (e.g. 16×8 px) drawn on a small surface, scaled up 3–4× for crisp chunky pixels.
- Tile height is shown as stacked "blocks" (dirt/rock sides), water a flat blue layer.
- Plant drawing per growth form, e.g. tree = trunk (height gene) + canopy blob (width, leaf color),
  with stage changes (sprout → sapling → full tree), flowers when flowering, autumn color when deciduous.
- Drawing order: back to front (sort by `x + y`) so closer things cover farther ones.
- Camera: pan (WASD/drag), zoom (wheel). Rotating the view is a later extra.

Iso math, for reference:
```python
screen_x = (x - y) * TILE_W // 2
screen_y = (x + y) * TILE_H // 2 - height * BLOCK_H
```

**Key design rule:** the simulation knows nothing about drawing. It's a plain grid of data.
The renderer just looks at it. This keeps the simulation simple, lets fast-forward skip
drawing, and lets us change graphics later without touching the plants.

---

## 6. Tech

Python 3.14 · **pygame-ce** (window, drawing, input) · **numpy** (grids for terrain/water/light,
and later the neural networks).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

### Performance (Dec 2026)

The rule that keeps it fast: **never do Python work per object per frame.** Python costs about
1 microsecond per function call, so 10,000 plants x 60 frames is already too much. Instead:

- **Drawing (done):** plants and things are painted once into two map-sized layers (flat and
  upright) and each frame just copies the visible patch. Only the 128 px blocks around something
  that changed are repainted, within 4 ms per frame. Only the character, fading plants and what
  stands in front of the character are drawn live. Result: 128x128 map, ~8,000 plants,
  29 ms -> 4 ms per frame (zoomed out: 35 -> 4 ms), and it hardly grows with more plants.
- **Plant simulation (done):** plants live in numpy arrays (sim/plant.py: one slot per plant,
  slots reused when plants die); each batch of daily updates is array math: aging, old age,
  drought and frost, who drops seeds, where seeds land and whether they can sprout (checked
  against per-tile tables: trail, water, what grows there, things on it). Only the few plants
  that die or sprout go through Python. 9 ms -> 0.6 ms per day for ~9,000 plants; a 10-year
  warm-up takes 0.5 s instead of 5.5 s; 500 days/sec now really runs at 500. `Plant` objects are
  thin handles for the renderer and inspector (plant.age reads the array).
- **Critters (when they come):** built the same way from the start: positions, energy and senses
  in arrays; all brains run together as one batched matrix multiply per step (exactly how neural
  networks are run anyway); a grid of buckets so each critter only looks at its neighbors;
  critters far from the player update less often.
- **Bigger world (6b):** the baked layers and the simulation go per chunk; distant chunks
  simulate at a coarser pace and aren't drawn at all.
- Only if numpy isn't enough: numba or a small C extension. Not before.

### Planned files (grow as we go)
```
pixel-brains/
  main.py              game loop, speed control, input
  config.py            every tunable number in one place
  sim/
    world.py           grid: terrain, water, soil, plants
    terrain.py         heightmap generation, water placement
    climate.py         seasons, rain, temperature, light/shade
    plant.py           one plant: life stage, energy, growing, dying, seeding
    genome.py          traits, mutation, genetic distance
    species.py         starter presets, species tracking & naming
    network.py         the underground fungus network (17)
    guide.py           the field-guide brain: matching and a small network (18)
  render/
    iso.py             isometric tiles, camera, mouse→tile picking
    plant_art.py       procedural plant drawing from genes
    looks.py           what the field guide sees: measurements from a plant's picture
    overlays.py        moisture/light/etc. heatmaps
  ui/
    inspector.py       click a tile: show the plant's genes, stage, energy
    journal_view.py    the journal (J), the one book: tabbed pages for plants, the field guide,
                       waters, brains, underground and populations
    guide_page.py      the field guide page (18)
    brain_page.py      the brain inspector page (16)
    network_page.py    the underground page (17)
    marks.py           little marks the journal's pages share (the "new" tag)
    graph.py           the populations page (per kind over time)
  ideas/               parked ideas (critter plan v1)
  saves/
  requirements.txt
  PLAN.md
```

---

## 7. Milestones (start simple, add one thing at a time)

Each ends with something you can run and look at.

**Phase 1: a living world**
1. ✅ **Iso grid + walker**: flat isometric tiles in a window, a little pixel character you walk
   around with WASD, camera follows them, mouse wheel zooms, hovered tile is highlighted.
2. ✅ **First plants + tick system**: 1 tick = 1 day, speed keys 1-5 (1 to 500 days/sec), pause, step.
   Four species (Meadow Grass, Wildflower, Berry Bush, Oak Tree) that sprout, grow, seed and die.
   Each prefers a soil richness, giving niches. Taller seeds can take over shorter plants' tiles,
   so meadow → bushes → oak forest happens by itself over ~20-40 years. Inspector panel (bottom
   right) for whatever is under the mouse. Smooth sub-pixel walking, camera and zoom.
   Smooth time: each plant's daily update happens at its own moment during the day, and plants
   fade in, out and between growth stages (fades switch off above 20 days/sec).
3. ✅ **Needs**: water, soil, temperature and light all matter (each species has a favorite
   moisture, soil and temperature, and a shade tolerance; seeds sprout best where all fit).
4. ✅ **Terrain**: generated from a seed (N = new world). Terraced hills (levels 0-10), lakes
   with beaches, rivers that run downhill, rocky peaks, moisture from distance to water,
   temperature dropping with height, soil fertility. O cycles overlays (height, moisture,
   fertility, temperature). The player walks up and down levels and wades shallow water.
5. ✅ **Bigger hills**: taller terrain, and hills now hide the plants (and you) behind them.
   Plants are lit by the slope they stand on, so hills show under a meadow.
6. ✅ **Biomes**: each tile gets a biome (meadow, broadleaf forest, wetland, dry scrub, conifer
   forest, alpine) from its temperature, moisture and soil, with its own ground color; snow on the
   coldest peaks; a Biome overlay (O). Ten placeholder species, each with a favorite temperature,
   so they settle into "their" biome by themselves: pines on cold slopes, cattails in shallow water,
   bunchgrass and sagebrush in dry scrub, moss campion up top. Boulders block walking and growing.
   (Bracken fern now wins in shade, see milestone 9.)
6a. ✅ **Trees that keep growing**: trees and pines grow all their life (fast when young, slower
   later), from knee-high saplings to typical grown trees about 4-5 people tall, and the oldest,
   luckiest ones (good spot + some chance) become giants of ~12-15 m. Each plant has a "vigor".
   Trees in front of you turn see-through, and a faint copy of you shows inside dense forest.
6c. ✅ **Weather, seasons, day & night** (sim/weather.py, render/atmosphere.py): the year runs
   spring → winter with temperatures swinging ±9 °C; daily weather (clear, cloudy, rain, storm,
   fog) that tends to persist; wet and dry years; ground wetness that rises with rain and falls
   in sunny spells (droughts ~10% of days). Realistic, gentle effects on plants: seeds only sprout
   when it's warm enough for their species, droughts and hard frosts kill some seedlings (rarely
   a grown plant), storms blow down some old trees and open gaps. Visuals: day/night with dusk
   colors and a lantern glow (at the live speed only), rain, snow (where it's below freezing),
   fog, lightning, a snowline that moves with the seasons, frozen lakes, autumn colors, bare
   winter trees, straw-colored winter meadows. New **live speed** (key 1: a day lasts 4 minutes),
   and a new world is pre-grown ~10 years so it starts alive. Quaking aspen added (pale bark,
   narrow crown, golden in autumn, grows in groves).
   Still to come: wildfire (lightning in dry storms), floods, snow on plants.
6e. ✅ **A lively world** (render/life.py, bending in render/renderer.py): purely visual, nothing
   in the simulation changes. Grass, sedges, flowers, ferns, reeds and water plants **part as you
   walk through** and spring back after you pass (bushes a little). Lakes **glint** in the sun,
   rivers twinkle faster, both stop when frozen; now and then a **fish rises** and leaves a ring.
   **Wading** sends out ripples and little splashes. **Butterflies** flutter around flowers on warm
   dry days, **leaves drift down** from turning trees in autumn, and **fireflies** blink over damp
   meadows on summer nights. Cost: ~0.3 ms a frame.
   Dec 2026, part 2: **wind** (a daily strength and direction; grass, flowers and reeds around
   you sway with gusts rolling across the meadow; rain slants, snow and leaves drift),
   **wildfire** (sim/fire.py: dry thunderstorms start fires that spread with drought, wind and
   slope, stopped by trails, water and rock; grasses, shrubs and aspen resprout, grown pines and
   oaks often survive, spruce/juniper/sage die and stand as charred snags that fall years later;
   burn scars fade over ~1.5 years; new fire follower **fireweed**; flames, smoke, embers, night
   glow in render/fire_fx.py) and **floods** (sim/flood.py: runoff and spring snowmelt lift the
   rivers and lakes over low banks for a few days, drowning dry-ground plants, leaving rich silt,
   floating logs away; wadeable floodwater layer; since 6h the melt comes from the real snowpack). About one fire every 2-5 years, a flood
   every year or two.
   Dec 2026, part 3: new tree shapes (oak: a lumpy cloud crown; maple: a dense oval; grown pines
   open into tall orange-barked ponderosas with tufted crowns; spruce: ragged tiers to a spire).
   **Rain rings** pop all over the water while it rains; **river glints slide downstream** (flow
   found by walking up each river from its mouth, or from its lowest tile if it ends in a dip);
   in a breeze **leaves flip their pale undersides** on broadleaf crowns; a big fire's **smoke
   dims and reddens the sun** and softens shadows. New rare find: the **morel**, a fungus that
   only lives on freshly burned ground, fruiting the spring after a fire and gone by summer
   (a ~100-tile burn gives about five).
   Then: **midges** dance in clouds over the water at dusk (lit gold when the low sun is behind
   them, and more fish rise to them), **dragonflies** dart over warm water by day, and **mist**
   wisps drift low over lakes and rivers on calm, cool mornings and burn off as the sun climbs.
   Still to come: birds (Phase 4).
6d. ✅ **The field lab & trails** (sim/trails.py, sim/things.py): the map is now 128×128. A field
   lab (a little cabin) sits on flat ground near the middle and you start at its door. Trails
   run from the door to the summit, a lakeshore, the heart of each biome and off the map's edge,
   found with A* (climbing is expensive, so they zig-zag; walking an existing trail is cheap, so
   later trails follow earlier ones and split off: forks). Near the lab the trail is **well kept**
   (bare, wide, signposts at forks that name where each branch goes, fallen trees cleared within
   weeks). Farther out it's **rough** (narrower, grass on it, trees that fall beside it land
   across it and rot for 2-5 years: walk around; about one every 60-80 trail tiles). Above the treeline and in the dry hills it
   fades to a **faint trail with cairns**. **No dead ends** (Dec 2026): from each destination
   the trail carries on and comes back a different way (swinging out wide rather than doubling
   back beside itself) until it meets another trail, so the network is loops with forks, and
   wherever you find a trail, either way along it leads back to the lab in the end (trails off
   the map's edge stay open-ended). Walking is quicker on trails. **F** leaves a numbered,
   colored ribbon marker with a pebble arrow pointing back the way you came (from your recent
   footsteps); F again picks it up. No minimap, on purpose: finding your way back is the game.
   Trails, the lab and logs are fixed for now; later: trails you wear in yourself, trails that
   grow over if nobody walks them, bridges, and markers that weather away.
6b. ✅ **A bigger world, in chunks** (Dec 2026): the map is now **512×512** (16× the area).
   The ground is drawn in 128 px pages with numpy, and only the pages around the view are
   kept, baked a few at a time ahead of where you walk (the others are dropped again).
   Terrain: ranges sized to the map, and **crags**, rocky country stepped into terraces, more
   common higher up. A drop of 2+ levels between tiles is a **cliff**: you can't walk up or
   down it, it's drawn as a grey rock face that sheds snow, and trails go around through the
   passes. Six or so rivers per 128² run downhill to lakes or off the edge, with tributaries.
   Moisture and soil vary over wide areas, so biomes are big regions. Up to 18 trail
   destinations (peaks, lakes, the heart of each biome, the map's edges), named by compass
   direction ("the south-west lake"). The lab sits in low, mild country near the middle.
   Levels are drawn 8 px tall (was 6), so hills and cliffs stand up more.
   Numbers: world made in ~5 s, a new game ~30 s (900 days of warm-up growth), 100-170k plants,
   ~21 ms per simulated day, frames ~3-4 ms typical, rare 30 ms spikes while baking new pages.
   Still the whole map simulates every day; coarser simulation far away if it ever needs it.
   Then (Dec 2026): small ledges made rare (they were fiddly to walk around), and a new
   **rock wall** biome instead: a few huge granite massifs (~5% of the map, mostly in the high
   country) that rise sheer, straight up from the ground at their foot (no ramp to walk up),
   11-24 levels high with uneven crests (buttresses, towers, notches). Faces show rock bands
   and cracks, a darker foot, and soften toward the sky's haze higher up; a skirt of scree and
   fallen boulders lies around them. Nothing grows or burns there and nobody climbs them;
   rivers cut gorges through and shores stay open, so there are ways around. Anything behind
   a wall is hidden completely; if you walk behind one, you show as a pale silhouette.
   The ground a wall hides on screen (straight up the screen from it, where the wall stands
   taller than a deer: terrain.hidden) is no man's land: nothing grows there and the animals
   keep out of it, so nothing lives where you could never see it. Ground beside a wall, up-left
   or up-right of it on screen, stays in sight and grows as usual. You can still walk there.
   The crests step up and down in tiers of 3 levels (flat-topped towers with clean ledges) and
   the tops are painted as bare gray rock: little steps at every tile, pale with haze, read as
   snow with tracks in it. Animal signs never go on a wall, and none are drawn where a hill or
   a wall hides the ground.
   Animals are cut where a hill or a wall hides them, as plants and you are (before, a deer
   behind a wall was drawn on its face).
   **To come back to: rework the rock wall areas.** They tower 11-24 levels, so each one hides
   a big stretch of ground behind it (no man's land, and you walk there as a silhouette), the
   tops are flat gray plateaus nobody can reach, and things just behind them still look odd at
   times. Rethink how they sit in the map and look: how tall (lower, or tallest in the middle
   and stepping down to the edges), how much they hide, what their tops and feet look like
   (ledges, scree, snow up high?), whether the player may go behind them at all, and what
   lives on and around them (mountain goats on ledges, falcons and ravens nesting, pikas in the
   scree).
   Snow and sand (Dec 2026): the plants feel the snow that's drawn (world.snow, today's
   cover; world.snow_season, the share of a year a tile lies under snow). Under the snow the
   low plants are buried (drawn hidden, so you can't study them till it melts), no seed takes,
   and most plants wait it out, but the young and the warm-country plants don't all make it.
   Where snow lies more than about half the year, the summer is too short: snowfields stay
   all but bare, past the treeline for trees too. Sand within 4 tiles of the sea is beach:
   bare and shifting, only a few sand plants (beachgrass, beach pea, sea rose); the dunes
   behind it are sparse, mostly those three.
   (First try had the faces fade to black, like the world went on out of sight: too unreal.)
6f. ✅ **Big regions, a Montana / Pacific-northwest transect** (Dec 2026): the map is laid out
    like a walk inland from the sea, across the map from a random side, with wavy borders; each
    region is several screens deep:
    - **The sea** (~5%): a real sea along one edge, deep blue out past a lighter shallow band,
      named "Sea" (not lake) in the inspector. Nothing grows in it (the water plants are
      freshwater ones). Fewer glints out on open water.
    - **The coast** (~8%): a belt of **dunes** (pale sand) along the shore, then meadow and forest.
      **Salt spray** reaches ~16 tiles inland: most plants can't take it (no ordinary pines), and
      seaside specialists only grow in it. New: American beachgrass, beach pea, beach rose, and
      shore pine (a low, wind-bent "windswept" crown). New trail destination: the seashore.
    - **The heartland** (~47%, the main region): the wet northwest side, low and rolling, with
      meadow, forest, wetland, scrub and pine woods, many lakes and rivers. Most plants (and later
      animals) live here. The lab is always here.
    - **The mountains** (~20%): a high range with peaks, passes, crags, alpine and snow; the rock
      walls are only here. Rivers rise on the wet (sea) side.
    - **The plains** (~20%): rolling grassland in the rain shadow east of the range, like eastern
      Montana (warmer, somewhat drier, deep soil), at most two rivers. Mostly grasses with the odd
      shrub: western wheatgrass, needle-and-thread, prairie junegrass, blue grama, purple
      coneflower, with sagebrush, rabbitbrush and the occasional plains prickly pear and soapweed
      yucca. On the driest knolls grasses knit only a thin sod and shrubs keep their distance.
      New forms (cactus, yucca) and a "Cacti & succulents" journal category. (This replaced a
      first-try desert, which felt too lush and too big.)
    Still to do: wind-rippled dunes, region-specific weather (coastal
    fog, plains thunderstorms and wind), the regions named in the inspector, and smoother frames
    where dense grass sways (~1,300 swaying plants on screen in lush meadow).
6h. ✅ **Snowpack and rivers that run low** (Dec 2026, sim/rivers.py): every tile keeps its own
    snow. Cold tiles (the mountains all winter) pile up snowfall and melt it once it warms, low
    slopes first, peaks into summer; deep snow past ~20 is permanent snowfield. Each winter has
    its own **snow luck** (snowy or thin), separate from the year's rain luck, and the drawn
    snowline shifts with it. Every land tile drains into a river tile (catchments spread uphill
    from the water, so ridges split them); a river tile carries its catchment and everything
    upstream. Rain mostly runs straight off (a few days' rise after a storm), while snowmelt
    soaks in and seeps out over weeks: that **baseflow** keeps mountain rivers running through
    summer. Summer heat evaporates most summer rain. Frozen rivers keep their water under the ice.
    When a tile's flow falls well below its normal (a two-year running average) the river
    shrinks to a trickle between gravel bars and then dries to a cobbled bed. Small creeks near
    their source dry first; big rivers far downstream only shrink. After snowy winters almost
    nothing dries; after a thin winter or a drought, roughly 5-25% of river tiles go dry in late
    summer and up to ~75% run low. Dry beds aren't wet to stand in, show no glints, and the
    inspector says "Dry riverbed" / "River (running low)". The journal log notes thin and snowy
    winters, creeks drying and running again. Spring floods now come from the real melt (big
    snow years flood more). **Banks feel it too:** the land beside a river owes part of its
    moisture to it; when the river runs low that share drains away over ~2 weeks (up to ~0.3
    drier), seedlings take less, and thirsty bank plants (willow, dogwood, sedge, cattail on wet
    ground) can die back. Still to do: seedlings in long-dry beds.
6g. **Rare finds** (idea, not started): things that turn up only now and then, far apart,
   so there's always a reason to go over the next ridge. The game stays mostly educational,
   but these are the fun surprises. They don't have to be fantasy; they're for exploring.
   - **Real but rare sights**: fairy rings (done, see 11: a circle of mushrooms that widens a little each
     year), a lone giant old tree, an albino or oddly colored plant, a ghost pipe in deep shade,
     a meadow that blooms all at once after a wet spring, glowing fungi on old logs at night.
   - **A few made-up plants**, obviously not from reality but believable in the world, and
     very rare: each with its own habitat, season and quirks, so finding one takes knowing
     where to look. Studied at the lab like any other plant, with field notes (marked as not
     real, so nobody learns them as fact).
   - **Make them worth the trip**: rarer the farther from the lab and the harsher the place;
     some only at certain times (a season, after a fire, after rain, at night); a journal
     page of rare finds with blanks to fill; a hint now and then (a field note, a rumor at
     the lab) that sets you a goal without saying exactly where.
   - Keep them rare enough to feel special: a handful per world, not one per screen.
7. ✅ **Discovery & foraging** (Dec 2026, sim/journal.py): every species starts unknown. The
   inspector names an unidentified plant only by what you can see ("Unknown shrub") and shows
   its look, height and the soil, water and light where it stands, not its species facts.
   E takes a sample from the plant you point at (within ~2 tiles) or the one beside you: a
   twig, a sprig and a cone, a frond, a mushroom... into an 8-slot backpack. Fungi can only be
   sampled while fruiting (out of season there's nothing to see). The status bar only counts
   species you've identified.
8. ✅ **The lab & field journal** (ui/journal_view.py, sim/field_notes.py): at the lab door, E
   studies everything in the backpack (an hour at the microscope each) and identifies new
   species. J opens the journal: all species by kind (trees, shrubs, grasses & sedges,
   wildflowers & ferns, wetland & water, mushrooms), blanks for the ones still to find, and a
   page for each identified one: picture, field notes, habitat, light, its year, what a fungus
   lives on, where and when you first sampled it, and how many live in this world now.
   What you've learned carries over to a new world (same species).
   ✅ Saved to disk with the world (sim/save.py, Dec 2026). Ideas for later: sketches/photos, rarer finds (old giants,
   mushrooms only in wet autumns), a "seen but not sampled" list, field notes you write yourself.
9. ✅ **Light & shade** (Dec 2026):
   - *Simulated shade.* Every day, trees (and, more weakly, bushes) shade the tiles around them,
     mostly on the side away from the sun. Bare deciduous trees cast little shade in winter.
     Each species has a shade tolerance (fern loves shade, cushion plants need full sun).
     Shade decides which seeds take, keeps the ground damper (less drought), and slowly kills
     sun-lovers that end up under a canopy. Grown trees are exempt, so a young forest
     self-thins and ferns fill in under it.
   - *Sun-cast shadows on screen.* Trees, pines (pointed shadows), bushes, boulders and the
     lab cast shadows that swing with the sun (16 positions a day), cross-fade between
     positions, fade under clouds, and vanish at night. At fast speeds they stay in the
     afternoon position. They're baked into a map layer, so they cost about 2 ms a frame.
   - Inspector shows a Light bar and each species' shade tolerance; O has a Shade overlay.
10. ✅ **Seasons & climate**: mostly done in 6c. Annuals and seed banks done (Dec 2026):
    - *Annuals* (`annual` flag): wildflower, common sunflower, blue-eyed Mary. They die with the
      first cold of autumn (by midwinter at the latest), leaving seed in the soil, and come
      back from it each spring. Counts swing from thousands in summer to a few dozen in winter.
    - *Seed bank* (sim/seedbank.py, `bank` = days seeds can wait): when a seed lands where it
      can grow but doesn't come up, it may wait in the soil (up to 30 per tile per kind), slowly
      dying off. Each day a random sample of tiles is checked: annuals wake mostly in spring,
      and any waiting seed wakes much more after a fire or a flood's silt, and on open ground.
      So burns and floods fill in fast with fireweed, grasses and flowers from the soil.
    - The inspector's detail rows (I) show "Seeds in soil" on a bare tile (unknown kinds stay
      unnamed until you've identified them).
    - Costs ~7 ms a sim day (the sample keeps it flat however big the bank gets).
11. ✅ **The full starter set**: ~12+ species spread over the biomes, procedural art per growth form,
    population graph. Dec 2026: 21 species now. Added:
    - *Trees:* Engelmann spruce (shade-tolerant, slowly takes over from pine), sugar maple
      (shade-tolerant broadleaf, red in autumn), black willow (weeping, by water, fast and
      short-lived), Rocky Mountain juniper (small gnarled conifer of dry slopes, blue berries).
    - *Water plants:* white water lily (floats one level deeper than the shallows, beyond the
      cattails), water sedge (tussocks on wet ground and in shallows), marsh marigold.
    - *Mushrooms:* a fungus lives for years out of sight and only shows when fruiting, as it
      cools in late summer and autumn. Fly agaric lives on the roots of pine, spruce and aspen,
      chanterelle on oak and maple: each needs a grown host tree within 2 tiles, and dies off if
      the trees go. Turkey tail lives in fallen logs and makes them rot twice as fast. Spores
      also drift in from far away, so new logs and young groves get fungi in time.
    - *Forest logs:* big trees that die or blow down now often leave a log where they stood
      (you can step over these; logs across trails still block). That's the wood fungi's home.
    - *Grasses* (27 species now): timothy (tall meadow grass, cylinder heads), big bluestem
      (warm tallgrass prairie, blue-green with maroon "turkey foot" heads, copper in autumn),
      blue grama (short dry-plains sod, eyelash heads), pinegrass (shade-tolerant carpet under
      conifers), bluejoint (tall wet-meadow grass with purplish plumes), tufted hairgrass
      (alpine tufts, silvery heads). Bunchgrass is now drawn as a tuft. Grass looks: sod carpet,
      short sod, tuft, tall, turkey foot, plume. All grasses are height 1, so they only claim
      open ground from each other (otherwise the tall ones wiped out the rest and the wildflowers).
    - *Juniper redrawn and bushes* (31 species now): Rocky Mountain juniper is now a gnarled
      tree, not a pine-like spire: a twisting, often forked trunk with red-brown bark and lumpy
      clumps of scaly blue-green foliage almost to the ground in a broad, irregular cone. Old
      ones open up and carry a dead silver limb. New bushes: common juniper (the bush version:
      a low prickly mat with blue berries, conifer forest to alpine), Woods' rose (arching
      canes, pink flowers, meadow edges), red-osier dogwood (wet ground, red stems that show
      all winter), rubber rabbitbrush (dry scrub, gray-green, blooms yellow in autumn: a new
      `bloom` field, "summer" or "autumn"). Bush looks: round, spreading, arching, stems.
    - *Lakes fixed* (35 species now): lakes were wall-to-wall cattails and lilies (77% and 84%
      of the shallows and the next level down). Lake beds now vary (sim/world.py
      `_lake_bottoms`): rich muck, firmer sand, and the barest clean sand and gravel, which
      holds no rooted plants at all, so there's open water. New water plants that each suit a
      different bed: pickerelweed (purple spikes, mucky warm shallows), broadleaf arrowhead
      (white flowers, firmer sandier shallows), hardstem bulrush (bare dark stems, sand and gravel,
      and a level deeper than cattails: a new `deep` flag), yellow pond-lily (cold lakes, poorer
      beds). Cattails now favor muck. Now about 35-60% of the shallows and 15-55% of the next
      level are covered, by 4-6 species per lake. (The pond-lily is missing from worlds with only
      warm lakes.)
    - *Finished (Dec 2026, 51 species):* marsh marigold flowers in spring (leafy the rest of
      the year), water lilies only flower in summer; meadow mushroom (on grassland grasses);
      **fairy rings**: about one per 90k tiles of open meadow, a ring of fairy ring mushrooms
      that widens half a tile a season and fades out past radius 12 (a new one starts
      elsewhere); two annual flowers (sunflower, blue-eyed Mary).
    - **Population graph** (G, ui/graph.py, sim/census.py): one line per kind (grasses,
      flowers, shrubs, broadleaf trees, conifers, water plants, mushrooms) over up to 12 years,
      log scale, winters shaded, with today's counts and the change since a year ago. By kind,
      not species, so it never names a plant you haven't found.
    - Watch: without disturbance (fire, grazing) forest slowly closes over meadows, so
      wildflowers and sage get scarce in some worlds over ~25 years.

11b. ✅ **River & lake health** (side loop, see "Side loops" in section 0). **Part one done** (Dec
    2026, sim/water.py): the simulation side, no player actions yet.
    - *Rivers* (values per river tile, carried downstream): **mud** washed in by rain, most from
      bare ground, steep slopes, fresh burns and bare banks, plus every trail ford; it rides down
      with the water (brown below a burned slope, clear in a forest creek) and clears in days.
      **Warmth** follows the air but less: groundwater, snowmelt and shaded banks keep it cool;
      low summer water warms. **Nutrients** from rich soil, ash and mud. **Algae** in warm, slow,
      rich water, flushed by a good flow, killed back by cold.
    - *Lakes* (values per lake; the sea is left alone): take in what their rivers and their own
      shores wash in (mixing in as much new water as arrives), let the mud settle over a couple
      of weeks (faster with water plants in the shallows), warm and cool with a lag (small lakes
      fast), and bloom green in late summer when warm and rich, worse with few water plants.
    - *What you see:* water tinted brown when muddy, green in a bloom; fish rise less in poor
      water; dragonflies favor good water; the inspector says how the water looks ("Clear,
      cold", "Muddy brown, warm", "Green with algae"). Log notes for blooms and muddy rivers.
    - *Water plants:* a new `clear` preference: white water lily, bulrush (and less so pond-lily,
      arrowhead) need clear water; cattails and pickerelweed do fine or better in muddy, rich
      water (from a slow ~60-day average of clarity).
    - Costs ~2 ms a sim day. (Sums down the river network now run per stretch between
      junctions: 0.03 ms instead of 2.6.)
    - **Part two done** (Dec 2026, sim/waters.py, sim/care.py): the player side. E does what
      fits what you point at:
      - *Water samples:* point at a lake or river, E fills a jar (it keeps the reading of that
        moment). Studied at the lab, it names the water (Heron Lake, Alder Creek: every lake,
        pond and river system has a name) and adds the reading to its journal page. Tab in the
        journal switches to Lakes & Rivers: a verdict ("cold, clear and full of oxygen: trout
        water"), a table of readings, a chart of every sample, the water plants there, and
        what's affecting it (fords, bare banks, fresh burns upstream, log jams).
      - *Stepping stones:* E at a ford (3 hours): it stirs up ~85% less mud, and you cross
        dry-footed at full speed.
      - *Bank cuttings:* E on bare ground beside water plants a willow or dogwood stake, or a
        sedge or bluejoint plug: whichever you've identified that fits best (1 hour). Ties
        research to care: you need to know the plant first.
      - *Log jams:* floods wedge fallen trees across creeks (a few at the start too, at most one
        per 400 river tiles). A jam catches 60% of the mud coming down and its pool is better
        water for fish; it rots away in a few years or a big flood breaks it up. Clear it with
        E (2 hours) or leave it: neither is wrong.
      - *Frogs* sit on good lakes on spring and early-summer evenings, throats puffing as they
        call, with a ripple each time.
    - Later: lakes slowly silting up toward marsh over decades; trail reroutes around fords.
    Original idea: slow per-lake and
    per-river values (clarity, temperature, nutrients/algae, oxygen, silt) driven by floods,
    rain, bank plants and trail crossings, healing on their own over time. They change which water
    plants grow, how many fish, dragonflies and frogs show up, and the water's tint. Optional
    player actions: water samples studied at the lab (journal pages per lake and river),
    planting bank cuttings, stepping stones and trail reroutes at crossings, clearing or keeping
    log jams. No fail state: neglect only leads to a different world (silted marsh, muddy
    stream), never a dead one. Best after floods (6c leftovers) and alongside trail upkeep.

**Phase 2: evolution (ML part 1)**
12. ✅ **Mutation** (Dec 2026, sim/genes.py): every plant carries six genes, each an offset
    from its species' wild type: **temp** (favorite temperature: lower = frost-hardy), **water**
    (lower = drought-hardy), **shade** (tolerance), **size** (bigger stands above the shade but
    sets fewer seeds), **seeds** (more seeds, shorter life), **hue** (a slightly different
    shade of flower, no cost or benefit) and **pale** (a white-flowered or pale-berried form,
    only ever as a sport). **Kept realistic** (Dec 2026): every gene stays within what one real
    species does (about ±4 °C hardiness, ±40% size, flower color only a few degrees off), so
    what you learn about a species stays true of the real one. A seed gets its parent's genes plus a small random
    change; about 1 seed in 100 is a "sport" with one big jump (a giant, a dwarf, a new flower
    color). The genes feed straight into sprouting (temperature, moisture, light fit),
    shading out, drought, frost and seed setting, so the world does the selecting: after 15
    years the temp gene tracks local climate (correlation ~+0.4 to +0.5 with tile temperature:
    cold valleys and high slopes breed hardier plants). Seeds waiting in the soil carry the
    average genes of what was left there (per 16x16 tiles). Flower colors are drawn in 10°
    steps. The inspector (I, identified plants) lists how this one differs ("Cold: hardier
    (-2.1 °C)", "Size: +22%"). No measurable cost per sim day.
13. ✅ **Species tracking** (Dec 2026, sim/varieties.py): new varieties, named simply the way
    field guides do (a plain word before the species name), and only the kinds of differences
    real botanists name:
    - *Local varieties (ecotypes):* every 30 days each species' genes are averaged per 16x16
      patch. A patch counts when its plants have moved far enough together **in the direction
      the place pushes them** (Alpine/Mountain only where it's colder than the species likes,
      Lowland where warmer, Dryland on drier ground, Streamside on wetter, Woodland in shade,
      Dwarf on poor or cold ground, Tall on rich). Recognized once it holds in 3+ patches with
      40+ plants for two looks running, so chance drift in one family patch doesn't count.
      In a 20-year test the first appeared around year 8, ~9 by year 20 (Lowland Bracken Fern,
      Dryland Meadow Grass, Alpine Big Bluestem...), each spreading where it suits.
    - *Forms:* a single white-flowered (or pale-berried) plant from a sport: a rare find, ~16
      over 20 years, now and then spreading into a small white patch.
    - *Discovering them:* a plant of a variety you haven't identified shows as "Unusual
      Fireweed" ("something about this one isn't like the others"); sample it even though you
      know the species, study it at the lab, and it's named. Its species page lists the
      varieties you've found and how many more are out there; the inspector shows the variety
      name and what sets it apart. ~2 ms a sim day.
    - Later: the evolution graph (13b) on top of this; varieties of varieties.
13b. ✅ **Evolution graph** (built Dec 2026, ui/evo_graph.py, V key; removed again in Dec 2026,
    its job folded into the Plants list: see "Open decisions"): first version done. Hubs
    for each kind of plant (Trees, Shrubs, Grasses & sedges...), species around them, varieties
    branching off their species; a force layout that settles on its own and keeps itself in
    view until you pan or zoom; drag nodes, drag to pan, wheel zoom, click for details (what
    sets a variety apart, when and where it first appeared, how many now). Unidentified ones
    are "?" circles; died out (none for a whole year) fade. Drawn at half resolution with no
    smoothing and scaled 2x, so it's pixel art like the rest. Still to do from the idea below:
    links labeled with the trait, a node's genes against its parent's, crosses from the lab garden (21),
    varieties of varieties.
    The original idea: an Obsidian-style graph view in the journal or lab:
    nodes you can pan, zoom and drag, joined by links, that settle into place with a gentle
    force layout. Each node is a stage in a lineage: the real starting species, then each
    variety that branched off it (and, with the lab garden in 21, the crosses you bred). A node's size is how
    many are alive now, its color is its flower or leaf color, and faded nodes are lines that
    died out. Links show which came from which, labeled with the main trait that changed
    ("taller", "frost-hardy", "white flowers"). Click a node to open its page: its genes
    against its parent's, where and when it appeared, a picture. Varieties you haven't
    sampled yet stay as "? ? ?" nodes, so the graph is also a map of what's left to find.
    Over a long game it becomes the record of what this world evolved into (see "evolving
    fiction" in section 8). Could share its drawing code with the underground network
    view (17), which is a graph too.
**Phase 3: plant brains (ML part 2)**
Order (Dec 2026): the brains first, then the tree and fungus network, then the field-guide
brain, which can then also learn from what the network shows.
15. ✅ **Plant brains** (Dec 2026, sim/brain.py): every plant carries a tiny neural network
    (6 inputs, 5 hidden, 4 outputs: 59 weights) in its genes. It models what real plants do
    with hormones (plasticity), not thinking: it reads **light, dryness, how close frost is,
    day length, whether days are getting longer, and its age**, and splits its effort between
    **growing** toward the light, **roots**, **seeds** and **hardening** off for cold (softmax
    shares). Each plant rethinks every 4 days.
    - *What the choices do:* an even split is exactly the old fixed rules; leaning one way makes
      that response up to 60% stronger and the others weaker: less shaded out, fewer drought
      or frost deaths, more seeds. Seeds have a real cost: leaning into seed shortens life a
      little, holding back lengthens it. So species still behave like the real ones.
    - *Instinct (supervised learning):* real species already have these responses, so each
      starts from a brain trained once by backpropagation (from scratch in numpy, 0.7 s) to
      copy textbook behavior: seedlings in shade stretch, dry ground means roots, frost and
      short days mean hardening, long summer days mean seed once grown. Error ~2%.
    - *Evolution (neuroevolution):* every first plant is the instinct plus variation; seeds
      inherit their parent's weights with small mutations, and the world selects. The seed bank
      keeps one real brain per 16x16 patch (brains can't be averaged).
    - *Results (20-year test):* plant counts by kind stay within ~10% of the old rules. Evolution
      reshapes the instinct: summer seeding strengthens, drought rooting weakens where
      droughts are rare. Regional differences are still small after 20 years (seeds mix
      widely); the brain inspector (16) is where they'll show.
    - The inspector shows what an identified plant is putting its effort into right now.
    - Cost: ~+35% per sim day (69 vs 51 ms at 160k plants); frame times unchanged.
16. ✅ **Brain inspector** (built Dec 2026, ui/brain_page.py): the Brains page of the journal.
    - Every plant sample studied at the lab has its brain read: the plant's own evolved weights
      and what it was sensing when you took it. You can now sample plants you already know
      ("the lab can read its brain"), so you can compare the same species from different places.
    - The page draws the network (senses, 5 hidden units, effort), with each link glowing by
      how hard it pushes right now (warm up, cool down). Sliders set the situation (light,
      dryness, cold, time of year, age), with ready-made ones: where it grew, a shaded
      seedling, a dry summer, an autumn chill, long summer days.
    - Its choice is shown beside its species' instinct and the old fixed rules (an even split),
      and in words: "In a dry summer, it puts 58% more of its effort into seeds than its
      instinct would", plus how far its weights have drifted.
    - **To revisit (Dec 2026):** the layout is confusing to read; rework it in the polish
      phase (4b) so it explains itself better.
    - Later: pin one brain to compare two side by side; run "fixed rules vs evolved" plots in
      the lab garden (21) to see which survive; the genes bench of the lab (below) is where
      this page will live once the lab has an inside.
17. ✅ **The underground network** (built Dec 2026, sim/network.py, ui/network_page.py):
    - *Mycelium:* each tree fungus (Fly Agaric, Chanterelle, and the new King Bolete, which
      partners with conifers and oaks alike) has a density per 4x4-tile patch of soil. It starts
      where spores land among host roots, thickens toward what the roots there can feed, and
      creeps into neighboring patches with host roots (a few a year), so old forest is threaded
      through and young groves aren't. It dies back without hosts; fire kills most of it.
      Tree mushrooms only come up where it's thick.
    - *What flows (message passing on a grid graph):* sugar spreads step by step from grown
      trees in the sun to shaded seedlings of host trees (they get shaded out up to 70% less);
      water from the fungus cuts drought deaths of linked trees (up to 35%); a drought signal
      hops from patches where linked trees are drying, a few patches a day.
    - *Brains:* the signal is a 7th brain input. The instinct is trained to ignore it (there's
      no textbook answer), so whether trees listen is up to evolution.
    - *Research:* clues first (mushrooms only ever near certain trees; seedlings thriving in
      shade too deep for them). R digs a root sample; at the lab it shows fungal threads, and
      the first ones announce the network. The journal's Underground page lists the fungi
      you've traced and your samples, with a pixel map: dig spots at first, the whole network
      after 3 samples with threads. (There was an Underground overlay too, an x-ray of the
      threads in the field; since Dec 2026 it's a dev tool only.) The inspector says which traced
      fungi link a tree. Field notes say what's settled and what's argued about.
    - *Results (20-year test):* plant counts by kind within ~7% of before; the network costs
      ~4 ms a sim day. Networks form over the first few years (the biggest Fly Agaric network
      links ~500 trees by year 8).
    - *Added after reading up (Dec 2026):* an **arbuscular network** (AM), the commonest kind
      in real life: it lives inside the roots of most grasses, wildflowers and shrubs (and maple,
      juniper, willow), spreads fast and makes no mushroom, so a root sample is the only way to
      find it. **Soil matters:** the network helps most on poor soil and little on rich soil
      (help and water scaled by about 1.0 down to 0.15). **Indian Pipe**, a white wildflower with
      no green leaves, lives only where tree-fungus threads are thick in deep shade, stealing
      their sugar (a mycoheterotroph). New trees: **Ponderosa Pine** (dry hills, thick fire bark)
      and the old pine renamed **Lodgepole Pine** (serotinous cones). Chanterelle no longer
      claims maple (maples are AM). Field notes are stronger on what's debated (a 2023 review
      found tree-to-tree transfer and warning claims often overstated).
      20-year test with all of this: plant counts by kind within ~5% of before; Indian Pipe
      holds on at a handful of plants; the network now costs ~17 ms a sim day (the arbuscular
      layer covers ~100k grasses and flowers): worth speeding up in polish (4b).
    - *Later:* experiments (cut a link, plant a seedling by a hub vs alone) with the lab tools
      in Phase 5; insect attack signals once herbivores (19) exist; cooperation vs cheating
      (trees that take sugar and don't give) as an evolving trait.
18. ✅ **Field-guide brain** (built Dec 2026, sim/guide.py, render/looks.py, ui/guide_page.py):
    the guide names plants in the field, like a plant-ID app. The lab is the ground truth; the
    guide only knows what your studied samples taught it.
    - *What it sees:* 18 numbers measured from the plant's picture as drawn right now (height,
      width, fullness, overall and top color, share and color of flowers/berries/autumn
      leaves, white) plus its spot (wet ground, shade, warmth, in water). It's told the kind of
      plant for free (anyone can tell a fern from a grass) and picks among those species.
    - *Learning:* every plant sample studied at the lab is one labeled example (up to 800 kept).
      Two guides: **Matching** (3 nearest samples vote; works from the first sample) and a
      **Small network** (18 -> 24 tanh -> softmax, Adam, weight decay; the lab trains it after
      30 samples of 3+ species). You pick which one you carry.
    - *Honest grading:* cross-validated accuracy (each sample hidden in turn), what it mixes up,
      what it relies on (accuracy lost when a feature is scrambled), species to sample more of,
      and your samples squashed to 2D (PCA) as it sees them.
    - *How bold (A/D):* confidence is discounted by how far a plant is from everything you've
      studied. Cautious / balanced / bold trade naming more plants against being fooled by
      species you've never studied (precision vs recall), measured on your own samples by
      hiding whole species.
    - *In the field:* the inspector shows its name and how sure ("Spruce?" when unsure, "maybe X
      or Y"), "doesn't know it" when nothing studied looks like it, and "Named at the lab" for
      plants you sampled. Taking a sample says what the guide thinks; the lab visit marks it
      ("your field guide had 5 of 6 right; it took X for Y").
    - *Results:* with ~90 samples of 17 species, about 85% right; plants of a species only ever
      sampled in summer go unrecognized in winter (sample in every season). With 800 samples
      it's 95-97% right.
    - *Later (polish):* a training-curve plot for the network; species that look nearly the same
      in pixel art (several grasses) make "fooled" common: could add finer features (leaf
      texture, seed heads).

**Phase 4: critters (the bulk of the game, Dec 2026)**
Animals are where the world comes alive. The goal is one tangled web, in the spirit of games
where creatures go about their own lives and deal with each other whether you watch or not
(Rain World, Horizon): you're a visitor in a working ecosystem, not its center.
- **Everything is linked:** a food web (plants <- plant eaters <- predators, plus scavengers),
  seeds carried by animals (birds drop berry seeds under their perches, jays and squirrels bury
  acorns and cones and forget some), signals heard across species (a jay's alarm call sends
  every small bird into cover), competition for the same food, mobbing a predator, cover and
  shelter from plants. Each kind's relations are data (what it eats, fears, flocks with).
- **Two levels of detail:** near you every animal acts moment to moment (steering, hopping,
  flushing, flocking). Everywhere else the same animals live on a cheaper daily schedule, so
  the world keeps going when you're away. Every animal is a real individual, never spawned in
  for show.
- **Brains:** each animal has a small neural network that picks what to do (forage, rest,
  flee, join others...) from what it senses. Like plants, a species starts with an instinct
  (trained once by gradient descent to copy textbook behavior), and young inherit their
  parent's brain with small changes, so evolution tunes it by region and by what hunts there.
- **They react to you:** each kind has a flight distance (move slowly, stand still, stay in
  cover to get closer), and alarm calls spread. No fail state.
- **Realism:** real species, simple names, real behavior (robins on lawns after rain, jays
  caching acorns, deer browsing saplings), with field notes saying what's settled.

19. **Critter shell + first birds** (Dec 2026): the framework every animal will use (data
    files, one store for all animals, the two levels of detail, senses, brain, alarm calls,
    food from the plants, seed carrying) and two birds to prove it: American Robin (worms and
    bugs on the ground, berries in autumn; spreads berry bushes) and Steller's Jay (acorns and
    pine seeds, caches them so oaks and pines spread; loud alarm calls everyone listens to).
    ✅ Built: `sim/critters.py`, `sim/critter_brain.py`, `data/critters/birds.toml`,
    `render/critter_art.py`.
    - Near you (within 28 tiles, live speed) each bird is simulated frame by frame: it hops,
      flies arcs between perches, feeds, sings and flushes. Everywhere else it is handled
      once a day, with its brain's choices as how the day is split.
    - Plants say what they feed (`fruit`). Territories set nest spacing (robin 40 tiles,
      jay 64); birds that can't nest wait as floaters.
    - 15-year run: about 100-130 robins and 35-45 jays, level from year 6. At year 10 shrubs,
      broadleaf trees and conifers are within about 4% of a run without birds. Cost is about 6-18 ms per game day, rising
      with the plant count because the daily scan reads every plant.
19b. **Animal research** ✅ (Dec 2026): how you learn the animals. You
    can't take a sample of an animal, so the research works a different way, but it ends in
    the same journal and the same kind of field guide. Built: `sim/fieldwork.py`,
    `sim/signs.py`, `ui/animal_page.py`, the animal guide in `sim/guide.py`.
    - *Field notebook:* watched animals, recorded calls and signs go in a notebook (20 pages),
      studied at the lab with E like the backpack (half an hour a page). Two records of one
      kind (`NAME_AFTER`) and the lab names it.
    - *Watching (hold Q, pointing at an animal):*
      - Only at the live speed. Closer is quicker (about 4 seconds at 5 tiles, out to 14).
        Walking while you watch is slow going, and so is the dark.
      - Come within its flight distance and it flees: "saw you and fled".
      - Once your notes are in, keep watching: each new thing it does is added to them
        ("Noted: flying off").
      - A bar above the controls line shows how far along you are.
    - *Calls (C):* press C within a few seconds of a call within 18 tiles to record it. Each
      kind's calls are data (`calls`: song, alarm, call, drum).
    - *Signs (E):* made by the simulation where the animals really are:
      - tracks on snow or mud
      - droppings (a hunter's full of what it ate)
      - molted feathers (three times as many in late summer)
      - owl pellets under the roost
      - a red squirrel's midden by home
      - fur or plucked feathers where a hunter made a kill, live or away from you
      They weather away (tracks in 3 days, a pellet in 40); at most 2,500 lie about. Tracks
      and middens are sketched and stay; the rest you bag. The lab says who left it and
      what it ate.
    - *Animals page (journal, 2):* birds and mammals.
      - The unnamed ones show the records the lab has so far.
      - A named one gets a picture, field notes, where it lives, when it's active, what it
        eats (learned from its signs), the calls you've recorded, the signs you've found,
        where, when and at what time of day you've found it, and how many live here now.
      - *Behaviors to witness:* a checklist made from everything the simulation can show it
        doing (`behaviors()` in `sim/critters.py`): "stalking, low and slow", "making a
        kill", "asleep on the water, head tucked under a wing", its calls...
    - *Animal field guide (ML):* a second copy of the field guide that learns from the
      animals you watched. What it sees (16 features): size (young ones smaller), back,
      belly and head (or tail) colors (the hen mallard, the white winter hare), whether it
      was up high, on the water or flying, how dark it was, and shade and wet ground. It's
      told bird or mammal for free. It names animals in the inspector, with how sure it is,
      and the lab marks it ("your animal guide had 5 of 6 right"). G on the Field guide page
      switches to it: the same scores, mix-ups (mule and white-tailed deer) and picture.
      In a test with 120 watched animals it was right 96% of the time (the network 98%).
    - *More signs:* twigs bitten off by deer (torn ragged: no top front teeth) and by rabbits and
      hares (snipped clean at a slant), a woodpecker's fresh wood chips, a cone a squirrel
      chewed to the core, and in spring nests, dreys and dens at home while there are eggs or
      young in them (a sign of the season: gone by summer). Mammals walking near you on snow or
      mud leave a line of prints as they go (`_live_tracks`).
    - *Binoculars:* the lab lends you a pair once it has named an animal. You can watch from
      twice as far off (28 tiles), well outside an animal's flight distance.
    - *Range map:* each animal's page has a little map of the world with every place you've
      found it (the lab marked with an x).
    - *Counts (V, then V again):* walk a route and every animal you see (within 12 tiles) or
      hear calling is tallied, each one once. At least 40 tiles, or the count doesn't stand.
      Start within 12 tiles of an earlier route's start and it's that route again. Each
      animal's page charts your counts (per 100 tiles walked, a color per route) through the
      seasons and years, beside a faint line of how many really live here (`Critters.history`,
      every 4 days): so you can see how well your counts follow the truth.
    - Moved on:
      - *Reading animal brains* goes with 19f: the lab fits a model of an animal's choices to
        what you've watched it do (how close it let you come, whether it heeded an alarm, what
        it ate when). The more you watch, the closer the fitted brain gets to the real one.
      - *Trail cameras* (Phase 5, hands-on): set by a game trail or a den, to catch the night
        animals and the rare ones passing.
      - *Rarity* comes with the rare animals themselves (19c, 19g, Phase 4c): the right place,
        season, time and luck (a heron at a quiet lake at dawn, a migrant passing in autumn).

19c. **More birds:**
    - Black-capped Chickadee: mixed winter flocks; it listens to the alarm calls of others.
      ✅ Added (Dec 2026). It heeds every alarm, gives a loud one of its own, hides seeds in
      autumn, and in winter leads mixed flocks (`mixes = true`: other small birds added later
      can join).
    - Woodpeckers: they need snags, so they tie into fire. ✅ The **Hairy Woodpecker** (Dec
      2026).
      - New food: grubs, a few in grown trees and many more in snags (fresh ones most) and
        fallen logs, so burned forest feeds more woodpeckers.
      - It clings upright to trunks and snags, taps for grubs, and drums in spring.
    - Great Blue Heron and ducks on healthy lakes. ✅ The **Mallard** and the **Great Blue
      Heron** (Dec 2026).
      - New foods: water plants (lilies, reeds, bulrush) for ducks, and fish in the shallows,
        more where the water is healthy (`life` in sim/water.py) and some in the sea shallows.
      - Mallards dabble on lakes and slow rivers and sleep out on the water (`roost =
        "water"`). Herons stand still in the shallows and along shores, stab at fish, and
        roost in trees; they're very wary.
    - 10-year count with the new birds (Dec 2026): chickadees ~200, mallards ~150 (both level
      off by year 6), woodpeckers 30-39, herons 9-11. Robins, jays, the ground animals and
      the plants stay about where they were. Cost: ~29 ms a sim day, up from ~23.
    - Still to do in 19c:
      - Owls at night, and hawks and falcons, the first predators of small birds. ✅ Owl and
        hawks added with the predators (19e); falcons still to come.
      - Migrants that pass through in spring and autumn: build them with the seasonal events
        (4c), which plan bird migration too.
      - Black-backed Woodpecker, the burn specialist that turns up only in fresh burns.
      - More small birds to join the chickadees' winter flocks: nuthatches, kinglets.
      - Female mallards (brown) and ducklings following their mother.
19d. **Ground critters:**
    - Squirrels: they cache cones, like jays. ✅ Started (Dec 2026): the **American Red
      Squirrel** in conifer forest (data/critters/mammals.toml).
      - Animals now have a group (bird or mammal) and a way of moving (`moves`): a climber
        bounds across the ground, runs up trunks and travels crown to crown, and when
        startled it dashes up the nearest tree and scolds.
      - It piles cones in a midden by home and forgets few of them. Its chatter is an alarm
        the birds heed too.
      - New food: mushrooms in autumn.
      - About 50-60 on the map over 10 years, with robins, jays and conifers unchanged.
      - More squirrels to add as tables in the same file: Douglas squirrel on the coast,
        gray squirrels in the oaks, flying squirrels at night, chipmunks and ground squirrels
        (these need a burrowing way of moving).
    - Rabbits: they graze meadows and hide in shrubs. ✅ Added (Dec 2026): the **Eastern
      Cottontail** (dry scrub, prairie, meadow) and the **Snowshoe Hare** (conifer forest,
      turns white in winter).
      - New way of moving: `run`. Ground animals stay close to cover, rest in it, and are
        most active at dawn and dusk (`active = "dusk"`).
      - When you come close a rabbit freezes first, then bolts to the nearest cover away
        from you.
      - New food: grass (grasses, sedges, low flowers), greenest in spring.
      - Litters: two a year for cottontails, one for hares.
    - Deer: they browse saplings, which shapes where forest can grow back. ✅ Added (Dec
      2026): **Mule Deer** (stotting bounds, dry and open land) and **White-tailed Deer**
      (gray-brown in winter, forest edges).
      - New food: browse (shrubs and young trees). Heavy browsing kills some saplings, fewer
        of them conifers, so deer slow regrowth where they gather.
      - They herd, graze in the open, and run 14-22 tiles when startled, with a snort and
        hoofbeats.
    - 10-year count with all the animals (Dec 2026):
      | | Year 10 | No animals |
      |---|---|---|
      | Cottontails | ~370, leveling off | |
      | Snowshoe hares | ~40 (only the conifer forest suits them) | |
      | Mule deer | ~65 | |
      | White-tailed deer | ~85 | |
      | Conifers | 2,625 (−7%) | 2,827 |
      | Broadleaf | 5,704 (−1%) | 5,753 |
      | Shrubs | 11,279 (+8%) | 10,479 |
      | Cost (ms a sim day) | 22.7 | 15.7 |
    - Still to do:
      - Deer sprites look a bit small next to the player: scale them up.
      - Deer wearing their own game trails.
      - Elk, moose and the rest (4c).
19d2. **Males and females** ✅ (Dec 2026): every animal is male or female (half and half),
    and only females nest or have young, with a grown male of their kind close by.
    - Where the real species look different, the art does too:
      - Bucks grow antlers from late spring, carry them through the autumn rut and drop
        them in late winter.
      - The hen mallard is mottled brown with an orange bill.
      - The female woodpecker has no red patch, and the female robin is paler.
    - Outside the rut, deer herd by sex: does with the young, bucks apart.
    - The inspector shows the sex only where you could tell by looking (antlers, colors).
      Otherwise it says "can't tell by looking".
    - Data fields: `female_colors`, `female_looks`, `antlers` (data/critters/README.md).
    - 10-year count: with only females breeding, numbers settle lower but steady, and none
      die out. Cottontails ~130 (was ~400), mallards ~65 (was ~150), chickadees ~150 (was
      ~200), robins ~90 (was ~110). Deer, woodpeckers and herons are about the same, and so
      are the plants.
    - Later:
      - Spotted fawns.
      - Bucks a little bigger than does.
      - Rutting bucks sparring in autumn.
      - Ducklings trailing the hen.
      - Male birds singing more than females.
19e. **Predators:**
    - Fox, coyote, hawk and owl, with a rare cougar or wolf. ✅ Added (Dec 2026):
      - **Red Fox:** rabbits, hares, squirrels, birds and lots of berries.
      - **Coyote:** rabbits, and deer fawns.
      - **Red-tailed Hawk:** rabbits and squirrels in open country.
      - **Cooper's Hawk:** small birds in the woods.
      - **Great Horned Owl:** hunts at night (`active = "night"`) and hoots in the dark.
      - **Cougar:** rare, shy, takes grown deer.
    - How hunting works:
      - A hunter's `prey` lists what it hunts. It takes prey up to its own size, and only
        the young of anything bigger.
      - Away from you, each day it catches prey in its range (a third of its territory). It
        catches more where prey is plentiful and out in the open. Prey feeding under cover,
        or keeping watch, is harder to catch. Young are easier.
      - Prey feels the danger: a map of where hunters range feeds the brains' danger
        input, so prey brains trade feeding against safety, and natural selection can tune
        that.
      - Hunters still hunt while resting (a hawk on a perch is watching). They burn energy
        at half the rate, and can cache leftovers (`stash`).
      - Wide-ranging newcomers arrive as a male and female pair.
    - Near you, hunts happen in front of you:
      - A fox or cougar stalks low and slow, then rushes. A hawk or owl swoops.
      - Prey sees the hunter coming: it flees and gives alarm calls, and other animals heed
        them.
      - A rush ends in a catch about a third of the time (less in cover). Then the hunter
        sits eating for half a minute.
      - New event `catch`, with a soft scuffle sound. Squirrels up a tree are safe from foxes.
    - Fixed along the way: ground animals no longer settle standing in a creek.
    - 15-year count (Dec 2026):
      | | Year 15 |
      |---|---|
      | Cooper's hawks | 3-5 |
      | Owls | 1-3 |
      | Red-tailed hawks | 0-2 (struggling) |
      | Foxes | 13-18 |
      | Coyotes | 7-11 |
      | Cougars | 2-4 |
      - Prey settles a little lower than before (cottontails 60-110, robins 50-70).
      - Plants are unchanged.
      - Cost: ~41 ms a sim day, up from ~29.
    - Still to do:
      - Red-tailed hawks often die out and come back: give them more room or prey.
      - No clear Lotka-Volterra cycles yet. Prey wobbles but doesn't swing. A hare-lynx pair
        (Canada lynx, planned in 4c) may show it best.
      - A "landscape of fear" that moves where prey lives, not only how it spends its day
        (plants would recover where hunters roam).
      - Wolves.
      - ✅ Tracks, scat and kills to find, for animals you rarely see (the cougar): done with
        the signs in 19b.
      - Small birds mobbing an owl or hawk.
    - A "landscape of fear": plant eaters avoid open ground where they're hunted, so plants
      recover there (trophic cascades: real, but how strong they are is debated, as with the
      Yellowstone wolves).
19f. **Reading animal brains** ✅ (Dec 2026): the Brains page for animals (G on the Brains
    page). Built: `fit` in `sim/critter_brain.py`, `AnimalBrain` in `sim/journal.py`,
    `ui/animal_brain_page.py`.
    - *Watching notes choices:* while you watch an animal (Q), every choice it makes (feed,
      rest, flee, join others) goes in your notes with how things were: how hungry it looked
      (a guess, a little off), how close you were, dark or light, cold, food and cover about,
      company and alarm calls. At most one every half second (a scared animal rethinks every
      moment). The watch bar shows how many you've noted. Asleep, an animal makes no choices.
    - *The lab fits a brain:* it starts from the species' instinct and nudges the weights by
      gradient descent until the brain would have made those choices, with a pull back toward
      the instinct (`PULL`) that weakens as the choices pile up. Watching the same animal again
      adds to its reading (up to 600 choices).
    - *How close it gets* (tested on ten minutes of watching every animal near you):
      | Choices | Gap to the real brain, in the situations it met |
      |---|---|
      | instinct only | 0.24-0.27 |
      | 15-20 | 0.16-0.21 |
      | 30-40 | 0.15-0.20 |
      | 60-120 | about 0.17 |
      With its notes in full it guesses held-back choices about as well as the real brain
      does (86-92%, where the instinct gets 68-85%: the animals choose at random now and
      then, so no brain gets them all). With few choices it's sometimes further off than the
      instinct (10-25% of readings), so the page says when to watch longer.
    - *The page:* the network as on the plant page, sliders for the eight senses with ready
      situations (you close by, an alarm call, quiet feeding, full at nightfall, a winter
      morning, and where you watched it), its choices beside the instinct's, how many held-back
      choices it guessed, how it differs from the instinct in words, where it stands among
      others of its kind you've read (the jumpiest, the boldest), and how many hunters range
      where it lives. Unnamed animals show as ? ? ? with how they looked.
    - Later:
      - A species page that pools all your readings of one kind, region by region (a
        hierarchical fit: each animal's prior is the average of its kind, not the instinct).
      - Notes on what it ate and when, and how close it let you come, as their own readings.
19g. **Fictional creatures** (set aside, Dec 2026: comes back with the story, Phase 4d, and
    with the fictional plants; whether the player becomes an alien may change what fits): a
    few very rare made-up animals to reward exploring, kept clearly separate from the real ones.

**Phase 4b: polish (after the critters, Dec 2026)**
Time set aside to bug fix, play-test every feature and refine them before the hands-on parts:
the brain page layout (16) first on the list.
- Done (Dec 2026):
  - ✅ Rabbits and hares redrawn: round and hunched with tall ears and a white puff of a tail,
    so they no longer read as squirrels (render/critter_art.py).
  - ✅ Bird sounds come only from real birds: the old background birdsong loop (from before
    the birds existed) is gone, so every song you hear is a bird near you that you can find
    and record (C). To make up for it, perched birds sing more, most of all in a dawn
    chorus for two hours after sunrise, and less at midday while they feed.
  - ✅ Recordings: every call you record is kept to hear again: Journal, Animals, "Your
    notebook" at the top of the list, which also shows the pages waiting for the lab.
  - ✅ Fog: soft banks drifting on the wind instead of a flat grey sheet, thin around you
    and thicker out toward the edges of the view, and dimmed at night (render/atmosphere.py).
    Later idea: fog that pools in valleys and over water, and lifts as the morning warms.
  - ✅ Trails: only in the mountains (above the treeline, little to hide it) does a trail fade
    to faint, cairns only. Through scrub, prairie and dunes it stays a trail, with cairns as
    well. A trail is always drawn a little paler than the ground beside it, so it shows on
    tan scrub and sand as well as on dark forest floor. Saved worlds get the new cairns when
    they load.
- Network listening (17): after 20 years trees still ignore the drought signal (a shift under
  0.3%): few tree generations, and the warning arrives about when they feel dry ground anyway.
  Make it arrive earlier or pay off more clearly so listening can visibly evolve.
- Network speed (17): ~17 ms a sim day since the arbuscular layer joined (it was ~4 ms).
- Animal speed (19): the daily animal step is ~41 ms a sim day with 17 kinds, hunters
  included (~16 ms without animals). The food scan over every plant, feeding (box sums per
  kind) and arrivals cost the most; look at them with the rest.
- Mushroom counts: about 330 at year 20, against about 950 before the network existed. Tree
  mushrooms come up only where threads are thick. Check that you still come across them often
  enough while hiking.
- ✅ Journal, Plants and Web of plants (13b) felt too alike (Dec 2026): the web is gone (for
  now) and the Plants list does its job. A species with varieties shows a + and opens (D, or
  click it again) into an indented list of them; A closes it. Each variety has its own page:
  what sets it apart, a picture (white forms drawn white), when and where it first turned up,
  when you identified it, and how many are alive now (or waiting as seed, or died out). Ones you
  haven't identified are "? ? ?" lines with a hint to go and find them.
- ✅ Dev tools out of the game (Dec 2026): the data overlays (O) only with config.DEV_TOOLS,
  and the plant counts gone from the status bar (they're on the journal's Populations page).
  The speed keys are next (see "Making camp").
- ✅ "New" marks (Dec 2026, Journal.fresh): what the lab just taught you (a species or variety
  identified, an animal named, a new water reading) is tagged "new" in its list, and its page's
  bookmark gets a gold dot, until you've looked at it and moved on (or closed the book).
  Still to do: marks for brains read and root samples.
- River & lake health (11b): rework the hands-on parts: stepping stones at fords, bank
  cuttings, and clearing log jams. Keep water sampling and the Lakes & Rivers page as they
  are. The simulation underneath (mud, warmth, nutrients, algae) can stay too. What should
  change is still to be decided: play-test them first and note what feels off.
- Underground network (17): revisit the loop: dig root samples, study them at the lab,
  trace the fungi, picture the network on the journal's Underground map. It may not need
  changing. The one idea so far: make its pictures (the map on the journal's Underground
  page, and the dev overlay) look more like a web underground, with threads branching and
  joining tree to tree, and less like a tinted map.
- Game text (low priority): read through all the text in the game and simplify the language
  so it all sounds the way it should. That covers the inspector, HUD messages, journal pages
  and field notes, species `notes` and the loading screens.
- "New" marks in the journal: after studying samples at the lab it's hard to see what you
  just learned. Put a small "new" tag next to each species (and variety) identified since you
  last opened its page, in the Plants list and its category heading. The tag clears once you
  look at that species' page. The lab could also list what each study turned up.
- Sound bugs (noticed Dec 2026, low priority):
  - Making a new world (N) keeps playing the old world's sounds over the loading screen.
    Stop or fade every channel before building the new world.
  - ✅ Bird chirps with no birds in sight: the background birdsong loop is gone (see above).

**Phase 4c: many more species (after the polish, Dec 2026)**
A big push of new real species, plants and animals, so every walk turns up something new.
- *Bulk:* fill out each biome with common real species. More trees, shrubs, wildflowers,
  grasses, ferns, mushrooms and water plants per region, coast to plains. Then the animals
  planned in 19c-19e that aren't in yet.
- *Real but rare plants:* species that spawn rarely and only in the right place, for example:
  - orchids in old forest (calypso, lady's slipper)
  - rare alpine cushion plants
  - a bog plant at one wet spot
  - a plant that only comes up after a fire
  This builds on 6g, rare finds.
- *Real but rare animals:* the same idea for animals:
  - a wolverine or lynx high in the mountains
  - a pika in the rock fields
  - a rare migrant bird passing through for a few days
  - a cougar seen once in a long while
  Each has its own habitat, season and time of day, so finding one takes knowing where and
  when to look.
- *How rare spawning works:* a handful per world, not one per screen. Rarer the farther from
  the lab and the harsher the place. Some appear only after an event (fire, flood, a wet
  spring). They still follow the same rules as everything else (niche, seasons, food), so
  nothing just pops up.
- Every new species gets real field notes, simple names and the same data-file setup
  (data/species/, data/critters/).
- *Not everything in every world:* each world gets a random share of the rarer plants and
  animals (a few kinds always, the rest by chance and by what the map offers). Filling the
  whole journal then takes several worlds, which gives a reason to start new ones (N keeps
  the journal). The journal could show "not found in this world" so you know when to move on.
- *Ground animals* (adds to 19d-19e): elk and moose (the larger deer; white-tailed and mule
  deer are in, 19d), red fox, black bear and grizzly, bobcat and Canada lynx.
  - Deer and elk browse saplings and shape where forest grows back.
  - Bears eat berries (huckleberries above all), fish and carrion, and dig for roots.
  - Foxes, bobcats and lynx hunt the small animals: lynx and snowshoe hare cycle together.
  - Big ones should be rare and wary: often you find only tracks, scat or a rubbed tree.
- *Lake and river animals:* beavers (they fell trees, build dams and lodges, and their ponds
  change the river: ties into rivers and water health, 11b) and western painted turtles
  basking on logs. Later maybe river otters, muskrats, frogs and salamanders, and fish
  (trout and salmon) beyond the rising fish already drawn.
- *More ferns:* bracken is the only one now. Candidates: western sword fern (the big one of
  coastal forest floors), lady fern, deer fern, maidenhair fern, licorice fern (on mossy
  trunks), oak fern.
- *Seasonal plants:* huckleberries (berry season in the mountains, a magnet for bears and
  birds), and more plants that come and go with the year: spring ephemerals that flower
  under bare trees and vanish by summer, and late-summer bloomers.
- ✅ *The beach and the sea* (Dec 2026; sim/shore.py, sim/critter_sea.py):
  - The tide: two a day, bigger and smaller over two weeks (spring and neap tides). The
    inspector says where it's at near the sea. Waves roll in, run up the sand and wash back
    (render/life.py), a tile further up the beach at high tide; you hear the surf from well
    inland.
  - Rocky points with boulders, and tide pools in the rock you can see into at low tide.
  - Animals: Western gulls walk the tideline and stand about on the shore, flocks of
    sanderlings run after the waves on the wet sand, harbor seals swim,
    dive for fish and haul out on the rocks (pups born in spring by the usual breeding),
    harbor porpoises roll past out at sea, purple shore crabs come out at low tide and
    scuttle into the water, ochre sea stars sit in the pools. A "Shore life" journal page.
  - Washed up: shells, kelp (sand hoppers under it feed the gulls and crabs), driftwood and,
    now and then, a float, a bottle or an old net, many more after a storm. E carries the
    trash off.
  - Gray whales are left for the seasonal events below.
- ✅ *Sampling the sea, and the microscope* (Dec 2026; sim/ocean.py, sim/plankton.py,
  data/plankton.toml, ui/waters_page.py):
  - E on the sea fills a jar, as for a lake or river. The coast is split into named stretches
    (Gull Beach, Kelp Point...). A sea jar tells you its warmth, saltiness, clarity,
    nutrients, oxygen and pH, and the currents when you filled it: the coastal current (south
    in spring and summer, north in winter) and the tide flooding in or ebbing out.
  - The sea changes through the year: spring and summer upwelling (cold, rich, low-oxygen,
    slightly acid water rising from the deep), a diatom bloom after it that feeds the coast
    (more fish for the seals and gulls), red tides in warm, calm spells at the end of summer,
    storms clouding the water, and fresher, muddier water off a river's mouth.
  - Every jar (fresh or sea) goes under the microscope at the lab: about 30 kinds of small life
    are counted, with a drawing and a note on each. Fresh water gets a score from the animals
    off the bed (mayflies and stoneflies in clean water, bloodworms and sludge worms in dirty),
    sea water which plankton lead and a warning about toxin-makers (the shellfish monitoring
    real scientists do). The journal's "Lakes & Rivers" tab is now "Waters".
  - Still to do: a microscope view at the lab with the organisms drifting about; the plankton
    as something the field guide can learn to tell apart (ML); rivers that reach the sea in
    more worlds (most end in lakes now, so river plumes are rare).
- ✅ *Making camp: waiting and watching* (Dec 2026; sim/camp.py): a game you can leave
  running and look in on now and then. You carry a folding chair and a few matches.
  These are for sitting still, not for survival: nothing gets cold or hungry.
  - B makes camp where you stand (not on the trail). The chair unfolds,
    and a ring of stones with wood laid in it goes in front, on bare ground or grass, away
    from overhanging branches. B back at your camp packs it all up. There is one camp at a
    time.
  - E at the chair sits you down; walking or E gets you up. E on the ring lights the fire or
    puts it out. You can't light one in a dry spell, a gale or a storm ("a spark could start a
    wildfire"). Rain puts it out unless you're sitting by it. While you sit by it you keep it
    fed. Left alone it burns down to embers and goes out within a couple of hours. It never
    spreads (it isn't part of sim/fire.py).
  - Animals are far less wary of someone sitting still, so they come closer and carry on.
  - After 25 seconds with no input (config.QUIET_AFTER) the screen goes quiet: just the
    world, and the time faint in a corner. Only a key brings it back (not the mouse).
  - While you sit, the camp log is a panel on the left of the screen, kept up to date: the
    animals that came by, how close they came and what they were doing; the calls you heard;
    the tide turning; the weather. Animals and calls you haven't named yet are described, not
    named. It deliberately has no clock of how long you've sat and no sunrise or sunset notes,
    so sitting feels unhurried.
  - At night the fire throws a flickering pool of warm light, with smoke and sparks. You hear
    it crackle up close.
  - ✅ Camp spots that remember (Dec 2026, Site in sim/camp.py): a spot becomes part of the
    land the more you come back to it. Each day you sit there counts as one visit, however
    long you sit, so leaving the game running doesn't wear it bare in an evening.
    - The ground wears in a circle about 2.5 tiles round the chair: flattened grass, then
      packed, pale bare earth in the middle (world.wear, drawn like the burn scars). Fewer
      seeds take there, only low grass where it's well worn, none at the very middle, and
      tall herbs get trampled. Nothing grows up under the chair itself.
    - The animals there get used to you: sitting at a spot you've visited often, they're about
      half as wary again as at a new one (sim/critters.py).
    - A fire ring that's held a few hours of fire stays when you pack up: blackened stones round
      old ash. Make camp within 3 tiles of an old spot and you're back in it, facing your ring.
      A short fire leaves just a scorch mark, where fireweed may come up.
    - Left alone, a spot heals: the wear fades over months, and in about a year the grass has
      mostly closed over it. An old fire ring stays.
    - The inspector describes the spot in words (a fresh spot... your old spot), never numbers.
  - Still to do for camp spots: trust per animal, learned by its brain (the same deer coming
    back to your spot evening after evening, the way a sit spot works in real life), rather
    than a flat calm for the spot; a worn path forming between the trail and a spot you use a
    lot; birds that learn your spot (a chickadee perching on the chair).
  - Ideas: the camp log as journal pages (a "Sits" tab: where and when you sat, what came);
    a kettle; stargazing on clear nights (lie back: the sky
    turns); and a scorched ring left where a fire was, which grows back over a year.
  - Planned: speeding up time only from the camp chair. Sitting is the one place time may
    run fast (an hour, a night, a season passing while you watch), and getting up brings it
    back to live. Out walking, time runs at live speed only. For now the speed keys (Space,
    1-6, the . key) stay everywhere as a dev tool; when this is built they go behind
    config.DEV_TOOLS like the overlays, and the chair gets its own gentle choices (for
    example "sit a while", "until dusk", "through the night").
- *Seasonal events:* things that happen for a few days or weeks a year, so the calendar
  matters and there's a reason to come back to places:
  - Bird migration: flocks passing through in spring and autumn, rare visitors among them.
  - Gray whales passing offshore in spring and autumn (spouts on the horizon).
  - Seals pupping on the beach in spring and early summer (pups are born now; still to do: a
    pupping beach that fills up for a few weeks).
  - Away from the sea, still to think through: monarch butterflies passing in late summer,
    salmon runs up the rivers in autumn (bears and eagles come to the river), elk bugling
    in autumn, a mass bloom after a wet spring, mushroom flushes after autumn rain.
  - Open question: sea turtle hatching. Sea turtles don't nest on Pacific Northwest
    beaches (their nesting beaches are much warmer), so it breaks the realism rule.
    Realistic stand-ins: surf smelt spawning on the beach, salmon runs, or seal pups.

**Phase 4d: the story (after the new species, Dec 2026)**
Why is this person out here researching? Give the game a reason, told lightly so it stays calm
and open-ended (no fail state, no deadlines).
- One idea: the player isn't a human scientist but an alien learning about Earth. This fits
  what's already built:
  - Every plant starts unknown and gets named only once you've studied it.
  - The field guide is a brain that learns from your samples.
  - The lab could be the alien's outpost.
  - Simple names and plain descriptions ("small gray bird, orange breast") read naturally as
    an outsider's notes.
- Questions to settle:
  - Who is the player, and why are they here?
  - Who are the notes for?
  - Is there an arc (arriving, learning, a report sent home), or only the setting?
  - How is it told: journal entries, lab notes, the occasional message?
- Fictional plants and creatures (later in the plan) may fit the story too.

**Phase 5: hands-on (after the ML, Dec 2026)**
The interactive parts come last, once the machine learning (evolution, plant brains, the
underground network, the field-guide brain and critters) is in: they then have all of it to
work with.
20b. **Inside the lab** (ideas, Dec 2026): walk in through the door, and study at the
    equipment instead of pressing E at the door. Three benches, one per kind of research:
    - *Water bench*: sample jars, test strips, the readings and charts of the Waters page, and the microscope.
    - *Plant bench*: microscope and pressing table: identifying species and varieties.
    - *Genes bench*: reading brains and genes (the brain inspector, 16), later breeding (21).
    Open question: all three from the start, or unlocked as you go (for example, the genes
    bench opens after identifying 10 species, the water bench after the first jar)? Unlocks give
    a sense of progress and teach one thing at a time; having them all keeps it calm and
    open-ended. Leaning toward: plant bench from the start, the others opening the first time
    you bring back something that needs them, so nothing is locked behind a grind.
21. **Lab garden & breeding**: grow samples in beds by the lab, cross two plants, pick which
    seeds to keep, and watch traits shift over a few generations (selection by hand). A
    good variety can be planted back out in the world.
22. **Experiments** (moved from Phase 2, Dec 2026): a lab tool to set up a 5-year drought or
    raise a mountain on purpose, and watch the plants evolve to cope.
23. **Care actions & tools**: what knowing a plant lets you do (see "What research unlocks" in
    section 8): replanting burns, seeding meadows, and simple tools (plant seeds, water, chop).
    Bank cuttings, stepping stones and log jams (11b) were the first of these.

### Species to add later (Dec 2026)
Candidates that fit the network and the biomes; the user has more of their own to add here.
- **Douglas Fir**: the classic tree of the network studies (big hub trees linking seedlings).
- **Western Red Cedar** and **Western Hemlock**: shade-tolerant giants of wet old forest
  (cedar is AM, hemlock ECM: two networks side by side).
- **Paper Birch**: a quick pioneer after fire, ECM; the birch–fir sugar-sharing studies.
- **Coralroot** or **Pinesap**: more plants that live off the fungus, like Indian Pipe.
- **Matsutake** or **Truffle**: tree fungi found by smell or digging, not by sight.
- (Your picks: to be added.)

### Extras for later
Fire (and plants that need fire to sprout) · disease · pollinators · bigger maps ·
rotating camera · time-lapse recording. (Save/load: done, sim/save.py; more than one save slot later.)

---

## 8. Open decisions

- [x] Tech: Python + pygame-ce + numpy
- [x] Graphics: isometric pixel art, drawn by code
- [x] Your role: **a hiker / forager / researcher** (Dec 2026). Explore biomes, forage samples
  from unknown plants, study them at a lab base. (Trail work and fire could still come back as
  side activities.) The ideas that led here:
  - **Trail maintenance worker**: clear overgrowth, keep paths open, plants keep reclaiming them
  - **Wildfire fighter / fire manager**: firebreaks, controlled burns, fire-adapted plants
  - **Scientist**: survey plots, tag plants, collect samples, read genes & brains with instruments
  - **Gardener**: plant, water, shape the land
  - **Forager**: wander and gather berries, flowers, mushrooms, seeds; learn which plants are
    useful or dangerous; carry seeds to new places (which plants then spread from). Fits a
    survival/crafting loop and makes knowing your plants matter.

  All five share the same base: walk around, look at things, use a tool on a tile.
  So the character gets a swappable "tool" slot later, and the role can be picked once the world is alive.
- [x] Realism vs. charm (Dec 2026): **real species, plus a few rare made-up ones.** Every common
  plant is a real Montana / Northwest species with real field notes; only a handful of very rare
  finds (6g) are invented. **Later, evolving fiction:** Phase 2 evolution lets real species drift
  into new varieties of their own, so a world played long enough becomes unlike any real place.
  That's a reason to keep playing: see what this world turns into.
- [x] One plant per tile; big plants (oaks) cover 2x2
- [x] Obstacles: boulders, fallen logs, and cliffs you can't climb (6b).
- [x] Map size & speed: 512×512 with paged drawing (6b): ~30 s new game, ~21 ms per simulated
  day for ~100k plants, ~3-4 ms per frame. Startup could use a progress screen.
- [x] Side loops (trail upkeep, river & lake health) are optional care with **no fail state**:
  slow change, nature heals on its own, neglect means a different world, not a lost game.
  (Dec 2026)
- [x] What research unlocks (Dec 2026):
  - **Care actions:** knowing a plant lets you plant and use it (bank cuttings already work this
    way; more to come: replanting burns, seeding meadows).
  - **Lab garden & seeds:** identified species can be grown and crossed in beds by the lab
    (21, Phase 5).
  - **Uses, food & medicine:** journal pages gain each plant's real traditional and modern
    uses (berries, teas, remedies, fibre) as you study more samples. Knowledge, not survival:
    nothing you need to eat or cure.
  - Not tools for now (no gear progression).
- [x] Danger (Dec 2026): **purely calm.** No health, stamina or harm; storms, poisonous plants
  and getting lost are scenery and things to learn about (a poisonous plant's page says so),
  never a cost to you.
- [ ] Rename the project? Keeping "Pixel Brains" for now (Dec 2026); decide once Phase 2 shows
  how big the ML side feels in play. (Ideas: Understory, Field Notes, Verdant.)
