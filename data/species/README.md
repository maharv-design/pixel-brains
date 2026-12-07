# Species

Every plant and mushroom in the game is a table in one of the `.toml` files in this folder. The
game reads them all when it starts (`sim/species.py`) and checks every value; a mistake stops
it with a message naming the file, the species and the field.

The files are grouped the way the journal is (trees, shrubs, grasses...), but that's only for
finding things: a species can go in any file, and you can add new files. Files load in name
order, so the `01_`, `02_` prefixes keep the order steady.

## Adding a species

1. Copy an existing species that is like the new one (same form if you can) into the right file,
   and give it a new key in the square brackets: short, lowercase, no spaces (`[ponderosa]`).
   The key is how the code refers to it; the `name` is what players see.
2. Change its numbers (see the fields below). Keep it real: favorite temperature, moisture,
   soil and shade from what the real plant likes (the USDA sheet in `data/plants.xlsx` is a good
   start), and the colors from photos.
3. Write its `notes`: what the field guide says once you've identified it.
4. Check how it looks, at every stage and through the year:

       .venv\Scripts\python.exe tools\species_preview.py ponderosa

   That writes `previews/species.png` (and catches data mistakes without starting the game).
5. Play: it sprouts by itself wherever the land suits it. If it never shows up, its
   temperature, water or soil likely don't match any place on the map.

A new species of an existing **form** needs nothing else. A new form (a plant drawn in a new way)
also needs an entry in `sim/forms.py` and a drawing function in `render/plant_art.py`.

## Fields

Required for every species:

| field | what it is |
|---|---|
| `name` | the name players see |
| `form` | how it's drawn and treated: `tree`, `conifer`, `bush`, `grass`, `sedge`, `flower`, `fern`, `cushion`, `cactus`, `yucca`, `reed`, `emergent`, `lily`, `mushroom` |
| `size` | footprint when grown: 1 = one tile, 2 = a 2 x 2 block |
| `height` | 1..5: a taller plant's seed can take a tile from a shorter plant |
| `mature_age` | days until it makes seeds |
| `lifespan` | `[shortest, longest]` life in days |
| `seed_chance` | chance per day, once mature, of dropping seeds (0..1) |
| `seeds` | seeds per drop |
| `seed_range` | how far seeds land, in tiles |
| `soil` | favorite soil richness, 0 poor .. 1 rich |
| `water` | favorite moisture, 0 dry .. 1 wet |
| `temp` | favorite temperature, °C |
| `temp_range` | how many degrees from its favorite it can still sprout |
| `shade` | shade tolerance, 0 needs full sun .. 1 happy under a dense canopy |
| `leaf_color` | `[red, green, blue]`, 0..255 |

Optional (leave them out to get the default):

| field | default | what it is |
|---|---|---|
| `flower_color` | none | flowers, or berries for shrubs |
| `crown` | `"round"` | the shape, per form: tree `round` `cloud` `oval` `narrow` `weeping` `gnarled`; conifer `round` `ponderosa` `spire` `windswept` `lodgepole`; bush `round` `spreading` `arching` `stems`; grass `round` `short` `bunch` `tall` `turkeyfoot` `plume`; flower `round` `spike` `pipe` (Indian Pipe); emergent `heart` `arrow` `rush`; cactus `pads`; mushroom `agaric` `funnel` `bracket` `morel` `bolete` |
| `leaves` | `"herb"` | through the year: `herb` (straw-colored in winter), `deciduous` (autumn colors, bare in winter), `dieback` (gone in winter), `evergreen`, `fungus` |
| `fall_color` | none | deciduous: autumn leaf color |
| `bark_color` | brown | trees and shrubs: trunk or stem color |
| `bloom` | `"summer"` | when it flowers: `summer`, `spring`, `autumn` (a fungus with `spring` fruits in spring) |
| `annual` | false | lives one season; comes back from seed |
| `bank` | 0 | days its seeds can wait in the soil |
| `aquatic` | false | also grows in shallow water |
| `deep` | false | aquatic, and can stand a level deeper (bulrush) |
| `floating` | false | rooted on a lake bottom with leaves on the water (lilies) |
| `clear` | 0 | water plants: +1 needs clear water, -1 thrives in muddy, rich water |
| `water_min` | none | drier than this and it can't take hold: it needs soaked ground (cattails) |
| `water_max` | none | wetter than this and it can't take hold, its roots rot (cacti, yuccas) |
| `salt` | 0 | salt spray it can take; 0.6 and up: a seaside plant that only grows near the sea |
| `fungus` | false | a fungus (needs `hosts`) |
| `hosts` | none | fungi: the tree species it lives on (they share its underground network), or `"log"`, `"burn"` (fresh burns), `"ring"` (fairy rings). A plant may have `["network"]`: it lives off thick tree-fungus threads in deep shade (Indian Pipe). Plants not listed as any fungus's host (grasses, flowers, shrubs, some trees) join the arbuscular network on their own |
| `notes` | none | the field-guide text |
| `fuel` | its form's | how easily it catches fire (0.1 cactus .. 1.3 sagebrush) |
| `fire` | from its form | what fire does: `resprout` (back from the roots), `bark` (grown ones often survive), `killed`, `none` |
| `fire_follower` | false | its seeds blow onto fresh burns (fireweed) |
| `cutting` | none | a bank plant you can plant from a cutting: what you plant ("a willow stake") |

Long text can go over several lines with triple quotes; a `\` at the end of a line joins it to the
next:

```toml
notes = """
First part of a long note, \
and the rest of it."""
```
