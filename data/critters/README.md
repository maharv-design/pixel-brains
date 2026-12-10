# Animals

Every `.toml` file here is read by `sim/critters.py` (in file name order). Each `[table]` is
one kind of animal; the table name is its key (`[robin]`). A mistake (an unknown field, a food
or biome that doesn't exist) stops the game with a message saying where.

| field | example | what it means |
|---|---|---|
| `name` | `"American Robin"` | its common name |
| `looks` | `"gray-brown bird with an orange breast"` | what you see before you can name it |
| `group` | `"bird"` | `bird`, `mammal` or `shore` (crabs, sea stars: the "Shore life" page of the journal) |
| `moves` | `"fly"` | how it gets about: `fly` (birds), `climb` (runs on the ground and up trunks: squirrels) or `run` (ground only: rabbits, deer); and in the sea (sim/critter_sea.py) `swim` (seals, porpoises: dive for fish, seals haul out), `scuttle` (crabs at the water's edge) or `still` (sea stars in the tide pools). Default `fly` |
| `shape` | `"deer"` | its sprite: `bird`, `woodpecker` (clings upright to trunks), `duck` (sits low on the water), `heron` (tall, long legs), `raptor` (a hawk, perched upright), `owl`, `squirrel`, `rabbit`, `deer`, `canid` (fox, coyote), `cat` (cougar), `gull`, `sandpiper` (runs after the waves on the wet sand), `seal`, `porpoise`, `crab` or `seastar` (default from `moves`) |
| `active` | `"day"` | `day` (rests at night), `dusk` (feeds at dawn, dusk and night, lies up at midday) `night` (hunts in the dark, roosts by day: owls) or `tide` (out at low tide, hidden while the tide is in: crabs, sea stars) |
| `winter_colors` | `{ back = [236, 236, 230] }` | a winter coat: any colors that change (snowshoe hare: white) |
| `bounds` | `3.5` | art pixels: how high it springs as it runs off (mule deer stot) |
| `litters` | `3` | litters (or broods) a year |
| `colors` | `{ back = [104, 94, 84], ... }` | the sprite's colors. Birds: `back`, `belly`, `head`, `wing`, `beak`, and if it has them `cap` (a woodpecker's red patch), `ring` (a mallard's neck ring), `crest` (its own color; else the head's), `legs`, `tail` (a red-tail's) and `eyes` (an owl's). Mammals: `back`, `belly`, `tail`. Shore life: `back`, `belly` |
| `size` | `5` | body length in art pixels |
| `crest` | `false` | a crest on its head (jays) |
| `diet` | `{ bugs = 1.0, berries = 0.9 }` | foods it eats and how much it likes each: `bugs`, `berries`, `seeds`, `nuts`, `cones`, `fungi` (mushrooms, in autumn), `grass` (grasses and flowers), `browse` (twigs of shrubs and young trees: browsing kills some saplings), `grubs` (beetle grubs in grown trees, and many more in snags and fallen logs), `fish` (in the shallows: more in healthy water, some in the sea shallows), `weed` (water plants: lilies, reeds, bulrush), `seafish` (out in the sea, more in deep water), `shellfish` (mussels and barnacles on the rocks and in the tide pools, sand hoppers along the beach and under washed-up kelp) |
| `feeds` | `"ground"` | where it feeds: `ground` (hops about), `bush` (picks berries), `tree` (in the crowns), `graze` or `browse` (plant eaters), `trunk` (clings to trunks and snags), `swim` (dabbles on open fresh water), `wade` (stands in the shallows and along shores; it needs shallows close to home), `hunt` (a predator: see `prey`), `sea` (hunts fish in the sea) or `shore` (picks over the rocks and pools) |
| `prey` | `{ cottontail = 1.0, redsquirrel = 0.4 }` | a hunter: the animals it hunts and how much it goes for each. It takes prey up to its own `size`, and only the young of bigger kinds (coyotes take fawns). It can still eat plant foods in its `diet` (foxes eat berries). `stash` is how many meals of a kill it keeps for later |
| `habitat` | `["Meadow", "Conifer forest"]` | biomes it lives in (it also needs trees to roost in), or `"Sea"` |
| `roost` | `"tree"` | where it sleeps: `tree` (any), `conifer`, `cover` (on the ground under bushes and trees), `water` (out on open fresh water: ducks), `shore` (on the land at the sea's edge: gulls; where seals haul out), `sea` (out past the surf: porpoises) or `pool` (in a tide pool: sea stars) |
| `female_colors` | `{ head = [130, 98, 66] }` | how females look different: any colors that change (a brown hen mallard). Leave it out if the sexes look alike |
| `female_looks` | `"mottled brown duck"` | how a female looks before you know what she is (else `looks`) |
| `antlers` | `true` | the males grow antlers in summer, carry them through the autumn rut and drop them in late winter |
| `mixes` | `true` | joins mixed flocks with other kinds that mix (chickadees lead them in winter) |
| `flight` | `4.0` | tiles: closer than this and it flies off (about half that if you stand still) |
| `fly_speed`, `hop_speed` | `7.0`, `1.4` | tiles a second: flying (fliers only), pottering about |
| `run_speed` | `5.0` | tiles a second, running or fleeing (climbers, runners and the sea animals) |
| `alarm` | `0.5` | how far its alarm call carries, 0..1 (1 = about 12 tiles); 0 for none |
| `listens` | `0.8` | how much it heeds other animals' alarm calls, 0..1 |
| `flock` | `"winter"` | when it joins others of its kind: `never`, `winter` or `always` |
| `caches` | `["nuts", "cones"]` | foods it stores for later (and sometimes forgets: seeds and nuts then sprout) |
| `stash` | `30` | meals of stored food it can keep track of |
| `forgets` | `0.2` | share of its stored food never fetched again |
| `cache_spread` | `6` | tiles: how far it scatters what it stores; under 3, one pile by home (a squirrel's midden) |
| `lifespan` | `[2, 6]` | years |
| `clutch` | `3` | young per nest (or litter) |
| `nest_days` | `22` | days from nesting (or mating) until the young leave the nest |
| `density` | `0.9` | how many per 100 tiles that suit it, at the start |
| `territory` | `40` | tiles: nests of its kind are at least this far apart (the rest wait for a gap: floaters) |
| `calls` | `{ song = "a cheery whistled song", alarm = "a sharp tut-tut-tut" }` | what its calls sound like, in words: `song` (a bird's song, a duck's quacking, an owl's hoot), `alarm`, `call` (a squirrel's rattle) and `drum` (a woodpecker). You can record them (C); they also go on its checklist of behaviors |
| `notes` | `"""..."""` | field notes |

What plants give animals to eat is set on the plants (`fruit` in `data/species/`): grasses and
flowers give seeds, conifers cones, and berry bushes and oaks need `fruit = "berries"` /
`"nuts"`. Bugs come from grass and flowers in the warm months.

## Signs

Animals leave signs (`sim/signs.py`) where they really are: tracks (mammals, on snow or mud),
droppings, molted feathers, owl pellets under the roost, a red squirrel's midden of cone scales
by home (`cache_spread` under 3 and `cones` in `caches`), and fur or plucked feathers where a
hunter made a kill. Also: twigs bitten off by browsers (`browse` 0.5 or more in `diet`: ragged
for deer, clean-cut for rabbits and hares), wood chips from woodpeckers (`feeds = "trunk"`), a
chewed cone from squirrels, and in spring a nest, drey or den at home while there are eggs or
young (birds, squirrels, rabbits and canids: see `NEST_WORDS`). Mammals walking near you on snow
or mud leave tracks as they go. How tracks, droppings, bitten twigs and nests look comes from
the animal's `shape`.
