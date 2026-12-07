# Animals

Every `.toml` file here is read by `sim/critters.py` (in file name order). Each `[table]` is
one kind of animal; the table name is its key (`[robin]`). A mistake (an unknown field, a food
or biome that doesn't exist) stops the game with a message saying where.

| field | example | what it means |
|---|---|---|
| `name` | `"American Robin"` | its common name |
| `looks` | `"gray-brown bird with an orange breast"` | what you see before you can name it |
| `group` | `"bird"` | `bird` for now (mammals come later) |
| `colors` | `{ back = [104, 94, 84], ... }` | `back`, `belly`, `head`, `wing`, `beak`: the sprite's colors |
| `size` | `5` | body length in art pixels |
| `crest` | `false` | a crest on its head (jays) |
| `diet` | `{ bugs = 1.0, berries = 0.9 }` | foods it eats and how much it likes each: `bugs`, `berries`, `seeds`, `nuts`, `cones` |
| `feeds` | `"ground"` | where it feeds: `ground` (hops about), `bush` (picks berries), `tree` (in the crowns) |
| `habitat` | `["Meadow", "Conifer forest"]` | biomes it lives in (it also needs trees to roost in) |
| `roost` | `"tree"` | where it sleeps: `tree` (any) or `conifer` |
| `flight` | `4.0` | tiles: closer than this and it flies off (about half that if you stand still) |
| `fly_speed`, `hop_speed` | `7.0`, `1.4` | tiles a second |
| `alarm` | `0.5` | how far its alarm call carries, 0..1 (1 = about 12 tiles); 0 for none |
| `listens` | `0.8` | how much it heeds other animals' alarm calls, 0..1 |
| `flock` | `"winter"` | when it joins others of its kind: `never`, `winter` or `always` |
| `caches` | `["nuts", "cones"]` | foods it buries for later (and sometimes forgets: they sprout) |
| `lifespan` | `[2, 6]` | years |
| `clutch` | `3` | young per nest |
| `density` | `0.9` | how many per 100 tiles that suit it, at the start |
| `territory` | `40` | tiles: nests of its kind are at least this far apart (the rest wait for a gap: floaters) |
| `notes` | `"""..."""` | field notes |

What plants give animals to eat is set on the plants (`fruit` in `data/species/`): grasses and
flowers give seeds, conifers cones, and berry bushes and oaks need `fruit = "berries"` /
`"nuts"`. Bugs come from grass and flowers in the warm months.
