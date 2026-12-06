# Pixel Brains — Plan

A small pixel-art simulation where little creatures ("critters") learn to survive.
Each critter has a tiny neural network for a brain. Nobody programs their behavior:
they get better over generations through **evolution** (and later, optionally,
**reinforcement learning**). You watch it happen, and you can open up any critter's
brain and see what it's "thinking."

**Goals**
1. Learn the core ideas of machine learning by building them from scratch (no ML libraries).
2. Make something fun to watch: a chunky, colorful pixel world you can leave running.

---

## 1. The core idea

```
 ┌──────────── one critter, every tick ────────────┐
 │                                                   │
 │  SENSES  ──►  NEURAL NETWORK  ──►  ACTIONS        │
 │  (what it     (weights = its      (turn left,     │
 │   sees)        "DNA")              turn right,    │
 │                                    move forward)  │
 └───────────────────────────────────────────────────┘

 End of a generation:
   score each critter (fitness)  ──►  best ones survive
   ──►  copy their weights with small random mutations  ──►  next generation
```

Generation 1 critters wander randomly. By generation ~20–50 they should be
steering toward food and dodging hazards, and you'll be able to *see* why in
their brain visualization.

---

## 2. The world

- **Grid:** e.g. 160×100 "pixels", each drawn as a 4–6 px square (chunky pixel look).
- **Food (green):** spawns randomly; eating it gives energy.
- **Hazards (red, lava/poison):** touching them costs energy or kills.
- **Walls (gray):** block movement.
- **Critters (colored dots, 1–2 pixels):** start with some energy; each tick costs a little.
  Run out → die.
- **Color = lineage:** children inherit a slightly-mutated color from their parent,
  so you can watch successful "families" take over the screen.

### Critter senses (network inputs)
| Input | Meaning |
|---|---|
| Food ray L / C / R | Distance to nearest food along 3 "eye" rays (0 = none, 1 = very close) |
| Hazard ray L / C / R | Same for hazards |
| Wall ray L / C / R | Same for walls |
| Energy | Current energy, 0–1 |
| Bias | Always 1 (lets neurons have a baseline) |

### Critter actions (network outputs)
- **Turn** (−1 = left, +1 = right)
- **Speed** (0 = stop, 1 = full)

### Fitness (the score evolution rewards)
Start simple: `fitness = food eaten + small bonus for time survived`.
Changing this formula and watching behavior change is one of the best lessons in the project.

---

## 3. The machine learning, step by step

| Concept | What it is here | Where you'll see it |
|---|---|---|
| **Neuron** | weighted sum of inputs → squash with `tanh` | Brain view: node brightness |
| **Weights** | the numbers that define behavior | Brain view: line thickness/color (blue +, red −) |
| **Forward pass** | senses in → actions out, every tick | Live, animated in brain view |
| **Fitness function** | how "good" a critter was | Score label + generation graph |
| **Selection** | keep the top N% | Survivors highlighted at gen end |
| **Mutation** | randomly nudge weights | Mutation-rate slider |
| **Crossover** (optional) | mix two parents' weights | Toggle on/off and compare |
| **Overfitting / generalization** | do they still work in a new map? | "Shuffle map" button |
| **Reinforcement learning** (stretch) | one critter learning *during* its life from rewards | Separate mode, compared against evolution |

Network shape to start: **11 inputs → 8 hidden → 2 outputs** (~110 weights).
Small enough to draw entirely on screen.

---

## 4. Screen layout

```
┌──────────────────────────────────────────┬────────────────────┐
│                                          │  BRAIN VIEW        │
│          PIXEL WORLD (canvas)            │  (selected critter)│
│                                          │   o──o              │
│   click a critter to inspect it          │   o──o──o           │
│                                          │   o──o              │
│                                          ├────────────────────┤
│                                          │  FITNESS GRAPH     │
│                                          │  best / avg per gen│
├──────────────────────────────────────────┴────────────────────┤
│ ▶ ⏸  speed [1x 10x 100x]  mutation ▬●▬  pop ▬●▬  [new map] [save]│
└───────────────────────────────────────────────────────────────┘
```

---

## 5. Tech choice: Python + pygame + numpy

- **Python** — the language most real-world ML uses, so the ideas carry over.
- **pygame** — window, drawing, mouse/keyboard input, game loop.
- **numpy** — fast math on arrays. A neural network forward pass is just
  `np.tanh(inputs @ weights + bias)`, which reads almost like the math itself.
- **No ML libraries** (no PyTorch/TensorFlow). We write the network and evolution
  ourselves so nothing is hidden. Later, rebuilding the brain in PyTorch would be
  a great "now see how the pros do it" stretch goal.
- **Pixel look:** draw the world onto a small `pygame.Surface` (e.g. 160×100),
  then scale it up to the window with `pygame.transform.scale` (nearest-neighbor
  = crisp chunky pixels).
- **Fast-forward:** a key toggles "skip drawing" so it can run hundreds of
  generations in the time a few would take normally.
- **Performance:** keep population modest (~100–200 critters). If it gets slow,
  batch all critters' brains into one big numpy calculation (a nice lesson in
  *vectorization*, which is how real ML runs fast).

### Setup
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

### Planned files
```
pixel-brains/
  main.py             entry point: game loop, speed control, keyboard/mouse
  config.py           all tunable numbers in one place (grid size, mutation rate, ...)
  world.py            grid, food, hazards, walls
  critter.py          senses (eye rays), movement, energy
  brain.py            the neural network (forward pass, copy, mutate) using numpy
  evolution.py        fitness, selection, mutation, new generation
  ui/
    brain_view.py     draws the selected critter's network
    graph.py          fitness-over-time chart
    controls.py       on-screen sliders/buttons (or keyboard shortcuts at first)
  saves/              saved best brains (.npz files)
  requirements.txt    pygame-ce, numpy
  PLAN.md
```

> Using **pygame-ce** (the community edition) — it's a drop-in replacement for
> pygame (`import pygame` still works), more actively maintained, and installs
> cleanly on recent Python versions.

### Controls (first version: keyboard, sliders later)
| Key | Action |
|---|---|
| Space | Pause / resume |
| 1 / 2 / 3 | Speed 1x / 10x / fast-forward (no drawing) |
| Click | Select a critter to view its brain |
| R | Toggle drawing eye rays |
| N | New random map |
| S / L | Save / load best brain |
| + / − | Raise / lower mutation rate |

---

## 6. Milestones

Each one ends with something you can run and look at.

1. **Pixel world** — grid, food, hazards, walls drawn in a pygame window. Critters move *randomly*.
2. **Senses** — critters cast eye rays; toggle to draw the rays on screen.
3. **Brains** — add `brain.js`; random weights now drive movement. (Still dumb, but each one is dumb *differently*.)
4. **Evolution** — generations, fitness, selection, mutation. *This is the "it's learning!" moment.*
5. **Brain view + graph** — click a critter to see its network fire live; chart best/avg fitness per generation.
6. **Controls & experiments** — sliders (mutation rate, population, food amount), fast-forward, new map, save/load best brain.
7. **Stretch goals** (pick any):
   - Predators: a second species that evolves to hunt critters (arms race!)
   - Reinforcement learning mode (Q-learning) to compare with evolution
   - Memory neurons (a simple recurrent net)
   - Day/night or seasons that change food supply

---

## 7. Experiments to try once it works

- Set mutation rate to 0 → evolution stalls. Set it very high → chaos. Find the sweet spot.
- Reward *only* survival time, not food → do they learn to just hide?
- Train on one map, then hit "new map" → did they learn a general skill or memorize the map?
- Remove the hazard inputs → can they still avoid lava?
- Shrink the hidden layer to 2 neurons → how smart can they get?

---

## 8. Open decisions

- [x] Tech: **Python + pygame-ce + numpy** (decided)
- [ ] Theme: critters & food (default), or something else (ants, fish, tiny spaceships, slimes)?
- [ ] Learning method first: evolution (recommended, most visual) or reinforcement learning?
- [ ] Should you be able to interact? (draw walls / drop food / place lava with the mouse)
