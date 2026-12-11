"""Every tunable number lives here, so you can experiment without hunting through code."""
import os


# --- Window ---
WINDOW_W = 1280
WINDOW_H = 720
FPS = 120
TITLE = "Pixel Brains"

# --- Dev tools (not part of the game) ---
DEV_TOOLS = True        # O cycles the data overlays (biome, height, moisture...): for checking the sim

# --- Sound (which sound plays for what: data/sounds.toml; the files: assets/sounds/) ---
SOUND = True            # False: play no sound at all (M mutes while playing)

# --- Zoom: each art pixel is drawn as ZOOM x ZOOM screen pixels ---
ZOOM_START = 4
ZOOM_MIN = 2
ZOOM_MAX = 8
ZOOM_SMOOTHING = 12     # higher = zoom settles faster

# --- World ---
MAP_W = 512             # tiles: a few minutes' walk across, longer by the winding trails
MAP_H = 512
SEED = 42               # change for a different-looking world (a new game: the save is kept from then on)
SAVE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saves", "game.sav")
QUIET_AFTER = 25        # real seconds sitting in your camp chair without touching anything: the screen goes quiet
AUTOSAVE_MINUTES = 5    # real minutes between automatic saves (it also saves when you quit, and on F5)

# --- Terrain generation ---
TERRAIN_LEVELS = 20     # highest ground level (each level is BLOCK_H art pixels tall)
TERRAIN_FLATNESS = 1.3  # above 1 = more lowland and fewer peaks
WATER_FRACTION = 0.12   # roughly how much of the map is lake
RIVERS = 6              # per 128 x 128 tiles of map
CRAGS = 0.12            # how much of the high country is crags with cliffs (0..1)
WALLS = 0.04            # share of the map that's sheer rock walls (huge massifs, in the mountains)
WALL_RISE = 24          # how many levels the rock walls tower above the highest ground
CONIFER_BELOW = 7.5     # degrees C: colder than this is conifer forest...
ALPINE_BELOW = 1.5      # ...and colder than this is alpine (rock, snow, tough little plants)
BOULDERS = 0.05         # how many boulders (roughly: chance per tile in rocky clumps)

# --- Simulation time: 1 tick = 1 day ---
DAY_SECONDS = 240               # at the live speed, one in-game day lasts this many real seconds
SPEEDS = [1 / DAY_SECONDS, 1, 5, 20, 100, 500]   # days per second for keys 1-6 (1 = live)
START_SPEED = 0                 # index into SPEEDS (0 -> live: day and night, weather)
START_WARMUP_DAYS = 900         # a new world is pre-grown this many days (7.5 years), so it starts alive
START_HOUR = 7                  # ...and you arrive at this time of the morning
SIM_TIME_BUDGET = 0.012         # max seconds per frame spent simulating (keeps the game smooth)
DAYS_PER_YEAR = 120
SEASON_SWING = 9.0              # degrees C: summer is this much warmer than average, winter colder
FADE_TIME = 0.4                 # seconds plants take to fade in, out, or into a new growth stage
FADE_MAX_SPEED = 20             # above this many days/sec, skip fades (too fast to see, and costly)

# --- Plants ---
START_PLANTS = 40       # starting plants per species per 128 x 128 tiles, placed where each grows best
OVERGROW_CHANCE = 0.3   # how much harder it is for a seed to push out a shorter plant

# --- Isometric tile size, in art pixels (a 2:1 diamond) ---
TILE_W = 16
TILE_H = 8
BLOCK_H = 8             # art pixels per terrain level (how tall hills look)

# --- Player & camera ---
PLAYER_SPEED = 42       # art pixels per second, as seen on screen
PLAYER_ACCEL = 14       # higher = snappier starts and stops
WALK_ANIM_FPS = 14      # walk-cycle frames per second (8 frames = two steps)
CAMERA_SMOOTHING = 10   # higher = camera catches up to the player faster

# --- Colors (R, G, B) ---
SKY = (30, 36, 46)
SOIL_POOR = (150, 126, 92)
SOIL_RICH = (98, 78, 56)
DIRT_LEFT = (110, 78, 52)
DIRT_RIGHT = (86, 60, 40)
HIGHLIGHT = (255, 240, 150)
