"""Climate and weather: seasons, daily weather, and how wet the ground is. Pure data, no drawing.

  Seasons     - the year starts in spring. Temperatures swing about +/- 9 C around each tile's
                yearly average (summer warm, winter cold), and days are longer in summer.
  Weather     - picked once a day. It tends to last (today's weather often continues tomorrow);
                otherwise the season decides the odds: summer storms, autumn fog, spring rain.
  Wet & dry years - each year gets a random "rain luck", so some years are wet and some are
                droughts, like real climate.
  Wetness     - rain soaks the ground, sunny and warm days dry it. This is added to every tile's
                normal moisture, so after a dry month everything is drier. Plants feel it.
  Temperature - on top of the season there's a slowly wandering day-to-day anomaly: warm spells,
                cold snaps, a late frost now and then.
  Wind        - a strength (0 calm .. 1 gale) and a direction for the day. Mostly from the west
                (the -x side of the map), calm in fog, breezy with fronts, strong in storms.
                Plants sway with it on screen, and wildfires run with it.
  Snowy & thin winters - each winter gets its own "snow luck" too, so some winters pile deep
                snow on the mountains and some leave them nearly bare (rivers.py turns that into
                how much the snow-fed rivers carry next summer).
  Floods      - recent rain (and snowmelt in spring) fills the rivers and lakes; after a wet
                spell they rise over their banks for a few days (`flood`, in levels), then go
                back down. World.py decides what gets wet.

What the weather does to plants lives in world.py (see _weather_events and _update_plant).
"""
import math

import config

SEASONS = ["Spring", "Summer", "Autumn", "Winter"]
CLEAR, CLOUDY, RAIN, STORM, FOG = range(5)
WEATHER_NAMES = ["Clear", "Cloudy", "Rain", "Storm", "Fog"]

# Odds of each kind of weather when it changes, per season (clear, cloudy, rain, storm, fog).
SEASON_ODDS = {
    "Spring": (0.33, 0.25, 0.30, 0.05, 0.07),
    "Summer": (0.55, 0.15, 0.13, 0.14, 0.03),
    "Autumn": (0.30, 0.30, 0.24, 0.03, 0.13),
    "Winter": (0.30, 0.36, 0.24, 0.02, 0.08),
}
PERSIST = 0.55                                           # chance today's weather simply carries on
RAIN_AMOUNT = (0.0, 0.0, 1.0, 1.7, 0.1)                  # how much each kind waters the ground
DRY_RATE = (1.3, 0.8, 0.25, 0.2, 0.6)                    # how fast each kind lets the ground dry
WIND = ((0.1, 0.45), (0.25, 0.55), (0.3, 0.6), (0.75, 1.0), (0.0, 0.1))   # (min, max) strength per kind
PREVAILING = 0.0                                         # radians in tile space: wind blows toward +x
RUNOFF_KEEP = 0.72                                       # how much of yesterday's runoff is still flowing
FLOOD_START = 7.2                                        # runoff above this spills over the banks (~3% of days)
FLOOD_SCALE = 2.3                                        # runoff over the start per level the water rises


class Climate:
    def __init__(self, rng):
        self.rng = rng                   # a random.Random of its own, so weather is repeatable
        self.weather = CLEAR
        self.anomaly = 0.0               # today's temperature difference from normal, deg C
        self.wetness = 0.0               # -0.3 (drought) .. +0.2 (soaked), added to moisture
        self.rain_luck = 0.0             # this year's: below 0 = dry year, above 0 = wet year
        self.snow_luck = 0.0             # this winter's: below 0 = little snow, above 0 = snowy
        self.melt_in = 0.0               # snowmelt reaching the rivers (set daily by rivers.py)
        self.day = 0
        self.log = []                    # notable things that happened, (day, text), newest last
        self.wind = 0.2                  # 0 calm .. 1 gale
        self.wind_dir = PREVAILING       # radians, in tile space (0 = blowing toward +x)
        self.runoff = 0.0                # water running off the land into rivers and lakes
        self.flood = 0.0                 # how far rivers and lakes are over their banks, in levels
        self.rain_today = 0.0            # how much rain actually fell today
        self.dry_storm = False

    # --- the calendar ---

    def phase(self, time):
        """How far through the year (0..1) at a moment in world time."""
        return (time % config.DAYS_PER_YEAR) / config.DAYS_PER_YEAR

    def season(self, time=None):
        t = self.day if time is None else time
        return SEASONS[int(self.phase(t) * 4) % 4]

    def seasonal_offset(self, time):
        """Degrees warmer (+) or colder (-) than the yearly average, from the season alone."""
        return config.SEASON_SWING * math.sin(2 * math.pi * self.phase(time))

    def temp_offset(self, time=None):
        """Add this to a tile's yearly average temperature to get its temperature now."""
        t = self.day + 0.5 if time is None else time
        return self.seasonal_offset(t) + self.anomaly

    def day_length(self, time):
        """Fraction of the day that is light: about 60% in midsummer, 40% in midwinter."""
        return 0.5 + 0.1 * math.sin(2 * math.pi * self.phase(time))

    @property
    def drought(self):
        return self.wetness < -0.2

    # --- one new day ---

    def start_day(self, day):
        self.day = day
        rng = self.rng
        if day % config.DAYS_PER_YEAR == 0:                  # a new year: wet, normal or dry?
            self.rain_luck = max(-0.6, min(0.6, rng.gauss(0, 0.28)))
            if self.rain_luck < -0.3:
                self.note("A dry year begins")
            elif self.rain_luck > 0.3:
                self.note("A wet year begins")
        if day % config.DAYS_PER_YEAR == config.DAYS_PER_YEAR // 2:      # the cold half starts
            self.snow_luck = max(-0.8, min(0.8, rng.gauss(0, 0.35)))
        if day % config.DAYS_PER_YEAR == int(config.DAYS_PER_YEAR * 0.9):  # late winter: how did it go?
            if self.snow_luck < -0.3:
                self.note("Little snow this winter: the rivers may run low this summer")
            elif self.snow_luck > 0.3:
                self.note("Deep snow in the mountains this winter")

        # Temperature anomaly wanders: mostly follows yesterday, plus a random nudge.
        self.anomaly = self.anomaly * 0.8 + rng.gauss(0, 1.3)

        yesterday = self.weather
        # Weather: often the same as yesterday, otherwise drawn from the season's odds.
        # Dry years shift the odds away from rain and storms.
        if rng.random() > PERSIST:
            odds = list(SEASON_ODDS[self.season()])
            luck = self.luck()
            odds[RAIN] *= 1 + luck
            odds[STORM] *= 1 + luck
            odds[CLEAR] *= 1 - luck * 0.5
            self.weather = rng.choices(range(5), weights=odds)[0]
        # A storm in a dry, warm spell is often a *dry* thunderstorm: lightning, hardly any rain.
        self.dry_storm = (self.weather == STORM and self.wetness < -0.05
                          and self.season() in ("Spring", "Summer", "Autumn") and rng.random() < 0.7)
        self.rain_today = RAIN_AMOUNT[self.weather] * (0.15 if self.dry_storm else 1.0)
        if self.seasonal_offset(day + 0.5) < 0:                  # snow season: storms bring more or less
            self.rain_today *= 1 + 0.6 * self.snow_luck
        if self.weather == STORM and (yesterday != STORM or self.dry_storm):
            self.note("A dry thunderstorm: lightning, but hardly any rain" if self.dry_storm else "A storm rolls in")

        # Ground wetness: rain adds, sun and warmth take away, and it slowly settles back to normal.
        warmth = 1 + 0.5 * math.sin(2 * math.pi * self.phase(day + 0.5))       # summer dries faster
        was_drought = self.drought
        self.wetness += 0.05 * self.rain_today - 0.015 * DRY_RATE[self.weather] * warmth
        self.wetness = max(-0.3, min(0.2, self.wetness * 0.97))
        # Wind: from the weather, with a direction that wanders around the prevailing westerly.
        lo, hi = WIND[self.weather]
        self.wind = rng.uniform(lo, hi)
        self.wind_dir = PREVAILING + max(-1.4, min(1.4, rng.gauss(0, 0.6)))

        # Runoff and floods: rain runs off into the rivers; in spring the snow melts too.
        soak = 1.6 if self.wetness > 0.1 else 1.0                 # soaked ground can't take any more
        self.runoff = self.runoff * RUNOFF_KEEP + self.rain_today * soak * (1 + self.rain_luck) + self.melt_in
        was_flood = self.flood
        target = max(0.0, min(2.0, (self.runoff - FLOOD_START) / FLOOD_SCALE))
        self.flood = target if target > self.flood else self.flood * 0.6 + target * 0.4   # rises fast, falls slowly
        if self.flood < 0.05:
            self.flood = 0.0
        if self.flood >= 0.25 and was_flood < 0.25:
            self.note("The rivers are rising over their banks" if self.flood < 1 else "Flood! The rivers and lakes are over their banks")
        elif was_flood >= 0.25 and self.flood < 0.25:
            self.note("The floodwater is going down")

        if self.drought and not was_drought:
            self.note("Drought: the ground is drying out")
        elif was_drought and not self.drought:
            self.note("The drought breaks")

    def luck(self, time=None):
        """Wet or dry luck right now: the winter's snow luck in the cold half of the year,
        the year's rain luck otherwise."""
        t = self.day + 0.5 if time is None else time
        return self.snow_luck if self.seasonal_offset(t) < 0 else self.rain_luck

    def snow_bias(self, time):
        """Degrees to shift the drawn snowline by: a snowy winter's snow lies lower and lasts
        longer into spring, a thin one's barely reaches below the peaks."""
        p = self.phase(time)
        w = min(1.0, max(0.0, (p - 0.5) / 0.1)) if p >= 0.5 else min(1.0, max(0.0, (0.25 - p) / 0.1))
        return -3.0 * self.snow_luck * w

    def note(self, text):
        self.log.append((self.day, text))
        del self.log[:-20]
        events = getattr(self, "events", None)
        if events is not None:
            events.emit("news", detail=text)
