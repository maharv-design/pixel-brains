"""Pixel Brains: run this file to play.

    WASD / arrow keys   walk
    mouse wheel         zoom
    Space               pause / resume time
    1 - 6               time speed: 1 = live (a day lasts 4 minutes), then 1, 5, 20, 100, 500 days/sec
    .                   finish the current day (while paused)
    F                   leave a marker (a ribbon on a stick) pointing back the way you came,
                        or pick one back up
    B                   make camp where you stand (your chair, and a ring for a fire), or pack it up
                        again; E on the chair to sit (walk to get up), E on the fire to light it.
                        While you sit, the camp log on the left notes what comes by. Sit a while
                        and the screen goes quiet: leave it running and look in now and then;
                        any key brings it back (sim/camp.py)
    E                   take a sample of the plant you point at (or the one beside you), or
                        an animal sign (tracks, droppings, feathers...), or fill a jar from
                        a lake, a river or the sea;
                        at the lab door: study the samples in your backpack and your notebook
    Q (hold)            watch the animal you point at (sim/fieldwork.py)
    C                   record the call you just heard
    R                   dig a root sample from the ground you point at (or under you)
    J                   open / close the field journal: plants, waters, brains, the underground
                        network, populations and your field guide (Tab or 1-7 for pages)
    M                   sound on / off
    N                   generate a brand new world (your journal carries over)
    F5                  save now (it also saves every few minutes, and when you quit;
                        the next start carries on where you left off: sim/save.py)
    F9                  delete your save and start over: a new world and an empty journal
                        (press it twice: the first press only asks)
    I                   show more / fewer details in the inspector
    Esc                 close the journal, or quit

Dev tools (not part of the game; config.DEV_TOOLS):
    O                   cycle the data overlays (biome, height, moisture, fertility, temperature,
                        shade, the underground network...)

Two clocks run here:
  * real time  - walking, camera and drawing update every frame, always smooth.
  * world time - flows by (speed x frame time) days each frame. Each plant gets one
                 update per day, spread out across the day (see sim/world.py), and the
                 renderer fades changes in (see render/renderer.py).
"""
import random
import time

import pygame

import config
from audio.sound import SoundBoard
from render.iso import OVERLAYS
from render.looks import observe
from render.renderer import Camera, Renderer
from sim import care
from sim.camp import camp_of
from sim.fieldwork import Fieldwork
from sim import save as saving
from sim.critters import KINDS
from sim.journal import NAME_AFTER, Journal, near_lab, visible
from sim.player import Player
from sim.world import World
from ui.hud import Hud, date_text
from ui.inspector import Inspector, describe
from ui.journal_view import SECTIONS, JournalView

FRESH_START_SECONDS = 5        # F9 twice within this long deletes the save
SPEED_KEYS = [pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5, pygame.K_6]
PAGE_KEYS = SPEED_KEYS + [pygame.K_7, pygame.K_8]   # with the journal open, 1-8 turn to its pages
OVERLAY_CYCLE = [None] + list(OVERLAYS)



def loading(screen, text, progress):
    """A simple progress screen while a new world is made (it takes a few seconds)."""
    pygame.event.pump()                       # keep the window responsive
    screen.fill(config.SKY)
    font = pygame.font.Font(None, 30)
    img = font.render(text, True, (235, 235, 220))
    cx, cy = config.WINDOW_W // 2, config.WINDOW_H // 2
    screen.blit(img, (cx - img.get_width() // 2, cy - 40))
    pygame.draw.rect(screen, (50, 52, 60), (cx - 200, cy, 400, 10))
    pygame.draw.rect(screen, (255, 240, 150), (cx - 200, cy, round(400 * progress), 10))
    pygame.display.flip()


def new_game(screen, seed, warmup_days=None):
    """Build a world, pre-grow it, and add a renderer, a player at the field lab's door,
    and a camera."""
    loading(screen, "Shaping the land and laying out the trails...", 0.0)
    world = World(seed=seed)
    if warmup_days is None:
        warmup_days = config.START_WARMUP_DAYS
    for day in range(warmup_days):
        world.tick()
        if day % 25 == 0:
            loading(screen, f"Letting the plants grow... year {day // config.DAYS_PER_YEAR + 1}",
                    0.05 + 0.85 * day / max(1, warmup_days))
    world.place_windfall()
    world.advance(config.START_HOUR / 24)
    tx, ty = world.trails.door
    player = Player(tx + 0.5, ty + 0.5, world.terrain.surface_height(tx + 0.5, ty + 0.5))
    return set_up(screen, world, player)


def set_up(screen, world, player):
    """A renderer and camera for a world (a new one, or one loaded from a save)."""
    loading(screen, "Drawing the map...", 0.92)
    renderer = Renderer(screen, world)
    cam = Camera(*renderer.iso.world_to_pixel(player.x, player.y, player.z))
    world.events.drain()                      # (nobody heard the years of growing in)
    return world, renderer, player, cam


def continue_game(screen):
    """The saved game, if there is one: (journal, (world, renderer, player, cam), settings,
    message). Anything that couldn't be read comes back None (and the message says so)."""
    if not saving.exists():
        return None, None, None, None
    loading(screen, "Opening your journal...", 0.3)
    journal, world, player, settings, problem = saving.load()
    if journal is None:
        return None, None, None, f"Starting fresh: {problem}, so it was deleted"
    if world is None:
        return journal, None, None, f"Your journal is safe, but {problem}: a fresh world for it"
    try:
        game = set_up(screen, world, player)
    except Exception as e:                       # (the saved world is too old for this code)
        saving.delete()
        return journal, None, None, (f"Your journal is safe, but the saved world was out of date "
                                     f"({type(e).__name__}): a fresh world for it")
    return journal, game, settings, f"Welcome back: {date_text(world)}"


def study_at_lab(world, journal):
    """E at the lab door: study the backpack's samples and the notebook's records. Returns the
    message to show (and advances the clock by the hours it took)."""
    date = date_text(world)
    hours, found, journal.just_named = 0, [], []
    if journal.backpack:
        names, hours, waters, brains, roots = journal.study(date, world.species_list, world.seed, world.varieties)
        journal.just_named += names
        if names:
            found.append(f"identified {', '.join(names)}")
        if waters:
            found.append(f"tested water from {', '.join(waters)}")
        right, marked, misses = journal.last_check
        if marked:
            mark = f"your field guide had {right} of {marked} right"
            if misses:
                was, said = misses[0]
                mark += f" (it took {was} for {said})"
            found.append(mark)
        if brains:
            found.append(f"read {brains} brain{'s' if brains != 1 else ''} (journal, Brains)")
        if "first" in roots:
            found.append("fine fungal threads wrap the roots, joining tree to tree: "
                         "the trees are linked underground! (journal, Underground)")
        elif roots:
            n = roots.count("threads")
            found.append(f"{n} of {len(roots)} root sample{'s' if len(roots) != 1 else ''} had fungal threads"
                         if n else f"no threads in the root sample{'s' if len(roots) != 1 else ''}")
    if journal.notebook:
        check_before = journal.animal_check
        named, still, new_b, note_hours = journal.study_notes(date, KINDS, world.seed)
        hours += note_hours
        journal.just_named += named
        if named:
            found.append(f"named the {', '.join(named)} (journal, Animals)")
        for what, n in still[:2]:
            left = NAME_AFTER - n
            found.append(f"{left} more record{'s' if left != 1 else ''} of {what} and the lab can name it")
        if new_b:
            found.append(f"{new_b} new behavior{'s' if new_b != 1 else ''} on the animal pages")
        if journal.brains_read:
            n = journal.brains_read
            found.append(f"worked out {'a brain' if n == 1 else f'{n} brains'} from the choices you watched "
                         "(journal, Brains: G for animals)")
        if journal.animal_check is not check_before:
            right, marked, misses = journal.animal_check
            mark = f"your animal guide had {right} of {marked} right"
            if misses:
                mark += f" (it took the {misses[0][0]} for the {misses[0][1]})"
            found.append(mark)
    if journal.animals and not journal.binoculars:
        journal.binoculars = True
        found.append("the lab lends you a pair of binoculars: now you can watch animals from twice as far off")
    world.advance(hours / 24)                    # time at the microscope
    took = f"{hours} hour{'s' if hours != 1 else ''} at the lab"
    return f"{took}: {'; '.join(found)}!" if found else f"{took}: nothing new this time"


def main(max_frames=None, screenshot_path=None, warmup_days=None, fake_mouse=None):
    """The extra arguments are for automated testing: run a few frames, pre-grow the world,
    pretend the mouse is somewhere, and save a screenshot."""
    pygame.mixer.pre_init(44100, -16, 2, 512)    # (a small buffer: sounds play without delay)
    pygame.init()
    screen = pygame.display.set_mode((config.WINDOW_W, config.WINDOW_H))
    pygame.display.set_caption(config.TITLE)
    clock = pygame.time.Clock()

    testing = max_frames is not None   # (automated runs neither load nor save the game)
    journal, game, settings, welcome = continue_game(screen) if not testing else (None, None, None, None)
    if game is None:
        game = new_game(screen, config.SEED, warmup_days)
    world, renderer, player, cam = game
    settings = settings or {}
    sound = SoundBoard()
    hud = Hud()
    inspector = Inspector()
    if journal is None:
        journal = Journal()        # what you know: kept when you start a new world (same species)
    journal.look = lambda w, p: observe(w, p, renderer.plant_art)     # what your field guide sees
    book = JournalView()           # the one book: plants, waters, populations...
    overlay_index = settings.get("overlay", 0) if settings.get("overlay", 0) < len(OVERLAY_CYCLE) and config.DEV_TOOLS else 0
    cam.zoom = cam.zoom_target = settings.get("zoom", cam.zoom)

    speed_index = settings.get("speed", config.START_SPEED)
    paused = settings.get("paused", False)
    actual_speed = float(config.SPEEDS[speed_index])   # measured days per second
    if welcome:
        hud.say(welcome)

    def save_game():
        """Save to disk (not in automated runs). Returns seconds taken, or None."""
        if testing:
            return None
        return saving.save(world, journal, player, {"speed": speed_index, "paused": paused,
                                                    "overlay": overlay_index, "zoom": cam.zoom_target})
    autosave_at = time.perf_counter() + config.AUTOSAVE_MINUTES * 60
    fieldwork = Fieldwork()                # watching animals, recording calls
    pointed = None
    fresh_start_until = 0.0                # F9 was pressed once: a second press before this starts over
    last_input = time.perf_counter()       # (sitting with no input for a while: the screen goes quiet)
    quiet = False
    woke = False                           # a key just woke the quiet screen: it doesn't also walk you off

    def get_up():
        camp_of(world).stand(world, player, journal)
        world.events.emit("stand", player.x, player.y)

    frame = 0
    running = True
    while running:
        dt = min(clock.tick(config.FPS) / 1000, 0.1)

        # --- input ---
        for event in pygame.event.get():
            if quiet:                            # the screen has gone quiet: only a key brings it back
                if event.type == pygame.KEYDOWN:
                    quiet, woke = False, True
                    last_input = time.perf_counter()
                    continue                     # (that key only woke the screen)
                if event.type != pygame.QUIT:
                    continue                     # (the mouse is ignored: a nudge of the desk won't wake it)
            elif event.type in (pygame.KEYDOWN, pygame.MOUSEBUTTONDOWN, pygame.MOUSEWHEEL) or (
                    event.type == pygame.MOUSEMOTION and max(map(abs, event.rel)) > 3):
                last_input = time.perf_counter()  # (busy with the mouse or keys: not quiet yet)
                if event.type in (pygame.KEYDOWN, pygame.MOUSEBUTTONDOWN):
                    hud.dismiss()                # (a key or a click puts away the message)
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and book.open:     # leafing through the journal
                shift = event.mod & pygame.KMOD_SHIFT
                if event.key in (pygame.K_ESCAPE, pygame.K_j):
                    book.open = False
                    book.shut(journal)
                    world.events.emit("journal_close")
                elif event.key in (pygame.K_w, pygame.K_UP):
                    if book.move(-1, world, journal):
                        world.events.emit("page")
                elif event.key in (pygame.K_s, pygame.K_DOWN):
                    if book.move(1, world, journal):
                        world.events.emit("page")
                elif event.key in (pygame.K_a, pygame.K_d, pygame.K_LEFT, pygame.K_RIGHT) and book.mode == "brains":
                    book.brains.cycle(-1 if event.key in (pygame.K_a, pygame.K_LEFT) else 1)
                elif event.key in (pygame.K_a, pygame.K_d, pygame.K_LEFT, pygame.K_RIGHT) and book.mode == "waters":
                    if book.waters.cycle(-1 if event.key in (pygame.K_a, pygame.K_LEFT) else 1):
                        world.events.emit("page")
                elif event.key in (pygame.K_a, pygame.K_d, pygame.K_LEFT, pygame.K_RIGHT) and book.mode == "plants":
                    if book.open_close(-1 if event.key in (pygame.K_a, pygame.K_LEFT) else 1, world, journal):
                        world.events.emit("page")
                elif event.key in (pygame.K_a, pygame.K_d, pygame.K_LEFT, pygame.K_RIGHT) and book.mode == "guide":
                    if book.guide.bolder(-1 if event.key in (pygame.K_a, pygame.K_LEFT) else 1, journal):
                        world.events.emit("page")
                elif event.key == pygame.K_g and book.mode == "guide":
                    book.guide.switch()
                    world.events.emit("page")
                elif event.key == pygame.K_g and book.mode == "brains":
                    book.switch_brains()
                    world.events.emit("page")
                elif event.key == pygame.K_TAB:
                    if book.turn(-1 if shift else 1):
                        world.events.emit("page")
                elif event.key in PAGE_KEYS[:len(SECTIONS)]:
                    if book.turn_to(SECTIONS[PAGE_KEYS.index(event.key)][0]):
                        world.events.emit("page")
                elif event.key == pygame.K_SPACE:
                    paused = not paused
            elif book.open and event.type in (pygame.MOUSEWHEEL, pygame.MOUSEBUTTONDOWN,
                                              pygame.MOUSEBUTTONUP, pygame.MOUSEMOTION):
                if book.mouse(event, world, journal):
                    world.events.emit("page")
                play = book.animals.take_play()
                if play:
                    sound.play(*play)               # a recording played back from the journal
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_j:
                    book.open = True
                    world.events.emit("journal_open")
                elif event.key == pygame.K_m:
                    hud.say("Sound off" if sound.toggle_mute() else "Sound on")
                elif event.key == pygame.K_q:
                    msg = fieldwork.start(world, player, journal, pointed, speed_index == 0 and not paused)
                    if msg:
                        hud.say(msg)
                elif event.key == pygame.K_c:
                    hud.say(fieldwork.record_call(world, player, journal, date_text(world), time.perf_counter()))
                elif event.key == pygame.K_v:
                    hud.say(fieldwork.toggle_count(world, player, journal, date_text(world),
                                                   speed_index == 0 and not paused, time.perf_counter()))
                elif event.key == pygame.K_e and getattr(pointed, "kind", "") == "campfire" \
                        and care.tile_reach(player, pointed.x, pointed.y):
                    msg, ev = camp_of(world).tend_fire(world, pointed)   # (sitting or standing)
                    hud.say(msg)
                    world.events.emit(ev, pointed.x + 0.5, pointed.y + 0.5)
                elif event.key == pygame.K_e and player.sitting:
                    get_up()
                elif event.key == pygame.K_e and camp_of(world).chair is not None and (
                        (getattr(pointed, "kind", "") == "chair" and care.tile_reach(player, pointed.x, pointed.y))
                        or player.tile == (camp_of(world).chair.x, camp_of(world).chair.y)):   # (standing at it)
                    pointed = camp_of(world).chair
                    msg, ev = camp_of(world).sit(world, player)
                    hud.say(msg)
                    world.events.emit(ev, pointed.x + 0.5, pointed.y + 0.5)
                elif event.key == pygame.K_b:
                    msg, ev = camp_of(world).pitch_or_pack(world, player, date_text(world))
                    hud.say(msg)
                    world.events.emit(ev, player.x, player.y)
                elif event.key == pygame.K_e:
                    if near_lab(world, player) and (journal.backpack or journal.notebook
                                                    or (journal.animals and not journal.binoculars)):
                        hud.say(study_at_lab(world, journal))
                        world.events.emit("identified" if journal.just_named else "study")
                    else:
                        msg, hours = care.use(world, journal, player, pointed, pointed_tile, date_text(world))
                        if hours:
                            world.advance(hours / 24)
                        hud.say(msg)
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key in SPEED_KEYS:
                    speed_index = SPEED_KEYS.index(event.key)
                    actual_speed = float(config.SPEEDS[speed_index])
                elif event.key == pygame.K_f:
                    tx, ty = player.tile
                    direction = player.came_from()
                    if direction is None:                    # just arrived: point at the lab
                        lx, ly = world.lab.center
                        dx, dy = lx - player.x, ly - player.y
                        n = max(abs(dx), abs(dy)) or 1
                        direction = (round(dx / n), round(dy / n))
                    result = world.toggle_marker(tx, ty, direction, date_text(world))
                    if result == "removed":
                        hud.say("You pick the marker back up")
                        world.events.emit("marker_take", tx, ty)
                    elif result is None:
                        hud.say("No room for a marker here")
                        world.events.emit("nothing")
                    else:
                        hud.say(f"Marker {result.number} ({result.color_name} ribbon) placed")
                        world.events.emit("marker_place", tx, ty)
                elif event.key == pygame.K_r:
                    tx, ty = pointed_tile if pointed_tile and care.tile_reach(player, *pointed_tile) else player.tile
                    msg = journal.take_roots(world, tx, ty, date_text(world))
                    hud.say(msg)
                    world.events.emit("dig" if msg.startswith("You dig") else "nothing", tx, ty)
                elif event.key == pygame.K_o and config.DEV_TOOLS:      # (a dev tool)
                    overlay_index = (overlay_index + 1) % len(OVERLAY_CYCLE)
                elif event.key == pygame.K_i:
                    inspector.expanded = not inspector.expanded
                elif event.key == pygame.K_n:
                    world, renderer, player, cam = new_game(screen, random.randrange(1_000_000))
                    fieldwork = Fieldwork()
                elif event.key == pygame.K_F9:
                    if time.perf_counter() > fresh_start_until:
                        fresh_start_until = time.perf_counter() + FRESH_START_SECONDS
                        hud.say("Press F9 again to delete your save and start over (new world, empty journal)")
                    else:
                        fresh_start_until = 0.0
                        if not testing:
                            saving.delete()
                        world, renderer, player, cam = new_game(screen, config.SEED)
                        journal = Journal()
                        journal.look = lambda w, p: observe(w, p, renderer.plant_art)
                        book = JournalView()
                        fieldwork = Fieldwork()
                        overlay_index = 0
                        hud.say("Save deleted: a fresh start")
                        autosave_at = time.perf_counter() + config.AUTOSAVE_MINUTES * 60
                elif event.key == pygame.K_F5:
                    took = save_game()
                    hud.say("Game saved" if took is not None else "(Not saving: this is a test run)")
                    autosave_at = time.perf_counter() + config.AUTOSAVE_MINUTES * 60
                elif event.key == pygame.K_PERIOD and paused:
                    world.tick()            # jump to the start of the next day
            elif event.type == pygame.KEYUP and event.key == pygame.K_q:
                msg = fieldwork.stop()
                if msg:
                    hud.say(msg)
            elif event.type == pygame.MOUSEWHEEL:
                cam.zoom_by(event.y)

        # --- world time: flows continuously, within a time budget so frames stay smooth ---
        days_done = 0.0
        if not paused:
            before = world.time
            world.advance(dt * config.SPEEDS[speed_index],
                          deadline=time.perf_counter() + config.SIM_TIME_BUDGET)
            days_done = world.time - before
        if dt > 0 and not paused:
            actual_speed += (days_done / dt - actual_speed) * min(1.0, dt * 2)

        # --- real time: player and camera ---
        keys = pygame.key.get_pressed()
        ix = (keys[pygame.K_d] or keys[pygame.K_RIGHT]) - (keys[pygame.K_a] or keys[pygame.K_LEFT])
        iy = (keys[pygame.K_s] or keys[pygame.K_DOWN]) - (keys[pygame.K_w] or keys[pygame.K_UP])
        if book.open:
            ix = iy = 0                     # reading, not walking
        if woke:                            # (until the key that woke the screen is let go)
            woke = bool(ix or iy)
            ix = iy = 0
        if player.sitting and (ix or iy):
            get_up()                        # walking off: out of the chair
        player.update(dt, ix, iy, world)
        world.shore.roll_waves(dt)                   # (real time: the drawing and the sanderlings follow them)
        if speed_index == 0 and not paused:
            world.critters.live(dt, player)          # the animals near you, moment to moment
        else:
            world.critters.realized[:] = False       # (faster: they all live on the daily schedule)
        cam.update(dt, *renderer.iso.world_to_pixel(player.x, player.y, player.z))
        msg = camp_of(world).update(world, player, list(world.events.queue), dt, speed_index == 0 and not paused)
        if msg:
            hud.say(msg)
        quiet = player.sitting and not book.open and time.perf_counter() - last_input > config.QUIET_AFTER
        fieldwork.hear(world, list(world.events.queue), time.perf_counter())   # (before the sound board empties it)
        fieldwork.update_count(dt, world, player, speed_index == 0 and not paused)
        if fieldwork.watching:
            if book.open or not keys[pygame.K_q]:
                fieldwork.stop()
            else:
                msg = fieldwork.update(dt, world, player, journal, date_text(world), speed_index == 0 and not paused)
                if msg:
                    hud.say(msg)
        sound.update(dt, world, player, renderer, quiet=book.open)

        # --- what's under the mouse ---
        mouse = fake_mouse or pygame.mouse.get_pos()
        plant, tile = renderer.pick(cam, *mouse)
        if plant is not None and plant.species is not None and not visible(world, plant):
            plant = None                    # a fungus out of season: nothing to see there
        critter = renderer.pick_critter(*mouse)
        if critter is not None:
            plant = critter                 # animals are in front of everything
        pointed = plant                     # (what E acts on: whatever is under the mouse)
        pointed_tile = tile
        covers = getattr(plant, "tiles", None)          # (anything pickable says which tiles it covers)
        hover_tiles = (list(covers()) if covers else [(plant.x, plant.y)]) if plant is not None and critter is None else (
            [tile] if tile and critter is None else [])
        if quiet:
            hover_tiles = []                # (just the world)

        # --- draw ---
        renderer.fades = paused or config.SPEEDS[speed_index] <= config.FADE_MAX_SPEED
        renderer.overlay = OVERLAY_CYCLE[overlay_index]
        world.network.shown = set(world.network.keys)    # (the overlay is a dev tool: it shows all of it)
        renderer.speed = config.SPEEDS[speed_index]
        renderer.draw(cam, player, hover_tiles)
        if quiet:
            hud.draw_quiet(screen, world)
        else:
            hud.draw_status(screen, world, config.SPEEDS[speed_index], paused, actual_speed, clock.get_fps(),
                            renderer.overlay, player, journal)
        if book.open:
            book.draw(screen, journal, world, renderer.plant_art, dt)
        elif not quiet:
            inspector.draw(screen, describe(world, renderer.plant_art, plant, tile, journal, player))
            hud.draw_watch(screen, fieldwork.status(world))
            log = camp_of(world).log if player.sitting else None
            if log is not None:
                hud.draw_camp_log(screen, log.summary(world, journal))
        pygame.display.flip()

        frame += 1
        if max_frames is not None and frame >= max_frames:
            if screenshot_path:
                pygame.image.save(screen, screenshot_path)
            running = False
        if time.perf_counter() > autosave_at:
            save_game()
            autosave_at = time.perf_counter() + config.AUTOSAVE_MINUTES * 60

    if not testing:
        loading(screen, "Saving...", 1.0)
    save_game()                                  # (quitting: carry on from here next time)
    pygame.quit()


if __name__ == "__main__":
    main()
