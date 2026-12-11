"""The walking character. Position is in tile coordinates (floats), so x=10.5 is the
middle of tile column 10.

Movement eases in and out: velocity glides toward the target instead of jumping,
which makes starting, stopping and turning feel smooth. Height (z, in terrain levels)
glides too, so stepping up or down a level is a little hop instead of a jump cut.
You can wade through shallow water (slowly), but not deep water. Walking is quickest on a
trail; off the trail you push through plants and rough ground a little slower.

The character remembers the last tiles it walked (breadcrumbs), so a marker left at a fork
can point back the way you came.
"""
import math

import config

OFF_TRAIL = 0.8          # walking speed off the trail, compared to on it


class Player:
    sitting = False             # in your camp chair (sim/camp.py): (a class default, for old saves)

    def __init__(self, x, y, z=0.0):
        self.x = x
        self.y = y
        self.z = float(z)       # height in terrain levels (for drawing)
        self.vx = 0.0           # current velocity on SCREEN, art pixels per second
        self.vy = 0.0
        self.facing = "down"    # "down", "up", "left", "right" (as seen on screen)
        self.moving = False
        self.walk_time = 0.0    # drives the walk animation
        self.breadcrumbs = [self.tile]   # tiles walked, oldest first

    def update(self, dt, input_x, input_y, world):
        """input_x / input_y are the key directions on SCREEN: -1, 0 or 1
        (right = +x, down = +y)."""
        length = math.hypot(input_x, input_y)
        if self.sitting:                               # (main.py gets you up when you walk)
            length = input_x = input_y = 0
        if length:
            target_x = input_x / length * config.PLAYER_SPEED   # normalized: diagonals aren't faster
            target_y = input_y / length * config.PLAYER_SPEED
            if input_y < 0:
                self.facing = "up"
            elif input_y > 0:
                self.facing = "down"
            else:
                self.facing = "right" if input_x > 0 else "left"
        else:
            target_x = target_y = 0.0

        # Ease velocity toward the target (frame-rate independent smoothing).
        k = 1 - math.exp(-config.PLAYER_ACCEL * dt)
        self.vx += (target_x - self.vx) * k
        self.vy += (target_y - self.vy) * k
        speed = math.hypot(self.vx, self.vy)
        if not length and speed < 1:
            self.vx = self.vy = speed = 0.0

        # Turn screen velocity into tile velocity. This undoes the isometric projection:
        #   screen_x = (x - y) * TILE_W/2      screen_y = (x + y) * TILE_H/2
        hw, hh = config.TILE_W / 2, config.TILE_H / 2
        dx = (self.vx / hw + self.vy / hh) / 2
        dy = (self.vy / hh - self.vx / hw) / 2

        tx, ty = self.tile
        if world.is_wet(tx, ty) and not world.on_stones(tx, ty):   # wading (rivers, shallows, floods) is slow
            dx, dy = dx * 0.5, dy * 0.5
        elif not world.trails.on_trail[ty, tx]:        # off the trail: a bit slower
            dx, dy = dx * OFF_TRAIL, dy * OFF_TRAIL

        # Move, but not into deep water. If the diagonal is blocked, try sliding along one axis.
        margin = 0.3
        nx = min(max(self.x + dx * dt, margin), world.width - margin)
        ny = min(max(self.y + dy * dt, margin), world.height - margin)
        if self._can_stand(world, nx, ny):
            self.x, self.y = nx, ny
        elif self._can_stand(world, nx, self.y):
            self.x = nx
        elif self._can_stand(world, self.x, ny):
            self.y = ny

        tx, ty = self.tile
        if (tx, ty) != self.breadcrumbs[-1]:
            self.breadcrumbs.append((tx, ty))
            del self.breadcrumbs[:-400]
        wade = 0.3 * min(1.0, 2 * float(world.rivers.wet[ty, tx])) if world.terrain.depth[ty, tx] > 0 else 0.0
        if world.on_stones(tx, ty):
            wade = 0.0                                 # up on the stepping stones
        target_z = world.terrain.surface_height(self.x, self.y) - (wade or (0.12 if world.floods.flooded[ty, tx] else 0))
        self.z += (target_z - self.z) * (1 - math.exp(-25 * dt))

        self.moving = speed > 6
        if self.moving:
            self.walk_time += dt * speed / config.PLAYER_SPEED   # legs slow down as you stop
        else:
            self.walk_time = 0.0

    def _can_stand(self, world, x, y):
        tx, ty = int(x), int(y)
        if world.is_blocked(tx, ty) and (tx, ty) != self.tile:   # (a tree fell on you: walk out)
            return False
        cx, cy = self.tile
        if (tx, ty) != (cx, cy) and not world.terrain.can_step(cx, cy, tx, ty):
            return False                                          # a cliff: find another way
        return world.terrain.depth[ty, tx] <= 1

    def came_from(self):
        """Which way (one of the 8 neighbor steps) points back along the way you walked here:
        toward where you were a few tiles ago. None if you haven't walked anywhere yet."""
        x, y = self.tile
        for bx, by in reversed(self.breadcrumbs):
            if max(abs(bx - x), abs(by - y)) >= 3:
                dx, dy = bx - x, by - y
                n = max(abs(dx), abs(dy))
                return round(dx / n), round(dy / n)
        return None

    @property
    def tile(self):
        return int(self.x), int(self.y)
