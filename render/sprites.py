"""Pixel art for the character: a hiker with a wide-brimmed hat and a big expedition pack (a
rolled sleeping mat strapped on top, side pockets), drawn by code one pixel at a time so the
walk can be built from parts.

Frames are 10 pixels wide and 15 tall. The walk is 8 frames per two steps:
  contact (body lowest) -> passing (one foot lifted, body up) -> contact on the other foot...
with the arms swinging against the legs and the body bobbing a pixel, so it reads smoothly.

After dark the character holds a flashlight in front (the beam itself is light, drawn by the
atmosphere; the lens glows, drawn by the renderer after the night tint).
"""
import pygame

import config

PALETTE = {
    "h": (150, 105, 60),   # hat
    "H": (112, 76, 42),    # hat brim
    "s": (240, 196, 150),  # skin
    "e": (40, 30, 30),     # eyes
    "r": (92, 62, 40),     # hair
    "c": (70, 120, 170),   # shirt
    "C": (54, 94, 136),    # shirt, shaded
    "k": (176, 120, 62),   # pack
    "K": (132, 88, 44),    # pack, shaded / pockets
    "m": (88, 128, 82),    # rolled sleeping mat
    "S": (78, 54, 36),     # straps
    "p": (62, 62, 84),     # pants
    "P": (46, 46, 64),     # far leg
    "b": (70, 45, 30),     # boots
    "l": (150, 150, 158),  # flashlight
    "L": (255, 246, 190),  # lens
}

W, H = 10, 15
PLAYER_ANCHOR = (5, 14)    # the pixel between the feet: this sits on the player's position
FRAMES = 8
# Per walk frame: body bob (1 = a pixel lower), and which foot is lifted (front/back views).
BOB = [1, 0, 0, 0, 1, 0, 0, 0]
LIFT_L = [0, 1, 1, 0, 0, 0, 0, 0]
LIFT_R = [0, 0, 0, 0, 0, 1, 1, 0]
# Side view: where the near and far feet are (x offset from the hip) and if lifted.
SIDE_NEAR = [(2, 0), (1, 0), (0, 0), (-1, 0), (-2, 0), (-1, 1), (0, 1), (1, 1)]
SIDE_FAR = [(-2, 0), (-1, 1), (0, 1), (1, 1), (2, 0), (1, 0), (0, 0), (-1, 0)]


class Grid:
    def __init__(self):
        self.px = {}

    def put(self, x, y, ch):
        if 0 <= x < W and 0 <= y < H:
            self.px[(x, y)] = ch

    def rows(self, ch, x0, x1, y0, y1):
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                self.put(x, y, ch)

    def text(self, lines, x0, y0):
        for j, line in enumerate(lines):
            for i, ch in enumerate(line):
                if ch != ".":
                    self.put(x0 + i, y0 + j, ch)

    def surface(self):
        img = pygame.Surface((W, H), pygame.SRCALPHA)
        for (x, y), ch in self.px.items():
            img.set_at((x, y), PALETTE[ch])
        return img


def front(k, walking, back, light):
    """Facing the camera (back=False) or away from it (back=True), walk frame k."""
    g = Grid()
    bob = BOB[k] if walking else 0
    lift_l = LIFT_L[k] if walking else 0
    lift_r = LIFT_R[k] if walking else 0
    t = bob                                          # the upper body moves down with the bob
    # Legs (rows 11..14): two legs, a lifted foot is a pixel higher.
    for x, lift in ((3, lift_l), (6, lift_r)):
        foot = 14 - lift
        for y in range(11 + t, foot):
            g.put(x, y, "p")
        g.put(x, foot, "b")
        g.put(x + (-1 if x < 5 else 1) if not back else x, foot, "b")
    if back:
        # The pack covers the back: mat on top, pack body, pockets, straps.
        g.text(["..hhhh....", ".HHHHHHH..", "..rrrr...."], 1, t + 0)
        g.rows("m", 1, 8, t + 3, t + 3)
        g.put(1, t + 3, "K"), g.put(8, t + 3, "K")
        g.rows("k", 1, 8, t + 4, t + 10)
        g.rows("K", 1, 8, t + 10, t + 10)
        g.rows("K", 3, 6, t + 7, t + 8)                # front pocket
        g.put(1, t + 6, "K"), g.put(8, t + 6, "K")     # side pockets
        g.put(1, t + 7, "K"), g.put(8, t + 7, "K")
        arm_x = (0, 9)
    else:
        g.text(["...hhhh...", "..HHHHHH..", "...ssss...", "...esse...", "...ssss..."], 0, t)
        # The pack shows behind: its top and mat above the shoulders, its sides past them.
        g.rows("m", 1, 2, t + 3, t + 3), g.rows("m", 7, 8, t + 3, t + 3)
        g.put(1, t + 4, "k"), g.put(8, t + 4, "k"), g.put(2, t + 4, "k"), g.put(7, t + 4, "k")
        g.rows("k", 1, 1, t + 5, t + 9), g.rows("k", 8, 8, t + 5, t + 9)
        g.rows("c", 2, 7, t + 5, t + 10)
        g.rows("C", 2, 7, t + 10, t + 10)
        g.put(3, t + 5, "S"), g.put(6, t + 5, "S"), g.put(3, t + 6, "S"), g.put(6, t + 6, "S")
        g.rows("S", 3, 6, t + 8, t + 8)                # chest strap
        arm_x = (1, 8)
    # Arms: hanging at the sides, swinging (a hand forward shows a pixel higher).
    for side, x in enumerate(arm_x):
        forward = (lift_r if side == 0 else lift_l)
        if light and not back and side == 1:          # holding the flashlight out in front
            g.put(x, t + 6, "c"), g.put(x - 1, t + 7, "s"), g.put(x - 1, t + 8, "l"), g.put(x - 1, t + 9, "L")
            continue
        for y in range(t + 5, t + 8 - forward):
            g.put(x, y, "c" if not back else "C")
        g.put(x, t + 8 - forward, "s")
    return g.surface()


def side(k, walking, light):
    """Facing right, walk frame k (left is the mirror image)."""
    g = Grid()
    bob = BOB[k] if walking else 0
    t = bob
    hip = 5
    near = SIDE_NEAR[k] if walking else (0, 0)
    far = SIDE_FAR[k] if walking else (0, 0)
    for (dx, lift), color in ((far, "P"), (near, "p")):
        foot_y = 14 - lift
        fx = hip + dx
        top = 12 + t
        for y in range(top, foot_y):                 # the leg, leaning toward the foot
            f = (y - top + 1) / max(1, foot_y - top + 1)
            x = round(hip + dx * f - 0.5 * (dx < 0))
            g.put(x, y, color)
            if color == "p" and y == top:            # thigh: a bit thicker
                g.put(x - 1 if dx < 0 else x + 1 if dx > 0 else x - 1, y, color)
        g.put(fx, foot_y, "b"), g.put(fx + 1, foot_y, "b")
    g.rows("p", 4, 6, 11 + t, 11 + t)                # hips
    # Head and hat (brim sticks out in front), torso, and the big pack on the back (left).
    g.text(["...hhhh...", "..HHHHHHH.", "...rsss...", "...rsse...", "....sss..."], 0, t)
    g.rows("c", 4, 6, t + 5, t + 10)
    g.rows("C", 4, 6, t + 10, t + 10)
    g.rows("m", 0, 3, t + 3, t + 3)
    g.rows("k", 0, 3, t + 4, t + 10)
    g.rows("K", 0, 0, t + 5, t + 9)
    g.rows("K", 1, 2, t + 7, t + 8)                    # side pocket
    g.put(3, t + 5, "S"), g.put(3, t + 9, "S")
    # The near arm: swings against the near leg, or holds the flashlight out.
    if light:
        g.put(6, t + 6, "c"), g.put(7, t + 7, "s"), g.put(8, t + 7, "l"), g.put(9, t + 7, "L")
    else:
        swing = -near[0] // 2 if walking else 0
        g.put(5, t + 6, "c"), g.put(5 + (swing > 0) - (swing < 0), t + 7, "c")
        g.put(5 + swing, t + 8, "s")
    return g.surface()


# Sitting in the camp chair (sim/camp.py): its own little frames, a bit wider, the pack set down
# on the ground beside the chair. Drawn over the chair's own picture (render/plant_art.py), with
# the chair's back over you when you face away. The anchor is the chair's foot, as when standing.
SIT_W, SIT_H = 16, 15
SIT_ANCHOR = (8, 14)
SIT_FRONT = [               # facing the camera: knees toward you, hands in the lap
    "......hhhh......",
    ".....HHHHHH.....",
    "......ssss......",
    "......esse......",
    "......ssss......",
    ".....cccccc.....",
    ".....cccccc.....",
    ".....cCCCCc.....",
    ".kk..spppps.....",
    "kkkk.pppppp.....",
    "kKKk.pp..pp.....",
    "kkkk.pp..pp.....",
    "kKKk.pp..pp.....",
    "kkkk.bb..bb.....",
    "................",
]
SIT_BACK = [                # facing away: hat, hair, and the chair's cloth back over you
    "......hhhh......",
    ".....HHHHHH.....",
    "......rrrr......",
    "......rrrr......",
    ".....ffffff.....",
    "....FxxxxxxF....",
    "....FxxxxxxF....",
    "....FxxxxxxF....",
    "....FxxxxxxF....",
    "....FxxxxxxF....",
    "....F......F....",
    "................",
    "................",
    "................",
    "................",
]
SIT_SIDE = [                # facing right: leaning back a little, knees up, boots on the ground
    "....hhhh........",
    "...HHHHHHH......",
    "....rsss........",
    "....rsse........",
    ".....sss........",
    "....ccc.........",
    "....ccc.........",
    "....cccs........",
    "...ppppppp......",
    "...ppppppp......",
    ".kk......pp.....",
    "kkkk.....pp.....",
    "kKKk.....pp.....",
    "kkkk.....bbb....",
    "................",
]
SIT_PALETTE = dict(PALETTE, x=(150, 72, 48), F=(58, 60, 66), f=(110, 52, 34))


def sitting(lines, light):
    img = pygame.Surface((SIT_W, SIT_H), pygame.SRCALPHA)
    for y, line in enumerate(lines):
        for x, ch in enumerate(line):
            if ch != ".":
                img.set_at((x, y), SIT_PALETTE[ch])
    return img


class PlayerSprites:
    def __init__(self):
        self.frames = {}
        for light in (False, True):
            for walking in (False, True):
                ks = range(FRAMES) if walking else range(1)
                self.frames[("down", walking, light)] = [front(k, walking, False, light) for k in ks]
                self.frames[("up", walking, light)] = [front(k, walking, True, light) for k in ks]
                right = [side(k, walking, light) for k in ks]
                self.frames[("right", walking, light)] = right
                self.frames[("left", walking, light)] = [pygame.transform.flip(f, True, False) for f in right]
        right = sitting(SIT_SIDE, False)
        self.sit = {"down": sitting(SIT_FRONT, False), "up": sitting(SIT_BACK, False),
                    "right": right, "left": pygame.transform.flip(right, True, False)}
        self.shadow = pygame.Surface((10, 3), pygame.SRCALPHA)
        pygame.draw.ellipse(self.shadow, (0, 0, 0, 90), self.shadow.get_rect())

    def get(self, facing, moving, walk_time, light=False):
        frames = self.frames[(facing, moving, light)]
        if not moving:
            return frames[0]
        return frames[int(walk_time * config.WALK_ANIM_FPS) % len(frames)]

    @staticmethod
    def bob(moving, walk_time):
        """How many pixels the body is bobbed down in the current walk frame."""
        return BOB[int(walk_time * config.WALK_ANIM_FPS) % FRAMES] if moving else 0

    @staticmethod
    def lens(facing):
        """Where the flashlight's lens is, relative to the anchor (art pixels), or None."""
        return {"down": (2, -5), "right": (4, -7), "left": (-5, -7)}.get(facing)
