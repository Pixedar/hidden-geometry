"""Procedural physical worlds whose hidden variables have a known shape.

Every video is rendered from a handful of numbers, so the geometry a model
builds can be compared against the geometry of the world that produced it.

  direction  one ball crossing the frame in direction theta (24 values).
             Each path is centred on the middle of the frame, so theta and
             theta+180 cover the same pixels in opposite temporal order:
             only the arrow of time separates them.            -> circle S^1
  torus      a red and a blue ball moving in independent directions
             theta1, theta2 (16 x 16).                         -> torus T^2
  gravity    a ball thrown under gravity g that bounces with restitution e.
             Neither is visible in any single frame. Every clip also appears
             time-reversed; with e < 1 the reversed bounce gains energy,
             which no real ball does.                          -> hidden physics

All videos are uint8 arrays of shape (T, S, S, 3). Rendering is deterministic.
"""
import numpy as np

T = 17    # frames per clip (4k+1 for the Wan VAE; V-JEPA 2 takes the first 16)
S = 256   # pixels per side

COLORS = {
    'red':    (0.90, 0.24, 0.20),
    'green':  (0.25, 0.78, 0.35),
    'blue':   (0.25, 0.45, 0.92),
    'yellow': (0.94, 0.82, 0.24),
}
_yy, _xx = np.mgrid[0:S, 0:S].astype(np.float32)


def background(kind):
    if kind == 'dark':
        return np.full((S, S, 3), 0.16, np.float32)
    if kind == 'checker':
        c = (((_yy // 32) + (_xx // 32)) % 2).astype(np.float32)
        return np.repeat((0.33 + 0.18 * c)[..., None], 3, axis=2)
    if kind == 'gradient':
        t = (_yy / (S - 1))[..., None]
        top, bottom = np.array([0.55, 0.70, 0.90]), np.array([0.93, 0.90, 0.84])
        return ((1 - t) * top + t * bottom).astype(np.float32)
    if kind == 'noise':
        rng = np.random.default_rng(7)
        z = rng.random((S // 16 + 1, S // 16 + 1)).astype(np.float32)
        z = np.kron(z, np.ones((16, 16), np.float32))[:S, :S]
        k = np.ones(15, np.float32) / 15
        for axis in (0, 1):
            z = np.apply_along_axis(lambda v: np.convolve(v, k, 'same'), axis, z)
        return np.repeat((0.25 + 0.35 * z)[..., None], 3, axis=2)
    raise ValueError(kind)


def draw_ball(img, cx, cy, r, color):
    """Anti-aliased shaded disk, drawn in place on a float image."""
    d = np.sqrt((_xx - cx) ** 2 + (_yy - cy) ** 2)
    alpha = np.clip(r + 0.5 - d, 0, 1)[..., None]
    hl = np.sqrt((_xx - cx + 0.35 * r) ** 2 + (_yy - cy + 0.35 * r) ** 2) / (1.3 * r)
    shade = (1.0 - 0.35 * np.clip(hl, 0, 1))[..., None]
    img *= 1 - alpha
    img += alpha * shade * np.asarray(color, np.float32)


def _to_uint8(frames):
    return (np.clip(np.stack(frames), 0, 1) * 255 + 0.5).astype(np.uint8)


def _straight_path(centre, theta, length):
    """Positions over T frames, path centred on `centre`; theta=0 is rightwards, 90 is upwards."""
    u = np.array([np.cos(theta), -np.sin(theta)])          # screen y points down
    s = (np.arange(T) / (T - 1) - 0.5) * length
    return centre[None, :] + s[:, None] * u[None, :]


class World:
    """A list of parameter dicts plus a deterministic renderer."""
    name = ''

    def __init__(self):
        self.items = self._items()

    def __len__(self):
        return len(self.items)

    def meta(self):
        keys = self.items[0].keys()
        return {k: np.array([it[k] for it in self.items]) for k in keys}

    def video(self, i):
        return self._render(self.items[i])


class Direction(World):
    name = 'direction'
    THETAS = np.deg2rad(np.arange(24) * 15.0)
    BGS = ['dark', 'checker', 'gradient']
    COLS = ['red', 'green', 'blue']
    RADII = [12, 18]

    def _items(self):
        rng = np.random.default_rng(1)
        out = []
        for ti, th in enumerate(self.THETAS):
            for bi in range(len(self.BGS)):
                for ci in range(len(self.COLS)):
                    for ri, r in enumerate(self.RADII):
                        jx, jy = rng.uniform(-6, 6, 2)
                        out.append(dict(theta=th, theta_idx=ti, bg=bi, color=ci, radius=r,
                                        cx=S / 2 + jx, cy=S / 2 + jy))
        return out

    def _render(self, it):
        bg = background(self.BGS[it['bg']])
        path = _straight_path(np.array([it['cx'], it['cy']]), it['theta'], 150.0)
        frames = []
        for x, y in path:
            f = bg.copy()
            draw_ball(f, x, y, it['radius'], COLORS[self.COLS[it['color']]])
            frames.append(f)
        return _to_uint8(frames)


class Torus(World):
    name = 'torus'
    THETAS = np.deg2rad(np.arange(16) * 22.5)

    def _items(self):
        return [dict(theta1=a, theta2=b, i1=i, i2=j)
                for i, a in enumerate(self.THETAS) for j, b in enumerate(self.THETAS)]

    RED_AT, BLUE_AT = (80.0, 128.0), (176.0, 128.0)   # path centres (x, y); theta1 = red ball

    def _render(self, it):
        bg = background('dark')
        p1 = _straight_path(np.array(self.RED_AT), it['theta1'], 90.0)
        p2 = _straight_path(np.array(self.BLUE_AT), it['theta2'], 90.0)
        frames = []
        for (x1, y1), (x2, y2) in zip(p1, p2):
            f = bg.copy()
            draw_ball(f, x1, y1, 13, COLORS['red'])
            draw_ball(f, x2, y2, 13, COLORS['blue'])
            frames.append(f)
        return _to_uint8(frames)


class TorusDense(Torus):
    """The two-ball world sampled 48 x 48 (7.5 degree steps), for dense visualisation."""
    name = 'torus_dense'
    THETAS = np.deg2rad(np.arange(48) * 7.5)


class Torus24(Torus):
    """Controls for the up/down lead of the dense views, 24 x 24 (15 degree steps)."""
    name = 'torus24'
    THETAS = np.deg2rad(np.arange(24) * 15.0)


class TorusSwap(Torus24):
    """Positions swapped: red ball on the right, blue on the left."""
    name = 'torus_swap'
    RED_AT, BLUE_AT = (176.0, 128.0), (80.0, 128.0)


class TorusRot(Torus24):
    """Scene turned 90 degrees: red ball on top, blue below."""
    name = 'torus_rot'
    RED_AT, BLUE_AT = (128.0, 80.0), (128.0, 176.0)


class DirectionDense(World):
    """One red ball on the dark background in 360 directions (1 degree steps), no jitter."""
    name = 'direction_dense'

    def _items(self):
        return [dict(theta=np.deg2rad(d), theta_idx=d) for d in range(360)]

    def _render(self, it):
        bg = background('dark')
        frames = []
        for x, y in _straight_path(np.array([S / 2, S / 2]), it['theta'], 150.0):
            f = bg.copy()
            draw_ball(f, x, y, 15, COLORS['red'])
            frames.append(f)
        return _to_uint8(frames)


class Gravity(World):
    name = 'gravity'
    GS = [1.5, 2.5, 3.5, 4.5, 5.5]          # px / frame^2
    ES = [0.45, 0.70, 0.92]                  # coefficient of restitution
    BGS = ['dark', 'gradient']
    COLS = ['red', 'green', 'yellow']
    FLOOR = 228.0
    R = 12.0
    PER = 12                                  # random launches per (g, e)

    def _items(self):
        rng = np.random.default_rng(2)
        out = []
        for gi, g in enumerate(self.GS):
            for ei, e in enumerate(self.ES):
                for k in range(self.PER):
                    vx = rng.uniform(5, 8) * rng.choice([-1, 1])
                    x0 = rng.uniform(30, 70) if vx > 0 else rng.uniform(186, 226)
                    base = dict(g=g, e=e, g_idx=gi, e_idx=ei, x0=x0, y0=rng.uniform(60, 120),
                                vx=vx, vy0=rng.uniform(-2, 1), bg=int(rng.integers(2)),
                                color=int(rng.integers(3)), launch=k)
                    out.append(dict(base, reversed=0))
                    out.append(dict(base, reversed=1))
        return out

    def trajectory(self, it, sub=20):
        x, y, vx, vy = it['x0'], it['y0'], it['vx'], it['vy0']
        g, e, r, dt = it['g'], it['e'], self.R, 1.0 / sub
        pos, bounces = [], 0
        for t in range(T):
            pos.append((x, y))
            for _ in range(sub):
                vy += g * dt
                x += vx * dt
                y += vy * dt
                if y + r > self.FLOOR and vy > 0:
                    y = self.FLOOR - r
                    vy = -e * vy
                    bounces += 1
                if (x < r and vx < 0) or (x > S - r and vx > 0):
                    vx = -vx
        return np.array(pos), bounces

    def _render(self, it):
        bg = background(self.BGS[it['bg']])
        bg[int(self.FLOOR):] = np.array([0.42, 0.36, 0.30], np.float32)
        pos, _ = self.trajectory(it)
        frames = []
        for x, y in pos:
            f = bg.copy()
            draw_ball(f, x, y, self.R, COLORS[self.COLS[it['color']]])
            frames.append(f)
        v = _to_uint8(frames)
        return v[::-1].copy() if it['reversed'] else v


WORLDS = {w.name: w for w in (Direction, Torus, Gravity, TorusDense, DirectionDense, Torus24, TorusSwap, TorusRot)}


def contact_sheet(world, indices, path, every=3):
    """Save a PNG grid: one row per clip, every `every`-th frame."""
    from PIL import Image
    rows = []
    for i in indices:
        v = world.video(i)[::every]
        rows.append(np.concatenate(list(v), axis=1))
    Image.fromarray(np.concatenate(rows, axis=0)).save(path)


if __name__ == '__main__':
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else '.'
    for cls in (Direction, Torus, Gravity):
        w = cls()
        print(w.name, len(w), 'clips', w.video(0).shape)
    d, tr, g = Direction(), Torus(), Gravity()
    contact_sheet(d, [0, 6 * 18 + 7, 12 * 18 + 14], f'{out}/direction.png')
    contact_sheet(tr, [0, 4 * 16 + 12, 9 * 16 + 3], f'{out}/torus.png')
    contact_sheet(g, [0, 1, 4 * 72 + 2 * 24 + 6], f'{out}/gravity.png')
