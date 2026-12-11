"""Animated GIFs of the dense views: several streams side by side, morphing through depth.

Same data and drawing rules as docs/dense_viewer.html: real activations, linear PCA 1-2-3,
layers only rotated/rescaled onto each other, smooth interpolation between kept layers.

python -m hg.gifs --data results/dense_view.json --out docs/figures
"""
import argparse, base64, colorsys, os
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont

NAMES = {'vjepa_enc': 'V-JEPA 2', 'cos_vis': 'Cosmos vision tower', 'cos_llm_video': 'Cosmos reasoner (describes)',
         'cos_gen_obs': 'Cosmos generator: given frames', 'cos_gen_imag': 'Cosmos generator: imagined frames'}
BG = (11, 13, 18)


def dec(s, scale, shape):
    return (np.frombuffer(base64.b64decode(s), '<i2').astype(np.float32) * scale).reshape(shape)


def colours(params, n):
    out = np.zeros((n, 3))
    for i in range(n):
        if 'theta1' in params:
            a, b = params['theta1'][i] / params['steps'], params['theta2'][i] / params['steps']
            l = (38 + 24 * (0.5 + 0.5 * np.cos(2 * np.pi * b))) / 100
            out[i] = colorsys.hls_to_rgb(a, l, 0.78)
        else:
            out[i] = colorsys.hls_to_rgb(params['theta'][i] / 360, 0.58, 0.8)
    return (out * 255).astype(int)


def edges(params, n):
    e = []
    if 'theta1' in params:
        N = params['steps']
        idx = {params['theta1'][i] * N + params['theta2'][i]: i for i in range(n)}
        for i in range(n):
            a, b = params['theta1'][i], params['theta2'][i]
            e += [(i, idx[((a + 1) % N) * N + b]), (i, idx[a * N + (b + 1) % N])]
    else:
        idx = {params['theta'][i]: i for i in range(n)}
        e = [(i, idx[(params['theta'][i] + 1) % 360]) for i in range(n)]
    return np.array(e)


def at_depth(P, pos):
    L = len(P)
    x = pos * (L - 1)
    a = int(np.floor(x)); b = min(L - 1, a + 1); t = x - a; t = t * t * (3 - 2 * t)
    X = P[a] * (1 - t) + P[b] * t
    X = X - X.mean(0)
    return X / (np.sqrt((X ** 2).sum(1).mean()) + 1e-9), int(round(x))


def render(world, streams, out, size=260, frames=110, hold=10, title=''):
    n, params = world['n'], world['params']
    col, E = colours(params, n), edges(params, n)
    dim = (col * 0.35 + np.array(BG) * 0.65).astype(int)
    P = {}
    for s in streams:
        S = world['streams'][s]
        P[s] = dec(S['pca'], S['pca_scale'], (len(S['layers']), n, 4))[..., :3]
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 14); small = ImageFont.truetype('DejaVuSans.ttf', 12)
    except OSError:
        try:
            font = ImageFont.truetype('arial.ttf', 14); small = ImageFont.truetype('arial.ttf', 12)
        except OSError:
            font = small = ImageFont.load_default()
    W, H = size * len(streams), size + 70
    imgs = []
    pts_r = 1.6 if 'theta1' in params else 2.6
    seq = [0.0] * hold + list(np.linspace(0, 1, frames)) + [1.0] * hold
    for fi, pos in enumerate(seq):
        im = Image.new('RGB', (W, H), BG)
        d = ImageDraw.Draw(im)
        yaw = 0.6 + 2 * np.pi * fi / len(seq) * 0.5
        pitch = 0.35
        cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
        for k, s in enumerate(streams):
            X, li = at_depth(P[s], pos)
            x1 = cy * X[:, 0] + sy * X[:, 2]; z1 = -sy * X[:, 0] + cy * X[:, 2]
            y2 = cp * X[:, 1] - sp * z1; z2 = sp * X[:, 1] + cp * z1
            p = 3.2 / (3.2 + 0.6 * z2)
            f = size * 0.24
            sx = k * size + size / 2 + x1 * f * p
            syy = 34 + size / 2 - y2 * f * p
            for i, j in E:
                d.line([(sx[i], syy[i]), (sx[j], syy[j])], fill=tuple(dim[i]), width=1)
            for i in np.argsort(-z2):
                r = pts_r * p[i]
                sh = int(np.clip(-z2[i] * 22, -35, 35))
                c = tuple(int(v) for v in np.clip(col[i] + sh, 0, 255))
                d.ellipse([sx[i] - r, syy[i] - r, sx[i] + r, syy[i] + r], fill=c)
            layer = world['streams'][s]['layers'][li]
            d.text((k * size + 10, 8), NAMES[s], fill=(230, 233, 240), font=font)
            d.text((k * size + 10, H - 42), f'layer {layer}', fill=(150, 158, 175), font=small)
            if k:
                d.line([(k * size, 0), (k * size, H)], fill=(38, 43, 56), width=1)
        d.line([(0, H - 24), (W, H - 24)], fill=(38, 43, 56), width=1)
        d.text((10, H - 19), title, fill=(120, 128, 145), font=small)
        imgs.append(im.quantize(colors=96, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=60, loop=0, optimize=True)
    print('wrote', out, round(os.path.getsize(out) / 1e6, 1), 'MB')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='results/dense_view.json')
    ap.add_argument('--out', default='docs/figures')
    ap.add_argument('--size', type=int, default=260)
    a = ap.parse_args()
    D = json.load(open(a.data))
    all5 = ['vjepa_enc', 'cos_vis', 'cos_llm_video', 'cos_gen_obs', 'cos_gen_imag']
    render(D['torus_dense'], all5, f'{a.out}/dense_two_balls.gif', a.size,
           title='2,304 two-ball clips · real activations · PCA 1-2-3 · input to output')
    render(D['direction_dense'], all5, f'{a.out}/dense_one_ball.gif', a.size,
           title='360 directions · real activations · PCA 1-2-3 · input to output')


if __name__ == '__main__':
    main()
