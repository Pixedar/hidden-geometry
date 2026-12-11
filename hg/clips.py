"""E02 clips: short real videos of unrelated physical and collective events.

    python -m hg.clips --out /workspace/clips

Both sources are downloaded from Hugging Face.

  WISA-80K (qihoo360, Apache-2.0), in its preprocessed WebDataset copy
  `csusupergear/WISA-80K-wan480p-16fps-81f` (Apache-2.0; 832x480, 16 fps, 81 frames per clip).
  Its 11 phenomenon labels are the scene families: melting, solidification, combustion, explosion,
  gas motion, liquid motion, deformation, collision, elastic motion, rigid body motion, reflection.
  12 clips per label are drawn at random from a fixed random set of 40 shards, skipping clips with
  overlaid text, almost no motion, near-duplicate captions or a hard cut.

  Mixkit stock footage (Mixkit free licence; mirror `FastVideo/Mixkit-Src`): crowds, traffic and
  clouds, 10 hand-picked clips each, for collective motion and weather, which WISA lacks.

Each clip gives two centred views of the same moment:
  fast   33 frames over 4 s (8 fps)
  dense  33 frames over 2 s (16 fps)
Frames are centre-cropped to a square and resized to 448 px: uint8 arrays (33, 448, 448, 3).
Also written: clips.json (every clip's family, source, caption and licence), small.npz (32 px
frames, the appearance baseline) and a contact sheet.
"""
import argparse
import io
import json
import os
import random
import re
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

T, SIZE = 33, 448
VIEWS = {'fast': 4.0, 'dense': 2.0}
WISA = 'csusupergear/WISA-80K-wan480p-16fps-81f'
MIXKIT = 'FastVideo/Mixkit-Src'
PER_LABEL, N_SHARDS = 12, 40
MIX = {
    'crowd': ['people-walking-along-the-street-in-fast-motion', 'crowds-of-people-cross-a-street-junction',
              'street-with-people-walking-at-dusk', 'paris-pedestrian-path', 'pedestrian-walk-in-tokyo',
              'people-walking-in-front-of-a-building', 'a-tourist-beach-with-crowds-of-people',
              'pedestrians-along-a-shopping-strip', 'people-walking-in-the-street-in-japan',
              'public-square-with-pedestrians-tourist-public-plaza'],
    'traffic': ['city-busy-traffic-intersection-time-lapse', 'city-traffic-timelapse',
                'time-lapse-of-a-city-mountains-and-traffic', 'street-corner-with-traffic', 'traffic-on-a-freeway',
                'city-traffic-going-around-a-roundabout-from-above', 'highway-traffic-seen-through-drone',
                'night-city-traffic-seen-from-above', 'one-way-traffic-in-the-city',
                'traffic-jam-on-a-highway-in-a-pine-forest'],
    'clouds': ['mesmerizing-timelapse-of-clouds-moving-avobe-the-forest-canopy', 'moonlit-clouds-in-motion-time-lapse',
               'time-lapse-video-of-a-cloudy-sky', 'sky-view-with-sun-and-clouds-in-a-timelapse',
               'blue-sky-with-moving-clouds', 'close-up-of-white-clouds-moving-in-the-sky', 'clouds-before-a-storm',
               'clouds-flying-in-a-blue-sky', 'clouds-in-the-sky-flowing-with-the-wind',
               'blue-sky-with-clouds-moving-with-the-wind'],
}


def square(img):
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return np.asarray(img.resize((SIZE, SIZE), Image.BICUBIC))


def decode_views(data):
    """Both views, centred in the video: nearest decoded frame to every target time."""
    import av
    with av.open(io.BytesIO(data)) as c:
        st = c.streams.video[0]
        st.thread_type = 'AUTO'
        dur = float(st.duration * st.time_base) if st.duration else float(c.duration / 1e6)
        mid = dur / 2
        targets = {v: np.linspace(mid - w / 2, mid + w / 2, T) for v, w in VIEWS.items()}
        best = {v: [np.inf] * T for v in VIEWS}
        out = {v: [None] * T for v in VIEWS}
        for fr in c.decode(st):
            if fr.pts is None:
                continue
            t = float(fr.pts * st.time_base)
            if t < mid - 2.6:
                continue
            if t > mid + 2.6:
                break
            img = None
            for v in VIEWS:
                for i, tg in enumerate(targets[v]):
                    if abs(t - tg) < best[v][i]:
                        img = img if img is not None else square(fr.to_image())
                        best[v][i], out[v][i] = abs(t - tg), img
    if dur < 4.2 or any(o is None for v in VIEWS for o in out[v]) or max(max(b) for b in best.values()) > 0.2:
        return None
    return {v: np.stack(out[v]) for v in VIEWS}


def has_cut(v):
    """Hard cut: correlation between consecutive standardised frames collapses."""
    g = v[:, ::8, ::8].astype(np.float32).mean(-1).reshape(len(v), -1)
    g = (g - g.mean(1, keepdims=True)) / (g.std(1, keepdims=True) + 1e-3)
    c = (g[1:] * g[:-1]).mean(1)
    return bool((c < 0.35).any() and np.median(c) > 0.6)


def wisa_candidates(workdir):
    """Every sample of a fixed random set of shards, with its metadata."""
    from huggingface_hub import hf_hub_download
    shards = sorted(random.Random(0).sample([f'{i:06d}.tar' for i in range(276)], N_SHARDS))
    with ThreadPoolExecutor(8) as ex:
        paths = list(ex.map(lambda s: hf_hub_download(WISA, s, repo_type='dataset', local_dir=workdir), shards))
    samples = []
    for shard, p in zip(shards, paths):
        with tarfile.open(p) as tf:
            group = {}
            for m in tf.getmembers():
                key, ext = m.name.rsplit('.', 1)
                group.setdefault(key, {})[ext] = m
            for key, g in group.items():
                if not {'mp4', 'json'} <= set(g):
                    continue
                meta = json.load(tf.extractfile(g['json']))
                cap = tf.extractfile(g['txt']).read().decode('utf-8', 'replace') if 'txt' in g else ''
                samples.append(dict(shard=shard, key=key, path=p, label=meta.get('label'), caption=cap,
                                    motion=meta.get('motion_score'), quality=meta.get('visual_quality_score'),
                                    text=meta.get('text_bbox_ratio', 0.0)))
    return samples


def read_member(path, key):
    with tarfile.open(path) as tf:
        return tf.extractfile(tf.getmember(f'{key}.mp4')).read()


def words(s):
    return set(re.findall(r'[a-z]+', s.lower())) - {'the', 'a', 'of', 'and', 'in', 'video', 'is', 'on', 'with', 'an'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='/workspace/clips')
    p.add_argument('--work', default='/workspace/src')
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    clips = []

    def keep(data, item):
        views = decode_views(data)
        if views is None or has_cut(views['fast']):
            return False
        item['idx'] = len(clips)
        for v, x in views.items():
            np.save(f'{a.out}/{item["idx"]:03d}_{v}.npy', x)
        clips.append(item)
        return True

    # WISA-80K: 12 clips per label
    samples = wisa_candidates(a.work)
    print(f'{len(samples)} WISA samples in {N_SHARDS} shards, {time.time() - t0:.0f}s', flush=True)
    mot = np.array([s['motion'] or 0 for s in samples], float)
    print('motion score percentiles 10/50/90:', np.percentile(mot, [10, 50, 90]).round(2), flush=True)
    rng = random.Random(1)
    for label in sorted({s['label'] for s in samples}):
        pool = [s for s in samples if s['label'] == label and (s['text'] or 0) <= 0.01
                and 0.5 <= (s['motion'] or 0) <= 25 and (s['quality'] or 0) >= 4.0]
        rng.shuffle(pool)
        got, seen = 0, []
        for s in pool:
            w = words(s['caption'][:300])
            if any(len(w & o) / max(1, len(w | o)) > 0.45 for o in seen):
                continue
            item = dict(family=label, source='WISA-80K', licence='Apache-2.0', repo=WISA, shard=s['shard'],
                        key=s['key'], caption=s['caption'][:400], motion=s['motion'], quality=s['quality'])
            if keep(read_member(s['path'], s['key']), item):
                seen.append(w)
                got += 1
            if got == PER_LABEL:
                break
        print(f'{label:18s} {got} clips (pool {len(pool)})', flush=True)

    # Mixkit: hand-picked crowds, traffic, clouds
    from huggingface_hub import HfApi, hf_hub_download
    files = [f for f in HfApi().list_repo_files(MIXKIT, repo_type='dataset') if f.endswith('.mp4')]
    for fam, names in MIX.items():
        got = 0
        for n in names:
            f = next((x for x in files if re.sub(r'^mixkit-|-\d+_clip_\d+\.mp4$', '', x.split('/')[-1]) == n), None)
            if f is None:
                print('missing', n)
                continue
            path = hf_hub_download(MIXKIT, f, repo_type='dataset', local_dir=a.work)
            item = dict(family=fam, source='Mixkit', licence='Mixkit free licence', repo=MIXKIT, file=f,
                        caption=n.replace('-', ' '))
            got += keep(open(path, 'rb').read(), item)
        print(f'{fam:18s} {got} clips', flush=True)

    json.dump(clips, open(f'{a.out}/clips.json', 'w'), indent=0)
    print(f'{len(clips)} clips in {time.time() - t0:.0f}s', flush=True)
    small = {f'{c["idx"]:03d}_{v}': np.stack([np.asarray(Image.fromarray(x).resize((32, 32), Image.BOX))
                                              for x in np.load(f'{a.out}/{c["idx"]:03d}_{v}.npy')])
             for c in clips for v in VIEWS}
    np.savez_compressed(f'{a.out}/small.npz', **small)
    rows = [np.concatenate([np.asarray(Image.fromarray(np.load(f'{a.out}/{c["idx"]:03d}_fast.npy',
                                                               mmap_mode='r')[k]).resize((64, 64)))
                            for k in (0, 16, 32)], 1) for c in clips]
    while len(rows) % 9:
        rows.append(np.zeros_like(rows[0]))
    grid = np.concatenate([np.concatenate(rows[r:r + 9], 1) for r in range(0, len(rows), 9)], 0)
    Image.fromarray(grid).save(f'{a.out}/contact_sheet.jpg', quality=85)


if __name__ == '__main__':
    main()
