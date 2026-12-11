"""E02: record every clip's trajectory through each stream, one vector per time step.

    python -m hg.extract_e02 --model vjepa2|cosmos_reason|cosmos_gen|cosmos_imagine \
        --conds orig,rev,shuf,static,dense [--clips /workspace/clips] [--out /workspace/acts] [--limit N]

Inputs built from each clip (hg/clips.py, 33 frames at 448 px):
  orig     the clip: 33 frames over 4 s (8 fps)
  rev      the same frames in reverse order
  rev32    frames 31..0 then 32 (V-JEPA only: its tubelets pair the same frames as in orig, reversed)
  shuf     the same frames in a fixed random order (seeded by the clip index)
  static   the middle frame repeated 33 times: no change at all, so what remains is position alone
  dense    the dense view: 33 consecutive frames over the central 2 s (16 fps)
  recon    the clip passed through the generator's VAE (encode, decode): the reference for imag*
  imag1/2  the generator's own continuation: frames 0-16 given, 17-32 imagined from noise seed 1 or 2

Streams. Every vector is the mean over the spatial tokens of one time step; a subset of depths is kept.
  vjepa     V-JEPA 2 ViT-L encoder, 32 frames at 256 px -> 16 tubelets of 2 frames
  vis       Cosmos 3 vision tower (each frame encoded on its own), per frame; orig/dense/recon/imag only
  llm       Cosmos 3 reasoner (language tower) at the video tokens of each frame
  llm_last  reasoner at the position where it would answer "Describe what happens in this video."
  gen       Cosmos 3 generator (diffusion tower) with all 9 latent frames given clean, per latent frame
  imag      cosmos_imagine: generator states of all 9 latent frames while it imagines latent frames 5-8,
            at denoising steps 0, 10 and 19 of 20 (noise identical for every clip, per seed)

Output: one .npz per (model, condition, clip) under --out, so an interrupted run resumes where it stopped.
"""
import argparse
import os
import time

import numpy as np
import torch

COSMOS = 'nvidia/Cosmos3-Edge'
VJEPA = 'facebook/vjepa2-vitl-fpc64-256'
T = 33
FPS = {'dense': 16.0}
PROMPT = 'Describe what happens in this video.'
GEN_PROMPT = 'A real-world video.'
KEEP = {'vjepa': [0, 3, 6, 9, 12, 15, 18, 21, 24], 'vis': [0, 9, 18, 27],
        'llm': [0, 4, 8, 12, 16, 20, 24, 28], 'gen': [0, 4, 8, 12, 16, 20, 24, 28]}
IMAG_COND = (0, 1, 2, 3, 4)          # latent frames given while imagining: pixel frames 0-16
IMAG_STEPS, REC_STEPS = 20, (0, 10, 19)
SEEDS = (1, 2)


def perm(idx):
    return np.random.default_rng(1000 + idx).permutation(T)


def load(a, idx, cond):
    """The 33 frames (uint8, 448 px) of one clip under one condition, or None if it does not exist."""
    if cond == 'dense':
        f = f'{a.clips}/{idx:03d}_dense.npy'
        return np.load(f) if os.path.exists(f) else None
    if cond in ('recon', 'imag1', 'imag2'):
        f = f'{a.imag}/{idx:03d}_{cond}.npy'
        return np.load(f) if os.path.exists(f) else None
    v = np.load(f'{a.clips}/{idx:03d}_fast.npy')
    if cond == 'rev32':          # reversed so that V-JEPA's 2-frame tubelets pair the same frames as in orig
        return np.concatenate([v[:32][::-1], v[32:]])
    return {'orig': v, 'rev': v[::-1], 'shuf': v[perm(idx)], 'static': np.repeat(v[16:17], T, 0)}[cond].copy()


def save(path, **arrays):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp.npz'
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


# --------------------------------------------------------------------- V-JEPA 2
class VJepa:
    def __init__(self):
        from transformers import AutoModel
        self.m = AutoModel.from_pretrained(VJEPA, dtype=torch.bfloat16).cuda().eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device='cuda').view(1, 1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device='cuda').view(1, 1, 3, 1, 1)

    @torch.inference_mode()
    def __call__(self, v, cond):
        x = torch.from_numpy(v[:32]).cuda().permute(0, 3, 1, 2).float() / 255.0       # (32, 3, 448, 448)
        x = torch.nn.functional.interpolate(x, size=(256, 256), mode='bilinear', antialias=True)
        x = ((x[None] - self.mean) / self.std).to(torch.bfloat16)
        out = self.m(pixel_values_videos=x, skip_predictor=True, output_hidden_states=True)
        hs = [out.hidden_states[l][0].float().view(16, -1, out.hidden_states[l].shape[-1]).mean(1)
              for l in KEEP['vjepa']]
        return {'vjepa': torch.stack(hs).cpu().numpy()}                               # (9, 16, 1024)


# -------------------------------------------------------------- Cosmos reasoner
class CosmosReason:
    def __init__(self):
        from transformers import AutoProcessor, AutoModelForImageTextToText
        self.proc = AutoProcessor.from_pretrained(COSMOS)
        self.m = AutoModelForImageTextToText.from_pretrained(COSMOS, dtype=torch.bfloat16).cuda().eval()
        self.vis_out = []
        blocks = self._vision_blocks()
        keep = set(KEEP['vis'])
        if 0 in keep:
            blocks[0].register_forward_pre_hook(lambda mod, args: self.vis_out.append((0, args[0])))
        for i, b in enumerate(blocks):
            if i + 1 in keep:
                b.register_forward_hook(lambda mod, args, out, i=i: self.vis_out.append(
                    (i + 1, out[0] if isinstance(out, tuple) else out)))
        self.video_id = self.m.config.video_token_id
        msgs = [{'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': PROMPT}]}]
        try:
            self.text = self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                                      enable_thinking=False)
        except TypeError:
            self.text = self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        self.reported = False

    def _vision_blocks(self):
        for name, mod in self.m.named_modules():
            if isinstance(mod, torch.nn.ModuleList) and 'vision' in type(mod[0]).__name__.lower() \
                    and 'layer' in type(mod[0]).__name__.lower():
                return mod
        raise RuntimeError('vision blocks not found')

    @torch.inference_mode()
    def __call__(self, v, cond, caption=False):
        from transformers.video_utils import VideoMetadata
        self.vis_out.clear()
        fps = FPS.get(cond, 8.0)        # true frame times: the processor stamps every frame "<t seconds>"
        md = VideoMetadata(total_num_frames=len(v), fps=fps, frames_indices=list(range(len(v))),
                           duration=len(v) / fps, width=v.shape[2], height=v.shape[1])
        inp = self.proc(text=[self.text], videos=[v], video_metadata=[md], return_tensors='pt',
                        do_sample_frames=False).to('cuda')
        try:
            out = self.m(**inp, output_hidden_states=True, logits_to_keep=1)
        except TypeError:
            out = self.m(**inp, output_hidden_states=True)
        ids = inp['input_ids'][0]
        pos = torch.nonzero(ids == self.video_id).squeeze(1)
        runs = torch.tensor_split(pos, (torch.nonzero(torch.diff(pos) > 1).squeeze(1) + 1).cpu())
        if not self.reported:
            grid = inp.get('video_grid_thw')
            print('reasoner: grid', grid.tolist() if grid is not None else None, 'tokens', len(ids),
                  'video runs', len(runs), 'x', len(runs[0]), '| text:',
                  repr(self.proc.tokenizer.decode(ids[max(0, int(pos[0]) - 12):int(pos[0])])),
                  repr(self.proc.tokenizer.decode(ids[int(runs[1][0]) - 12:int(runs[1][0])])), flush=True)
            self.reported = True
        assert len(runs) == len(v), (len(runs), len(v))
        hs = out.hidden_states
        llm = torch.stack([torch.stack([hs[l][0, r].float().mean(0) for r in runs]) for l in KEEP['llm']])
        last = torch.stack([hs[l][0, -1].float() for l in KEEP['llm']])
        res = {'llm': llm.cpu().numpy(), 'llm_last': last.cpu().numpy()}
        if cond in ('orig', 'dense', 'recon', 'imag1', 'imag2'):
            vis = {}
            for l, x in self.vis_out:
                if l not in vis:                       # first pass only (generate re-runs nothing visual)
                    vis[l] = x.float().reshape(len(v), -1, x.shape[-1]).mean(1)
            res['vis'] = torch.stack([vis[l] for l in KEEP['vis']]).cpu().numpy()
        if caption:
            g = self.m.generate(**inp, max_new_tokens=40, do_sample=False)
            res['caption'] = np.array(self.proc.tokenizer.decode(g[0, len(ids):], skip_special_tokens=True))
        return res


# ------------------------------------------------------------- Cosmos generator
class _Stop(Exception):
    pass


class CosmosGen:
    """Generator tower. Observe: all latent frames clean, stop after the first transformer pass.
    Imagine: latent frames 0-4 given, 5-8 denoised from noise; states recorded at REC_STEPS."""

    def __init__(self):
        from diffusers import Cosmos3OmniPipeline
        self.pipe = Cosmos3OmniPipeline.from_pretrained(COSMOS, torch_dtype=torch.bfloat16,
                                                        enable_safety_checker=False)
        self.pipe.to('cuda')
        self.pipe.set_progress_bar_config(disable=True)
        tr = self.pipe.transformer
        self.kw, self.rec, self.step, self.stop_first = {}, {}, -1, True
        keep = set(KEEP['gen'])
        tr.register_forward_pre_hook(self._pre, with_kwargs=True)
        if 0 in keep:
            tr.layers[0].register_forward_pre_hook(lambda mod, args: self._grab(0, args[1]))
        for i, layer in enumerate(tr.layers):
            if i + 1 in keep:
                layer.register_forward_hook(lambda mod, args, out, i=i: self._grab(i + 1, out[1]))
        tr.register_forward_hook(self._post)
        self.reported = False

    def _pre(self, mod, args, kwargs):
        self.kw.update(kwargs)
        self.step += 1

    def _post(self, *a):
        if self.stop_first:
            raise _Stop

    def _grab(self, l, gen_seq):
        if not self.stop_first and self.step not in REC_STEPS:
            return
        kw = self.kw
        idx = kw['vision_sequence_indexes'] - kw['und_len']
        t, h, w = kw['vision_token_shapes'][0]
        self.rec[(self.step, l)] = gen_seq[idx].float().view(t, h * w, -1).mean(1)     # (t, D)

    def _run(self, frames, cond_idx, fps, seed, output_type, num_frames):
        from PIL import Image
        self.kw, self.rec, self.step = {}, {}, -1
        return self.pipe(prompt=GEN_PROMPT, video=[Image.fromarray(f) for f in frames],
                         condition_frame_indexes_vision=cond_idx, num_frames=num_frames, height=448, width=448,
                         fps=fps, num_inference_steps=IMAG_STEPS, guidance_scale=1.0, output_type=output_type,
                         generator=torch.Generator('cuda').manual_seed(seed),
                         add_resolution_template=False, add_duration_template=False, enable_safety_check=False)

    @torch.inference_mode()
    def observe(self, v, cond):
        self.stop_first = True
        fps = FPS.get(cond, 8.0)
        try:
            self._run(v, tuple(range(9)), fps, 0, 'latent', T)
        except _Stop:
            pass
        except Exception as e:               # no noisy frame at all is not supported: add one noisy latent frame
            if not getattr(self, 'pad', False):
                print('observe with all frames clean failed, padding one noisy latent frame:', repr(e)[:200])
            self.pad = True
            try:
                self._run(np.concatenate([v, np.repeat(v[-1:], 4, 0)]), tuple(range(9)), fps, 0, 'latent', T + 4)
            except _Stop:
                pass
        if not self.reported:
            kw = self.kw
            print('generator: tokens', kw['vision_token_shapes'], 'noisy', kw['vision_noisy_frame_indexes'],
                  'und_len', kw['und_len'], flush=True)
            self.reported = True
        g = torch.stack([self.rec[(0, l)][:9] for l in KEEP['gen']])
        return {'gen': g.cpu().numpy()}

    @torch.inference_mode()
    def imagine(self, v, seed):
        self.stop_first = False
        t0 = time.time()
        out = self._run(v, IMAG_COND, 8.0, seed, 'np', T).video
        x = np.asarray(out)
        while x.ndim > 4:
            x = x[0]
        if x.shape[-1] != 3:
            x = np.moveaxis(x, 0 if x.shape[0] == 3 else 1, -1)
        x = (np.clip(x, 0, 1) * 255).round().astype(np.uint8)
        st = np.stack([torch.stack([self.rec[(s, l)] for l in KEEP['gen']]).cpu().numpy() for s in REC_STEPS])
        if not self.reported:
            print('imagine: video', x.shape, 'states', st.shape, f'{time.time() - t0:.1f}s', flush=True)
            self.reported = True
        return x, st                                     # (33, 448, 448, 3), (steps, layers, 9, D)

    @torch.inference_mode()
    def recon(self, v):
        pipe = self.pipe
        x = pipe.video_processor.preprocess_video([__import__('PIL.Image').Image.fromarray(f) for f in v],
                                                  height=448, width=448).to('cuda', torch.bfloat16)
        z = pipe.vae.encode(x).latent_dist.mode()
        y = pipe.vae.decode(z).sample
        y = pipe.video_processor.postprocess_video(y, output_type='np')[0]
        return (np.clip(np.asarray(y), 0, 1) * 255).round().astype(np.uint8)


# ---------------------------------------------------------------------- pack
def pack(a, idxs):
    """One float16 array per (stream, condition), clips in clips.json order (NaN where missing),
    the reasoner's captions, and a sheet of real versus imagined frames."""
    import glob
    import json
    from PIL import Image
    out = f'{a.out}/../pack'
    os.makedirs(out, exist_ok=True)
    pos = {i: n for n, i in enumerate(idxs)}
    groups = {}
    for f in glob.glob(f'{a.out}/*/*/*.npz'):
        model, cond, name = f.split('/')[-3:]
        groups.setdefault((model, cond), []).append((int(name[:3]), f))
    captions = {}
    for (model, cond), files in sorted(groups.items()):
        arrays = {}
        for i, f in files:
            d = np.load(f)
            for k in d.files:
                if k == 'caption':
                    captions[i] = str(d[k])
                    continue
                if k not in arrays:
                    arrays[k] = np.full((len(idxs),) + d[k].shape, np.nan, np.float16)
                arrays[k][pos[i]] = d[k]
        for k, x in arrays.items():
            np.save(f'{out}/{k}__{cond}.npy', x)
            print('packed', k, cond, x.shape, int(np.isfinite(x.reshape(len(x), -1)[:, 0]).sum()), 'clips')
    json.dump(captions, open(f'{out}/captions.json', 'w'), indent=0)
    clips = json.load(open(f'{a.clips}/clips.json'))
    rows, seen = [], set()
    for c in clips:
        if c['family'] in seen or not os.path.exists(f'{a.imag}/{c["idx"]:03d}_imag2.npy'):
            continue
        seen.add(c['family'])
        for src in (f'{a.clips}/{c["idx"]:03d}_fast.npy', f'{a.imag}/{c["idx"]:03d}_imag1.npy',
                    f'{a.imag}/{c["idx"]:03d}_imag2.npy'):
            v = np.load(src, mmap_mode='r')
            rows.append(np.concatenate([np.asarray(Image.fromarray(v[k]).resize((96, 96))) for k in
                                        (0, 16, 20, 24, 28, 32)], 1))
    if rows:
        Image.fromarray(np.concatenate(rows, 0)).save(f'{out}/imagined_sheet.jpg', quality=85)
    import shutil
    for f in ('clips.json', 'small.npz', 'contact_sheet.jpg'):
        shutil.copy(f'{a.clips}/{f}', f'{out}/{f}')


# ---------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True,
                   choices=['vjepa2', 'cosmos_reason', 'cosmos_gen', 'cosmos_imagine', 'pack'])
    p.add_argument('--conds', default='orig,rev,shuf,static,dense')
    p.add_argument('--clips', default='/workspace/clips')
    p.add_argument('--imag', default='/workspace/imag')
    p.add_argument('--out', default='/workspace/acts')
    p.add_argument('--limit', type=int, default=0)
    a = p.parse_args()
    import json
    idxs = sorted(it['idx'] for it in json.load(open(f'{a.clips}/clips.json')))
    if a.limit:
        idxs = idxs[:a.limit]
    t0 = time.time()
    if a.model == 'pack':
        return pack(a, idxs)
    if a.model == 'cosmos_imagine':
        g = CosmosGen()
        os.makedirs(a.imag, exist_ok=True)
        for n, i in enumerate(idxs):
            v = None
            if not os.path.exists(f'{a.imag}/{i:03d}_recon.npy'):
                v = load(a, i, 'orig')
                np.save(f'{a.imag}/{i:03d}_recon.npy', g.recon(v))
            for s in SEEDS:
                path = f'{a.out}/imag/s{s}/{i:03d}.npz'
                if os.path.exists(path):
                    continue
                v = load(a, i, 'orig') if v is None else v
                x, st = g.imagine(v, s)
                np.save(f'{a.imag}/{i:03d}_imag{s}.npy', x)
                save(path, imag=st.astype(np.float16))
            if n % 10 == 0:
                print(f'imagine {n + 1}/{len(idxs)} {time.time() - t0:.0f}s', flush=True)
        return
    model = {'vjepa2': VJepa, 'cosmos_reason': CosmosReason, 'cosmos_gen': CosmosGen}[a.model]()
    for cond in a.conds.split(','):
        done = 0
        for i in idxs:
            path = f'{a.out}/{a.model}/{cond}/{i:03d}.npz'
            if os.path.exists(path):
                continue
            v = load(a, i, cond)
            if v is None:
                continue
            if a.model == 'cosmos_gen':
                res = model.observe(v, cond)
            elif a.model == 'cosmos_reason':
                res = model(v, cond, caption=(cond == 'orig'))
            else:
                res = model(v, cond)
            save(path, **{k: (x.astype(np.float16) if x.dtype.kind == 'f' else x) for k, x in res.items()})
            done += 1
            if done == 1 or done % 25 == 0:
                print(f'{a.model} {cond} {done} clips {time.time() - t0:.0f}s', flush=True)
        print(f'{a.model} {cond} finished: {done} new clips, {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
