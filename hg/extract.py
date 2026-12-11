"""Record layer-by-layer activity of world models watching the procedural worlds.

    python -m hg.extract --model vjepa2|cosmos_reason|cosmos_gen --out acts [--limit N]

Every stream is mean-pooled over the tokens it names, giving one vector per
clip per layer (index 0 = input to the first block). Output: one .npz per
(model, world) holding float16 arrays of shape (N, layers, width).

  vjepa2         V-JEPA 2 ViT-L encoder, 16 frames at 256 px: `enc`.
  cosmos_reason  Cosmos 3 Edge reasoner: SigLIP vision tower (`vis`), the language
                 tower at the video tokens (`llm_video`) and at the position
                 where it would begin its answer (`llm_last`), plus the
                 next-token log-probabilities of a few answer words read through
                 the model's own unembedding at every layer (`lens`).
  cosmos_gen     Cosmos 3 Edge generator tower in video-to-video mode: the first
                 9 frames are given clean, the last 8 are pure noise to be
                 predicted. `obs` pools the tokens of the given frames, `imag`
                 the tokens of the frames the model has to invent, at the first
                 denoising step (identical noise for every clip).
"""
import argparse
import os
import time

import numpy as np
import torch

from hg.stimuli import WORLDS

COSMOS = 'nvidia/Cosmos3-Edge'
VJEPA = 'facebook/vjepa2-vitl-fpc64-256'

# Questions for the reasoner and the answer words whose probabilities are read.
QUESTIONS = {
    'direction': ('Which way is the ball moving? Answer with one word: up, down, left or right.',
                  ['up', 'down', 'left', 'right']),
    'torus': ('Which way is the red ball moving? Answer with one word: up, down, left or right.',
              ['up', 'down', 'left', 'right']),
    'gravity': ('Is this video playing forward or in reverse? Answer with one word: forward or reverse.',
                ['forward', 'reverse']),
}
GEN_PROMPT = 'A simple animation of a colored ball moving over a plain background.'


def save(path, **arrays):
    tmp = path + '.tmp.npz'
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


# --------------------------------------------------------------------- V-JEPA 2
class VJepa:
    name = 'vjepa2'

    def __init__(self):
        from transformers import AutoModel
        self.m = AutoModel.from_pretrained(VJEPA, dtype=torch.bfloat16).cuda().eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device='cuda').view(1, 1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device='cuda').view(1, 1, 3, 1, 1)

    @torch.inference_mode()
    def __call__(self, videos, world):
        x = torch.from_numpy(np.stack([v[:16] for v in videos])).cuda()
        x = x.permute(0, 1, 4, 2, 3).float() / 255.0
        x = ((x - self.mean) / self.std).to(torch.bfloat16)
        out = self.m(pixel_values_videos=x, skip_predictor=True, output_hidden_states=True)
        hs = torch.stack([h.float().mean(1) for h in out.hidden_states], 1)
        return {'enc': hs.cpu().numpy()}


# -------------------------------------------------------------- Cosmos reasoner
class CosmosReason:
    name = 'cosmos_reason'

    def __init__(self):
        from transformers import AutoProcessor, AutoModelForImageTextToText
        self.proc = AutoProcessor.from_pretrained(COSMOS)
        self.m = AutoModelForImageTextToText.from_pretrained(COSMOS, dtype=torch.bfloat16).cuda().eval()
        self.vis_out = []
        blocks = self._vision_blocks()
        blocks[0].register_forward_pre_hook(lambda mod, args: self.vis_out.append(args[0].float().mean(0)))
        for b in blocks:
            b.register_forward_hook(lambda mod, args, out: self.vis_out.append(
                (out[0] if isinstance(out, tuple) else out).float().mean(0)))
        self.video_id = self.m.config.video_token_id
        self.norm, self.head = self._final_norm(), self.m.get_output_embeddings()
        self.word_ids = {}

    def _vision_blocks(self):
        for name, mod in self.m.named_modules():
            if isinstance(mod, torch.nn.ModuleList) and 'vision' in type(mod[0]).__name__.lower() \
                    and 'layer' in type(mod[0]).__name__.lower():
                return mod
        raise RuntimeError('vision blocks not found')

    def _final_norm(self):
        lm = self.m.model.language_model if hasattr(self.m.model, 'language_model') else self.m.model
        return lm.norm

    def _ids(self, words):
        key = tuple(words)
        if key not in self.word_ids:
            tok = self.proc.tokenizer
            ids = []
            for w in words:   # first token of the word as it would begin an answer
                a, b = tok.encode(w, add_special_tokens=False), tok.encode(' ' + w, add_special_tokens=False)
                ids.append((a[0], b[0]))
            self.word_ids[key] = ids
            print('answer tokens', [(w, tok.convert_ids_to_tokens(list(p))) for w, p in zip(words, ids)])
        return self.word_ids[key]

    def prompt(self, question):
        msgs = [{'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': question}]}]
        try:
            return self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                                 enable_thinking=False)
        except TypeError:
            return self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)

    @torch.inference_mode()
    def __call__(self, videos, world):
        question, words = QUESTIONS[world.split('_')[0].rstrip('0123456789')]
        text = self.prompt(question)
        ids = self._ids(words)
        rows = {k: [] for k in ('vis', 'llm_video', 'llm_last', 'lens')}
        for v in videos:
            self.vis_out.clear()
            inp = self.proc(text=[text], videos=[v], return_tensors='pt', do_sample_frames=False,
                            fps=8.0).to('cuda')
            out = self.m(**inp, output_hidden_states=True)
            is_vid = (inp['input_ids'][0] == self.video_id)
            hs = out.hidden_states
            rows['vis'].append(torch.stack(self.vis_out).cpu())
            rows['llm_video'].append(torch.stack([h[0, is_vid].float().mean(0) for h in hs]).cpu())
            last = torch.stack([h[0, -1] for h in hs])                       # (layers, width)
            rows['llm_last'].append(last.float().cpu())
            logp = torch.log_softmax(self.head(self.norm(last)).float(), -1)  # logit lens, every layer
            lens = torch.stack([torch.logsumexp(logp[:, list(p)], -1) for p in ids], -1)
            rows['lens'].append(lens.cpu())
        return {k: torch.stack(v).numpy() for k, v in rows.items()}


# ------------------------------------------------------------- Cosmos generator
class _Stop(Exception):
    pass


class CosmosGen:
    name = 'cosmos_gen'
    COND = (0, 1, 2)       # latent frames given clean: pixel frames 0-8 of 17
    SIZE = 448

    def __init__(self):
        from diffusers import Cosmos3OmniPipeline
        self.pipe = Cosmos3OmniPipeline.from_pretrained(COSMOS, torch_dtype=torch.bfloat16,
                                                        enable_safety_checker=False)
        self.pipe.to('cuda')
        self.pipe.set_progress_bar_config(disable=True)
        tr = self.pipe.transformer
        self.kw, self.layers = {}, []
        tr.register_forward_pre_hook(lambda mod, args, kwargs: self.kw.update(kwargs), with_kwargs=True)
        tr.layers[0].register_forward_pre_hook(lambda mod, args: self._grab(args[1]))
        for layer in tr.layers:
            layer.register_forward_hook(lambda mod, args, out: self._grab(out[1]))
        tr.register_forward_hook(self._stop)

    def _grab(self, gen_seq):
        kw = self.kw
        idx = kw['vision_sequence_indexes'] - kw['und_len']
        t, h, w = kw['vision_token_shapes'][0]
        tok = gen_seq[idx].float().view(t, h * w, -1)
        noisy = torch.zeros(t, dtype=torch.bool, device=tok.device)
        noisy[kw['vision_noisy_frame_indexes'][0]] = True
        self.layers.append((tok[~noisy].mean((0, 1)), tok[noisy].mean((0, 1))))

    def _stop(self, *a):
        raise _Stop

    @torch.inference_mode()
    def __call__(self, videos, world):
        from PIL import Image
        obs, imag = [], []
        for v in videos:
            self.layers, self.kw = [], {}
            frames = [Image.fromarray(f) for f in v]
            try:
                self.pipe(prompt=GEN_PROMPT, video=frames, condition_frame_indexes_vision=self.COND,
                          num_frames=len(frames), height=self.SIZE, width=self.SIZE, fps=24.0,
                          num_inference_steps=20, guidance_scale=1.0, output_type='latent',
                          generator=torch.Generator('cuda').manual_seed(int(os.environ.get('HG_SEED', '0'))),
                          add_resolution_template=False, add_duration_template=False,
                          enable_safety_check=False)
            except _Stop:
                pass
            if not hasattr(self, 'reported'):
                kw = self.kw
                print('generator: tokens', kw['vision_token_shapes'], 'noisy', kw['vision_noisy_frame_indexes'],
                      'und_len', kw['und_len'], 't', kw['vision_timesteps'].unique().tolist()[:6])
                self.reported = True
            obs.append(torch.stack([a for a, _ in self.layers]).cpu())
            imag.append(torch.stack([b for _, b in self.layers]).cpu())
        return {'obs': torch.stack(obs).numpy(), 'imag': torch.stack(imag).numpy()}


MODELS = {'vjepa2': VJepa, 'cosmos_reason': CosmosReason, 'cosmos_gen': CosmosGen}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True, choices=list(MODELS))
    p.add_argument('--out', default='acts')
    p.add_argument('--worlds', default='direction,torus,gravity')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--batch', type=int, default=8)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    model = MODELS[a.model]()
    for wname in a.worlds.split(','):
        world = WORLDS[wname]()
        n = min(len(world), a.limit) if a.limit else len(world)
        path = f'{a.out}/{a.model}__{wname}.npz'
        if os.path.exists(path) and not a.limit:
            print('exists', path)
            continue
        t0, chunks = time.time(), []
        for s in range(0, n, a.batch):
            vids = [world.video(i) for i in range(s, min(n, s + a.batch))]
            chunks.append(model(vids, wname))
            if s == 0 or (s // a.batch) % 10 == 0:
                print(f'{a.model} {wname} {min(n, s + a.batch)}/{n} {time.time() - t0:.0f}s', flush=True)
        arrays = {k: np.concatenate([c[k] for c in chunks]).astype(np.float16 if k != 'lens' else np.float32)
                  for k in chunks[0]}
        save(path, **arrays)
        print('saved', path, {k: v.shape for k, v in arrays.items()}, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
