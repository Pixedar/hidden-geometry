# Hidden Geometry

**What shape does the world take inside a world model?**

A generalist world model is forced to reconcile many manifestations of the same reality. It has to see a scene, describe it, simulate how it continues, and keep it consistent across viewpoints and moments. Each manifestation alone could be represented in its own way. Requiring them to agree might make something more unified crystallize inside the model: an abstract geometric object from which all of them can be derived, and whose shape may be stranger than the 3-D world it renders.

This project tries to measure that object. What is its shape and dimensionality? How does it change with depth? Is it organised by appearance, meaning or dynamics? And where do different ways of knowing the same reality converge on one structure: seeing and describing, describing and simulating, one model and a completely different one? Is that structure discovered or invented? The [Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987) predicts convergence across independently trained models. The question here is what the converged structure looks like, especially inside a single model that unites several ways of knowing.

The target is **Cosmos 3 Edge**, NVIDIA's 4B omnimodal world model (July 2026). It is a Mixture-of-Transformers in which a language *reasoner* and a diffusion *generator* share attention, so one model both describes and simulates the world. **V-JEPA 2**, Meta's self-supervised video predictor, serves as a second, independent mind. We could not find a published analysis of the internal geometry of Cosmos 3.

**E01 (10 December 2026) is a calibrated first look.** Before asking what an unknown structure looks like, the instruments need checking on worlds whose hidden structure is known exactly. A direction of motion is a circle. Two independent motions form a torus. Gravity and the arrow of time are visible in no single frame. Those worlds are deliberately simple, the way a neuroscientist uses moving bars or a rat in an empty box, so that a loop, a torus or an invariance can be recognised when the model builds one. E01 asks what shapes appear, where along the depth of each tower, whether the describing and simulating towers agree, and what the model can say about what it holds. The open-ended version, the latent world of real scenes across vision, language, sound and viewpoints, is E02 (see the end).

<img src="docs/figures/direction_loops.png" width="100%" alt="Grid of small plots: for six streams (rows) and six depths (columns), 24 coloured points for the 24 directions of motion. In the Cosmos vision tower opposite directions lie on top of each other along an arc; in the Cosmos reasoner the arc opens into a loop with depth; in V-JEPA 2 and the Cosmos generator the points form loops.">

*The 24 directions of motion inside each stream (hue = direction, first two principal components). Where opposite colours coincide (red on cyan), the stream sees only the axis of motion. Where they spread around a loop, it knows which way the ball moves.*

## What E01 found

1. **Seeing is not yet knowing which way time runs.** Cosmos 3's vision tower encodes each frame separately. In its activity, a ball moving left and the same ball moving right are one point. The 24 directions fold into a doubled arc (72–83 % of the loop's variance at the second harmonic), and the direction itself is unreadable (R² 0.00). The language tower reads the frames in order and *unfolds* that double loop into a single one. On a background its probe never saw, the direction becomes readable by layer 13 (R² 0.94, 8° error). V-JEPA 2, which sees space-time patches from the start, builds it inside its encoder (R² 0.94, 7°).

2. **The model knows long before it can say.** At the position where the reasoner begins its answer, the direction is linearly readable from about layer 7, to within 6° at the last layer. Whether the clip plays forward or reversed is readable at 100 % from layer 6. Read through the model's own unembedding, the answer words carry nothing until about 80 % of its depth. The spoken answer then gets the direction to 23°, about the floor for a four-word answer. It gets the arrow of time right only 61 % of the time, barely better than a coin flip. With two balls, asked about the red one, it answers with a 68° error, although both directions are readable from its activity (R² ≥ 0.96). The geometry holds what the narrator does not use. [inward-cognition](https://github.com/Pixedar/inward-cognition) found the same kind of gap between a corrected answer and an unchanged account.

<img src="docs/figures/saying_vs_knowing.png" width="100%" alt="Three line plots across the depth of the Cosmos reasoner. Linear readouts of direction and of the arrow of time become accurate early; the words the model would say stay at chance until about 80 percent of the depth.">

3. **The simulator keeps objects apart; the describer binds them.** With two balls moving independently, V-JEPA 2 and the Cosmos generator keep 70–99 % of their activity as an additive code f(θ₁) + g(θ₂): one loop per object, which is a product structure, topologically a torus. The reasoner's language tower is only 34–58 % additive, so the rest ties the two motions together. One model watching the same clips organises objects differently in the tower that describes and in the tower that simulates. Persistent homology could not confirm the torus directly at 16 samples per loop, because the loops are crumpled, with about half their variance in higher harmonics. Finer worlds are planned.

<img src="docs/figures/torus.png" width="100%" alt="Three line plots for the two-ball world: both directions are readable in all streams except the vision tower; V-JEPA 2 and the generator stay mostly additive while the reasoner falls to about half; intrinsic dimension per layer.">

4. **Imagination has the same shape.** The generator's tokens for frames it has not been shown start from identical noise for every clip. Yet by layer 6 they organise into the same direction loop, and they encode gravity (R² 0.91): the predicted future already carries the world's geometry. The generator's codes are tied to appearance, though. Its direction readout transfers poorly to an unseen background (R² 0.34 for the given frames). And the frames it is given cover only the first half of each path, so position helps it.

5. **Hidden constants become straight lines.** Gravity and bounciness are visible in no single frame. A linear readout of the *true* ball positions recovers g with R² 0.71 and e with 0.45. V-JEPA 2 reaches 0.95 and 0.84, and the Cosmos generator 0.93 for g. The models re-encode the motion so that a hidden constant becomes a direction in their activity. The arrow of time is also readable from the true positions here, so it shows that temporal order is encoded, not necessarily an understanding of energy loss.

<img src="docs/figures/hidden_physics.png" width="100%" alt="Three line plots across depth: decodability of gravity, bounciness, and forward versus reversed playback for each stream, with raw-pixel and true-position baselines.">

6. **Different ways of knowing partly converge, at different depths.** Mutual nearest-neighbour agreement asks what share of each clip's 10 nearest neighbours two representations share (chance ≈ 0.03). The peaks are:
   * the Cosmos reasoner against the Cosmos generator: 0.62 (reasoner's last layer × generator layer 7);
   * V-JEPA 2 against the reasoner: 0.60;
   * V-JEPA 2 against the generator: 0.64.

   Three ways of knowing the same clips share about 60 % of their neighbourhood structure. The generator meets the others early, then diverges as it specialises in rendering. In worlds this simple, shared appearance (background, colour) contributes to the shared neighbourhoods. Separating that out is a job for E02's real scenes.

<img src="docs/figures/convergence.png" width="100%" alt="Four heat maps of mutual nearest-neighbour agreement between every pair of layers for pairs of streams.">

More: [direction readability, appearance and intrinsic dimension by depth](docs/figures/direction_profiles.png) · [harmonic spectrum of the direction loop](docs/figures/direction_harmonics.png) · [similarity of the direction shapes across streams (CKA)](docs/figures/cross_model_cka.png)

## The worlds

Every clip is rendered from a few numbers ([`hg/stimuli.py`](hg/stimuli.py)), so the shape of each hidden variable is known in advance.

| world | what varies | shape of the hidden variable | what stays fixed or is varied as a distractor |
|---|---|---|---|
| **direction** | one ball crossing the frame in 24 directions | a circle | 3 backgrounds × 3 colours × 2 sizes. Every path is centred on the middle of the frame, so a direction and its opposite cover the same pixels in reversed order. Only the arrow of time tells them apart. |
| **torus** | a red and a blue ball moving in independent directions, 16 × 16 | a torus (circle × circle) | fixed background |
| **gravity** | gravity g (5 values) and bounciness e (3 values), 12 random launches each | two hidden physical constants, visible in no single frame | every clip is also shown time-reversed. With e < 1 a reversed bounce *gains* energy, which no real ball does. |

<img src="docs/figures/stimuli_direction.png" width="100%" alt="Three direction clips, every third frame: a ball crossing dark, checkered and sky-gradient backgrounds.">
<img src="docs/figures/stimuli_gravity.png" width="100%" alt="Gravity clips: a yellow ball falling to the floor, the same clip reversed, and a green ball bouncing.">

## What was recorded

Mean activity over tokens, for every clip at every layer ([`hg/extract.py`](hg/extract.py)):

| stream | model | tokens pooled |
|---|---|---|
| V-JEPA 2 encoder | `facebook/vjepa2-vitl-fpc64-256` (ViT-L, 24 blocks) | all tokens of 16 frames |
| Cosmos vision tower | `nvidia/Cosmos3-Edge` SigLIP encoder (27 blocks) | all patches of 17 frames |
| Cosmos reasoner, video tokens | Cosmos 3 Edge language tower (28 blocks) | the video tokens |
| Cosmos reasoner, answer position | same | the position where it would start its answer to a question about the clip |
| Cosmos generator, given frames | Cosmos 3 Edge diffusion tower, video-to-video mode (28 blocks) | tokens of the 9 frames it is given clean |
| Cosmos generator, imagined frames | same, first denoising step | tokens of the 8 frames it must invent from pure noise (identical noise for every clip) |

The reasoner is also asked a question about each clip ("Which way is the ball moving?", "Is this video playing forward or in reverse?"). The probabilities of the answer words are read through the model's own unembedding at every layer (a logit lens). That shows what it *would say*, and lets us set it against what its geometry *holds*.

## How the geometry is measured

[`hg/analyze.py`](hg/analyze.py). Every probe is linear and tested on conditions it never saw.

* **Decodability.** Ridge regression onto (cos θ, sin θ). A direction code is trained on two backgrounds and tested on the third. A red-ball code is tested on blue-ball directions it never saw. Physics codes are tested on held-out launches, with both playback directions of a launch held out together.
* **Harmonic spectrum of the direction loop.** The 24 direction means form a closed curve. Its Fourier spectrum separates *direction* (k = 1: one turn per full circle of motion) from *axis* (k = 2: opposite motions coincide, all a still image could give). Higher k means a crumpled loop.
* **Topology.** Persistent homology (ripser) of the loop, and a two-way decomposition of the torus world into f(θ₁) + g(θ₂) + interaction.
* **Intrinsic dimension** (TwoNN), **appearance decodability**, and **cross-model similarity** (linear CKA).
* **Baselines.** The same probes on raw pixels (16 × 16 per frame) and on the true ball positions.

## All headline numbers

Best layer of each stream (L = layer index). Every number per layer is in [`results/metrics.json`](results/metrics.json), and this table is [`results/summary.md`](results/summary.md).

| measurement | V-JEPA 2 encoder | Cosmos vision tower | Cosmos reasoner, video tokens | Cosmos reasoner, answer position | Cosmos generator, given frames | Cosmos generator, imagined frames | raw pixels | true ball positions |
|---|---|---|---|---|---|---|---|---|
| Direction, R² (unseen background) | 0.94 (L22) | 0.00 | 0.94 (L13) | 0.97 (L28) | 0.34 (L23) | 0.49 (L20) | −2.65 | 1.00 |
| Direction, mean error | 7° | 89° | 8° | 6° | 29° | 41° | 109° | 0° |
| Axis of motion, R² (unseen background) | 0.87 | 0.00 | 0.70 | 0.86 | −0.03 | 0.00 | −5.62 | 0.00 |
| Red ball θ₁, R² (unseen blue directions) | 0.99 | 0.00 | 0.98 | 0.97 | 0.99 | 0.99 | 1.00 | 1.00 |
| Additive share f(θ₁)+g(θ₂), best layer | 0.99 | 0.99 | 0.58 | 0.58 | 0.98 | 0.97 | 1.00 | 1.00 |
| Gravity g, R² (unseen launches) | 0.95 | 0.22 | 0.72 | 0.72 | 0.93 | 0.91 | −0.01 | 0.71 |
| Bounciness e, R² (unseen launches) | 0.84 | 0.56 | 0.74 | 0.74 | 0.32 | 0.33 | −0.04 | 0.45 |
| Forward vs. reversed, accuracy | 1.00 | 0.50 | 1.00 | 1.00 | 1.00 | 0.99 | 0.43 | 1.00 |

The background stays decodable at 100 % in every stream at every layer: appearance is never discarded, only joined by structure that does not depend on it.

## Interactive viewer

[`docs/viewer.html`](docs/viewer.html) is self-contained. Download it and open it in a browser to rotate the direction loop or the torus at any layer of any stream.

## Reproduce

One 24 GB GPU. E01 ran on an RTX 4090 rented on Vast.ai: about 15 minutes of extraction, a few minutes of analysis, under one dollar.

```bash
pip install -r requirements.txt
bash scripts/run_all.sh          # extract -> analyze -> figures
python -m hg.viewer --res results --out docs/viewer.html
```

Pooled activations (about 600 MB) are not in git. `results/metrics.json` holds every number per layer, and `results/viewer.json` the 3-D coordinates.

Rented containers often report more CPUs than their quota. The Vast box reported 64 but had 12, and unrestricted BLAS threads stalled the analysis. Keep `--jobs × --threads` of `hg.analyze` within the real quota (`cat /sys/fs/cgroup/cpu.max`).

## Limits of E01

* Synthetic, low-variety scenes. A ball on a plain background is far from the data these models were trained on, especially for Cosmos at 448 px.
* Mean pooling discards where things are. Per-token geometry is the obvious next level.
* Linear probes and one seed. No error bars yet.
* The generator stream sees only the first 9 frames, so in the gravity world it often has not seen the bounce. Its numbers for e and for the arrow of time are not comparable with the others.
* A logit lens is not the Jacobian lens (J-space) of [inward-cognition](https://github.com/Pixedar/inward-cognition). It is the cheap first approximation.

## Where this goes next

* **E02, the latent world of real scenes.** This is the main experiment the project exists for. A few hundred diverse real clips with human captions ([MSR-VTT](https://huggingface.co/datasets/friedrichor/MSR-VTT), 20 categories, 20 captions per clip) each enter Cosmos 3 in several manifestations: video into the reasoner, the caption alone into the same language tower, video into the generator, and a second moment of the same scene as another viewpoint. V-JEPA 2 sees the same clips. Then measure:
  * the global shape at every depth: intrinsic dimension and eigenspectrum;
  * what organises it: meaning, appearance or motion;
  * the depth at which seeing, saying, simulating and other viewpoints converge on one neighbourhood structure. `hg/analyze.py` already computes this convergence map, shown in E01 above.

  The result should be a navigable 3-D atlas of the latent world, labelled with the words the model itself is disposed to say in each region. The adapters in `hg/extract.py` take any list of clips, so this needs a loader for real video and not much more.
* **E03, sound and other bodies.** Cosmos 3 Nano (16B) adds audio to the same architecture. It needs one 48–80 GB GPU, about $1 per hour on Vast. Does hearing a scene converge with seeing it? Then LTX-2 (audio + video), and Atlas when its weights are released (World Labs plans early 2027).
* **E04, J-space of a world model.** Compute the Jacobian lens for the Cosmos 3 reasoner, as in [inward-cognition](https://github.com/Pixedar/inward-cognition). Then ask which parts of the latent geometry are *available for verbal expression*, and whether a correction to that geometry reaches the narrator.
* **E05, intervention across towers.** Move a point of the latent world inside the generator and check whether the imagined future moves with it. Then check whether the reasoner and generator, which share attention, are steered by one geometry or two.
* **Finer calibration worlds.** 64 directions per ball, so persistent homology can see the torus. Add rotation, occlusion, collisions and camera motion.
