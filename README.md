# Hidden Geometry

**What shape does the world take inside a world model?**

<img src="docs/figures/dense_two_balls.gif" width="100%" alt="Five 3-D point clouds side by side, one per stream (V-JEPA 2, Cosmos vision tower, Cosmos reasoner, Cosmos generator given frames, Cosmos generator imagined frames), slowly rotating and morphing from the first layer to the last. Each of the 2,304 points is one two-ball clip, coloured by the two balls' directions.">

*2,304 two-ball clips inside five streams, morphing from input to output. Every point is one clip's real recorded activity (linear PCA, nothing fitted to an ideal shape). **[Open the interactive viewer](https://pixedar.github.io/projects/hidden-geometry/)** (also [`docs/dense_viewer.html`](docs/dense_viewer.html)), and see [Dense views](#dense-views-11-december-2026).*

A generalist world model is forced to reconcile many manifestations of the same reality. It has to see a scene, describe it, simulate how it continues, and keep it consistent across viewpoints and moments. Each manifestation alone could be represented in its own way. Requiring them to agree might make something more unified crystallize inside the model: an abstract geometric object from which all of them can be derived, and whose shape may be stranger than the 3-D world it renders.

This project tries to measure that object. What is its shape and dimensionality? How does it change with depth? Is it organised by appearance, meaning or dynamics? And where do different ways of knowing the same reality converge on one structure: seeing and describing, describing and simulating, one model and a completely different one? Is that structure discovered or invented? The [Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987) predicts convergence across independently trained models. The question here is what the converged structure looks like, especially inside a single model that unites several ways of knowing.

The target is **Cosmos 3 Edge**, NVIDIA's 4B omnimodal world model (July 2026). It is a Mixture-of-Transformers in which a language *reasoner* and a diffusion *generator* share attention, so one model both describes and simulates the world. **V-JEPA 2**, Meta's self-supervised video predictor, serves as a second, independent mind. We could not find a published analysis of the internal geometry of Cosmos 3. Parts of E01 replicate known results; see [what is known and what may be new](#what-is-known-and-what-may-be-new).

**E01 (10 December 2026) is a calibrated first look.** Before asking what an unknown structure looks like, the instruments need checking on worlds whose hidden structure is known exactly. A direction of motion is a circle. Two independent motions form a torus. Gravity and the arrow of time are visible in no single frame. Those worlds are deliberately simple, the way a neuroscientist uses moving bars or a rat in an empty box, so that a loop, a torus or an invariance can be recognised when the model builds one. E01 asks what shapes appear, where along the depth of each tower, whether the describing and simulating towers agree, and what the model can say about what it holds. E02 (11 December 2026) starts the open-ended investigation on real events: see [E02 — what we found](#e02--what-we-found).

<details><summary>E01's original sparse view: 24 directions, six fixed layers (flat, first two principal components)</summary>

<img src="docs/figures/direction_loops.png" width="70%" alt="Grid of small plots: for six streams (rows) and six depths (columns), 24 coloured points for the 24 directions of motion. In the Cosmos vision tower opposite directions lie on top of each other along an arc; in the Cosmos reasoner the arc opens into a loop with depth; in V-JEPA 2 and the Cosmos generator the points form loops.">

*The 24 directions of motion inside each stream (hue = direction, first two principal components). Where opposite colours coincide (red on cyan), the pooled activity holds only the axis of motion. Where they spread around a loop, it also holds which way the ball moves.*

</details>

## What E01 found

1. **Direction appears where frames are combined.** Cosmos 3's vision tower encodes every frame on its own, so motion exists only in the *order* of its outputs. E01 averages over frames, which discards that order. In the pooled activity, a ball moving left and the same ball moving right therefore coincide: the 24 directions fold into a doubled arc (72–83 % of the loop's variance at the second harmonic), and the direction is unreadable (R² 0.00). That is partly a property of the measurement, not only of the tower. The language tower is where the frames are combined in order, and there the double loop *unfolds* into a single one. On a background its probe never saw, the direction becomes readable by layer 13 (R² 0.94, 8° error). V-JEPA 2, which sees space-time patches from the start, builds it inside its encoder (R² 0.94, 7°).

2. **Readable long before it is said.** At the position where the reasoner begins its answer, the direction is linearly readable from about layer 7, to within 6° at the last layer. Whether the clip plays forward or reversed is readable at 100 % from layer 6. Read through the model's own unembedding, the answer words carry nothing until about 80 % of its depth. The spoken answer then gets the direction to 23°, about the floor for a four-word answer. It gets the arrow of time right only 61 % of the time, barely better than a coin flip. With two balls, asked about the red one, it answers with a 68° error, although both directions are readable from its activity (R² ≥ 0.96). A probe reading the activity finds what the narrator does not express. That shows the information is available to an outside readout, not that the model uses it. Whether this geometry takes part in producing the answer needs an intervention, which E01 did not do. [inward-cognition](https://github.com/Pixedar/inward-cognition) met a related gap between a corrected answer and an unchanged account.

<img src="docs/figures/saying_vs_knowing.png" width="100%" alt="Three line plots across the depth of the Cosmos reasoner. Linear readouts of direction and of the arrow of time become accurate early; the words the model would say stay at chance until about 80 percent of the depth.">

3. **The simulator keeps objects apart; the describer binds them.** With two balls moving independently, V-JEPA 2 and the Cosmos generator keep 70–99 % of their activity as an additive code f(θ₁) + g(θ₂): one part per object. If each part is a loop in a subspace of its own, that product is a torus, but E01 did not confirm the topology. The reasoner's language tower is only 34–58 % additive, so the rest ties the two motions together. One model watching the same clips organises objects differently in the tower that describes and in the tower that simulates. What the reasoner's non-additive part encodes is open. It could be relations between the objects, or effects of attention, token pooling and the question it was asked. Persistent homology could not confirm the torus directly at 16 samples per loop, because the loops are crumpled, with about half their variance in higher harmonics. Finer worlds are planned.

<img src="docs/figures/torus.png" width="100%" alt="Three line plots for the two-ball world: both directions are readable in all streams except the vision tower; V-JEPA 2 and the generator stay mostly additive while the reasoner falls to about half; intrinsic dimension per layer.">

4. **Imagined frames acquire the direction loop.** The generator's tokens for frames it has not been shown start from identical noise for every clip. Yet by layer 6 they organise into the direction loop, and they encode gravity (R² 0.91). For a conditional diffusion model, information flowing from the given frames into the noisy ones is expected. The open question is whether the imagined future's geometry matches that of the same future when it is actually observed. E01 did not test that. The generator's codes are tied to appearance, though. Its direction readout transfers poorly to an unseen background (R² 0.34 for the given frames). And the frames it is given cover only the first half of each path, so position helps it.

5. **Hidden constants become linearly readable.** Gravity and bounciness are visible in no single frame. A linear readout of the *true* ball positions recovers g with R² 0.71 and e with 0.45. V-JEPA 2 reaches 0.95 and 0.84, and the Cosmos generator 0.93 for g. The models re-encode the motion so that a hidden constant can be read along a single direction of their activity. That does not make their overall geometry linear. The arrow of time is also readable from the true positions here, so it shows that temporal order is encoded, not necessarily an understanding of energy loss.

<img src="docs/figures/hidden_physics.png" width="100%" alt="Three line plots across depth: decodability of gravity, bounciness, and forward versus reversed playback for each stream, with raw-pixel and true-position baselines.">

6. **Different ways of knowing partly converge, at different depths.** Mutual nearest-neighbour agreement asks what share of each clip's 10 nearest neighbours two representations share (chance ≈ 0.03). The peaks are:
   * the Cosmos reasoner against the Cosmos generator: 0.62 (reasoner's last layer × generator layer 7);
   * V-JEPA 2 against the reasoner: 0.60;
   * V-JEPA 2 against the generator: 0.64.

   Three ways of knowing the same clips share about 60 % of their neighbourhood structure. The generator meets the others early, then diverges as it specialises in rendering. This agreement is not independent convergence. The reasoner and generator were trained together and share attention, and information flows one way, from the reasoner's tokens into the generator's: the generation tokens follow the reasoner's causal prefix. In E01 they ran as separate forward passes, with the video reaching each tower through its own encoder, but their training ties them. Shared appearance and the construction of the stimuli also contribute to the shared neighbourhoods.

<img src="docs/figures/convergence.png" width="100%" alt="Four heat maps of mutual nearest-neighbour agreement between every pair of layers for pairs of streams.">

More: [direction readability, appearance and intrinsic dimension by depth](docs/figures/direction_profiles.png) · [harmonic spectrum of the direction loop](docs/figures/direction_harmonics.png) · [similarity of the direction shapes across streams (CKA)](docs/figures/cross_model_cka.png)

## What is known and what may be new

* **Already established.** Circular codes for motion direction in V-JEPA 2, and physical information that emerges at intermediate layers, were shown by [Joseph et al. 2026, *Interpreting Physics in Video World Models*](https://arxiv.org/abs/2602.07050). E01's V-JEPA 2 loop is a replication.
* **Convergence across models** is an established direction: [the Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987), [its test on predictive world models](https://arxiv.org/abs/2608.23720), and [*What Converges? Structure over Geometry*](https://arxiv.org/abs/2609.27252). The last finds that relational structure can converge while metric geometry does not. That is why E01 measures shared neighbourhoods rather than shared coordinates.
* **Video–text alignment** across many models is studied in [*Dynamic Reflections*](https://arxiv.org/abs/2511.02767). A captioned-video atlas would mostly repeat it, so it is no longer the plan for E02.
* **Possibly new, inside Cosmos 3:**
  * the describing and simulating towers organising the same objects differently (additive vs. bound);
  * the geometry of imagined frames compared with given ones;
  * the gap between what is readable at the answer position and what is said.
* **Not established by anyone, as far as we found:** a characterisation of the latent world of a generalist omnimodal world model as a whole. That is the project's question.

## The worlds

Every clip is rendered from a few numbers ([`hg/stimuli.py`](hg/stimuli.py)), so the shape of each hidden variable is known in advance.

| world | what varies | shape of the hidden variable | what stays fixed or is varied as a distractor |
|---|---|---|---|
| **direction** | one ball crossing the frame in 24 directions | a circle | 3 backgrounds × 3 colours × 2 sizes. Every path is centred on the middle of the frame, so a direction and its opposite cover the same pixels in reversed order. Only the arrow of time tells them apart. |
| **torus** | a red and a blue ball moving in independent directions, 16 × 16 | a torus (circle × circle) | fixed background |
| **gravity** | gravity g (5 values) and bounciness e (3 values), 12 random launches each | two hidden physical constants, visible in no single frame | every clip is also shown time-reversed. With e < 1 a reversed bounce *gains* energy, which no real ball does. |

<img src="docs/figures/stimuli_direction.png" width="49%" alt="Three direction clips, every third frame: a ball crossing dark, checkered and sky-gradient backgrounds."> <img src="docs/figures/stimuli_gravity.png" width="49%" alt="Gravity clips: a yellow ball falling to the floor, the same clip reversed, and a green ball bouncing.">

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

### Dense views (11 December 2026)

The E01 grids were too sparse to see a shape: 16 × 16 two-ball clips and 24 directions. [`docs/dense_viewer.html`](docs/dense_viewer.html) shows the same worlds sampled densely:
* 2,304 two-ball clips (48 × 48 directions, 7.5° steps);
* 360 one-ball directions (1° steps, one background, no jitter).

It covers five streams: V-JEPA 2, the Cosmos vision tower, the reasoner's video tokens, and the generator's given and imagined frames.

How to read it:
* Every point is one clip's real recorded activity (mean over tokens). Nothing is fitted to an ideal shape.
* The default view is a linear projection: the top PCs of the z-scored activity at each layer.
* Layers are only rotated and rescaled onto each other, so the animation through depth does not flip.
* Grid lines join clips that are neighbours in the *input*. Where the model tears, folds or twists the input grid, the lines tangle.
* An Isomap view is offered, but it can make a shape look tidier than it is.
* Code: [`hg/dense_view.py`](hg/dense_view.py), [`hg/dense_viewer.py`](hg/dense_viewer.py). Coordinates: [`results/dense_view.json`](results/dense_view.json). The GPU part was an RTX 4090 on Vast.ai, about 40 minutes of extraction.

<img src="docs/figures/dense_one_ball.gif" width="100%" alt="Five 3-D views of 360 single-ball directions, one per stream, morphing from the first layer to the last. In the Cosmos vision tower the loop is folded onto itself; in the reasoner and generator it opens into a clean ring.">

*360 directions of a single ball, the same five streams, input to output (hue = direction). The vision tower's loop is folded in half: opposite directions coincide.*

**Grid-neighbour score** is the share of each clip's 8 nearest neighbours (in 50 PCs) that are also its neighbours on the input grid. Chance is about 0.004 for two balls and 0.02 for one. The table gives best layer and last layer.

| stream | two balls, best | two balls, last | one ball, best | one ball, last |
|---|---|---|---|---|
| V-JEPA 2 | 0.71 (L23) | 0.70 | 0.80 (L23) | 0.80 |
| Cosmos vision tower | 0.33 | 0.33 | 0.47 | 0.47 |
| reasoner, video tokens | 0.67 (L13) | 0.66 | 0.92 (L28) | 0.92 |
| generator, given frames | 0.76 (L15–17) | 0.59 | 0.95 (L11) | 0.81 |
| generator, imagined frames | 0.70 (L13) | 0.44 | 0.94 (L13) | 0.71 |

What the dense views show, descriptively (one noise seed, in-sample, no causal tests):
* **No stream holds a clean doughnut.** Even the best two-ball surfaces are ragged, folded sheets: about 70 % of each clip's nearest neighbours are input neighbours, never 95 %. The single-direction loop is far cleaner (up to 0.95 in the generator). So the second ball does not simply add a second clean circle.
* **The vision tower folds every direction onto its opposite.** In the one-ball world, θ and θ + 180° get *identical* pooled codes (distance 0.0, against 50 for θ + 90°). Each frame is encoded alone and the path is centred, so the same set of frames arrives in reverse order. Its loop is traversed twice. This is a property of the measurement (pooling an order-free code), as E01 already noted, now visible as a fold.
* **The generator's surface is cleanest midway and degrades towards the output.** In its imagined frames, one axis takes over at the last layers: PC1 carries 53 % of the variance at layer 28, and the shape stretches into a spike.
* **That axis is mostly the blue ball's vertical motion.** The sine of the blue ball's direction correlates −0.74 with PC1 there. Measured as variance explained by each motion component, it is:
  * generator, imagined frames, layer 28: blue vertical 30 %, blue horizontal 12 %, red vertical 5 %, red horizontal 4 %;
  * generator, given frames, layer 28: 22 / 13 / 10 / 9 %;
  * reasoner, layer 28: horizontal *over* vertical for both balls (blue 7 vs 4 %, red 6 vs 4 %);
  * V-JEPA 2: roughly balanced.

  So the simulating side increasingly favours up/down motion, and the right-hand ball, while the describing side does the opposite. Candidate explanations were a gravity prior, the generator's frame layout, and the colour contrast of the blue ball. The controls below test them.

#### Controls: what the up/down preference is about

Four more conditions, 24 × 24 two-ball clips each ([`hg/updown.py`](hg/updown.py), [`results/updown.json`](results/updown.json)):
* the same layout;
* the same layout with generator noise seed 1;
* positions swapped (red right, blue left);
* the scene turned 90° (red on top, blue below), so that the axis joining the balls becomes vertical.

The measure is the share of z-scored activity explained by each ball's horizontal (cos) and vertical (sin) motion, in image coordinates. The shuffled-clip floor is 0.1–0.4 %. The plot shows the last layer.

<img src="docs/figures/updown_controls.png" width="85%" alt="Bar charts. Top row, Cosmos reasoner: horizontal motion beats vertical when the balls are side by side, vertical beats horizontal when the scene is turned 90 degrees. Bottom row, Cosmos generator imagined frames: vertical motion dominates in every condition; when the balls are side by side the right-hand ball dominates whatever its colour; stacked balls are about equal.">

* **The generator's preference for vertical motion survives every control.** In its imagined frames at the last layer, vertical beats horizontal for both balls in all four conditions and both noise seeds:
  * layout as above: 31 vs 11 % (right-hand ball);
  * seed 1: 26 vs 9 %;
  * swapped: 21 vs 7 %;
  * turned 90°: 22 vs 7 % and 19 vs 6 %.

  It holds whether vertical is the axis joining the balls (turned 90°) or across it (side by side). So it is tied to the image's own up/down axis, not to the balls' relation. The given frames show the same, more weakly.
* **"The blue ball" was wrong: it is the right-hand position.** When the colours swap places, the dominant ball swaps with them: the red ball on the right now carries 21 % against 12 % for the blue on the left. Stacked balls are about equal. Why the generator weights the right half of the frame is open: candidates include the order of its spatial tokens and its attention to the given frames.
* **The describing side follows the axis joining the balls.** The reasoner favours horizontal motion when the balls sit side by side (6–7 vs 4–5 %). It flips to vertical when they are stacked (8 vs 4 % and 7 vs 3 %). Its strongest motion component is therefore motion towards or away from the other ball: a relational frame. The simulator keeps a frame anchored to the image's vertical.
* **V-JEPA 2** is roughly balanced side by side and favours vertical when the balls are stacked (11–15 vs 4–9 %). It sits between the two.

The same scene is held in different reference frames: the describing side by the relation between the objects, the simulating side by the image's up/down axis, with a side bias. Up/down is the axis gravity acts along, so a gravity-aligned prior in a model trained on real video is the obvious hypothesis. Nothing here tests it causally: there is one model of each kind, and the measure is linear and in-sample. The next step would be to steer along the generator's vertical axis and see whether imagined motion bends.

## Reproduce

One 24 GB GPU. E01 ran on an RTX 4090 rented on Vast.ai: about 15 minutes of extraction, a few minutes of analysis, under one dollar.

```bash
pip install -r requirements.txt
bash scripts/run_all.sh          # extract -> analyze -> figures
python -m hg.viewer --res results --out docs/viewer.html
```

E02 (about 70 minutes on one RTX 4090; clips are downloaded from Hugging Face, see [`data/e02_clips.json`](data/e02_clips.json)):

```bash
bash scripts/run_e02.sh          # clips -> paths in every stream -> imagined futures -> packed arrays in /workspace/pack
python -m hg.trajectories --pack /workspace/pack --clips data/e02_clips.json --out results/e02
python -m hg.figures_e02 --res results/e02 --out docs/figures
```

Pooled activations (about 600 MB for E01, 3 GB for E02) are not in git. `results/metrics.json` holds every number per layer, and `results/viewer.json` the 3-D coordinates.

Rented containers often report more CPUs than their quota. The Vast box reported 64 but had 12, and unrestricted BLAS threads stalled the analysis. Keep `--jobs × --threads` of `hg.analyze` within the real quota (`cat /sys/fs/cgroup/cpu.max`).

## Limits of E01

* Synthetic, low-variety scenes. A ball on a plain background is far from the data these models were trained on, especially for Cosmos at 448 px.
* Mean pooling discards where things are. Per-token geometry is the obvious next level.
* Linear probes, one noise seed, no error bars, no held-out scene families, no shuffled-pair controls, and raw pixels as the only appearance baseline.
* The 3-D viewer and loop plots are projections onto a few principal components, a view of the geometry rather than the geometry itself.
* The generator stream sees only the first 9 frames, so in the gravity world it often has not seen the bounce. Its numbers for e and for the arrow of time are not comparable with the others.
* The reasoner was told the wrong frame times. Its processor ignored `fps=8` and stamped the 17 frames at 24 fps, so it was told each clip lasted 0.7 s rather than 2.1 s. E02 passes explicit video metadata.
* A logit lens is not the Jacobian lens (J-space) of [inward-cognition](https://github.com/Pixedar/inward-cognition). It is the cheap first approximation.

## E02 — what we found

**E02 (11 December 2026) moves from points to paths.** E01 placed each clip at one pooled point. E02 follows each clip through time. For 160 short real videos of unrelated events, it records the path every stream takes through its own space, one point per time step. It then asks whether the *shapes* of those paths have structure that recurs across unrelated phenomena. It is a first, cheap exploration (one rented RTX 4090, about 70 minutes, $0.87 in all: GPU $0.53, storage $0.09, data transfer $0.25, and $0.01 for a rental that never started). Measurements came before labels, and the controls were fixed before looking.

**Clips.** 160 clips in 14 scene families ([`data/e02_clips.json`](data/e02_clips.json); the videos themselves are not redistributed):
* 132 from [WISA-80K](https://huggingface.co/datasets/qihoo360/WISA-80K) (Apache-2.0, via its [preprocessed copy](https://huggingface.co/datasets/csusupergear/WISA-80K-wan480p-16fps-81f)). They are drawn at random, 12 for each of its 11 physical-phenomenon labels: melting, solidification, combustion, explosion, gas motion, liquid motion, deformation, collision, elastic motion, rigid-body motion, reflection.
* 28 hand-picked stock clips from [Mixkit](https://mixkit.co/license/) (via [this mirror](https://huggingface.co/datasets/FastVideo/Mixkit-Src)) of crowds, traffic and clouds, for collective motion and weather.

Each clip gives 33 frames over 4 s (8 fps), plus a second view of the same moment at 16 fps over 2 s.

**What was recorded** ([`hg/extract_e02.py`](hg/extract_e02.py)). Each point is the mean over the spatial tokens of one time step:

| stream | one point per | depths kept |
|---|---|---|
| raw pixels, 32 × 32 (appearance baseline) | frame, or pooled to each model's grid | — |
| Cosmos vision tower (encodes every frame alone) | frame | 4 |
| V-JEPA 2 encoder | tubelet of 2 frames | 9 |
| Cosmos reasoner, video tokens (causal: frame *t* sees only frames ≤ *t*) | frame | 8 |
| Cosmos generator, all frames given clean | latent frame (4 frames) | 8 |

The generator also imagined frames 17–32 from frames 0–16, twice (noise seeds 1 and 2; 20 denoising steps, no guidance). Every stream then watched the imagined videos and the real ones passed through the same VAE.

**Controls** ([`hg/trajectories.py`](hg/trajectories.py)):
* shuffled frame order;
* the middle frame frozen for 33 frames, which isolates what position alone does;
* reversed playback, in V-JEPA 2 with the same frame pairs per tubelet;
* the 16 fps view, which separates effects tied to physical time from effects tied to token position;
* held-out scene families and shuffled clip pairings;
* two noise seeds;
* 95 % bootstrap intervals over clips.

Paths are standardised per unit, and the mean path over all clips is removed at every time step ("centred"). Raw values are kept in the metrics.

### Label-free first: the shape of the paths

1. **No stream straightens natural events.** Perceptual straightening means a representation turns a video's curved pixel trajectory into a straighter path (see the prior work below). Measured here as the mean turning angle between successive steps of the path:
   * raw pixels: 82° (frame grid), 84° (tubelet grid), 86° (latent grid);
   * the Cosmos vision tower: 102–107°;
   * V-JEPA 2: 108–111°;
   * the Cosmos reasoner: 107–112°, highest at its last layers;
   * the generator: 107–112°, against 86° for pixels on its own grid.

   Shuffling the frames pushes every stream to the 120° of unrelated points. So every model path is real but jittery: successive steps partly reverse, and nothing turns less than the pixels. The reasoner's causal integration does not smooth the per-frame path of its vision tower. The pixel baseline is smooth partly because 32 × 32 frames are strongly blurred. "No straightening" therefore holds for pooled codes against this baseline; it is not a verdict on full token arrays.

<img src="docs/figures/e02_shapes.png" width="100%" alt="Four line plots across depth: turning angle per step, straightness, mean-squared-displacement exponent and path dimension for the vision tower, V-JEPA 2, the reasoner and the generator, with shuffled-frame controls and pixel baselines on three time grids.">

*The shape of every clip's path through each stream (centred; median over 160 clips with 95 % intervals; dotted: shuffled frames; black: pixels pooled to each model's time grid).*

2. **A measurement trap: V-JEPA 2's pooled paths ripple with token position.** A frozen clip moves through V-JEPA 2's pooled space faster than a real one. Its paths carry a ripple at 5/16 of a cycle per tubelet:
   * in real clips;
   * in the 16 fps view, at the same frequency *per token*, although each token then spans half the time;
   * in the frozen clip, most strongly.

   Pixels show no such peak. Neither centring nor subtracting each clip's own frozen path removes it, because its phase depends on the content. It inflates V-JEPA 2's fine-scale curvature, so V-JEPA 2's turning angles above should not be read as physics. The same trap produced an apparent arrow of time (finding 6). Any trajectory study of V-JEPA 2 with pooled tubelets needs this control.

3. **Paths of unrelated phenomena share shapes, and the streams agree on them; the scene families do not organise them.** A path's shape is its distance matrix over time, scaled to unit mean: it ignores where the path is and how large it is.
   * **Shape ignores family.** The share of a clip's 5 nearest shape-neighbours from its own family is near chance: 0.08–0.10 against 0.07. Positions (mean states) are strongly family-specific: 0.19 for the generator, 0.21 for V-JEPA 2, 0.45 for the reasoner, 0.48 for the vision tower.
   * **Streams agree on shape.** Two streams agree on which clips have similarly shaped paths. This is the Spearman correlation of their shape distances, with every path on a common grid of eight 0.5 s windows; shuffled clip pairings give 0.00 ± 0.06. The first figure is the raw agreement; in brackets, what remains after removing what the pixel paths' shapes explain, with a 95 % interval from half-samples of clips:
     * vision tower × reasoner: 0.60 (0.54 [0.44, 0.63]);
     * V-JEPA 2 × generator: 0.41 (0.31 [0.22, 0.38]);
     * reasoner × generator: 0.32 (0.22 [0.12, 0.30]);
     * V-JEPA 2 × reasoner: 0.31 (0.19 [0.07, 0.30]);
     * vision tower × generator: 0.29 (0.16 [0.07, 0.27]);
     * vision tower × V-JEPA 2: 0.26 (0.11 [0.00, 0.20]).

     Leaving out any one family changes these by at most 0.04. The reasoner's path shapes are mostly those of its own per-frame vision tower. V-JEPA 2 may agree more with the generator than with the reasoner, but the difference is borderline: 0.12 [0.00, 0.25]. It is tempting to read this as E01's split between simulating and describing towers. But the grouping also follows the input encoder: images encoded frame by frame (the vision tower, then the reasoner) against space-time encoded jointly (V-JEPA 2's tubelets, the generator's video latents). E02 cannot separate the two readings.
   * **What the shape is** (labels used only from here on). The first axis of shape is the same in every stream: steady progression against stationary fluctuation. At one end are paths that keep leaving where they started (straightness and departure correlate 0.6–0.9 with it): clouds, deformation, rigid-body motion. At the other are paths that wander and return: crowds, flames, elastic bouncing. Pixels show the same axis, more weakly (0.35–0.56). It is a familiar distinction, not an unknown one. The shared structure is real and crosses phenomena, but its main axis has a name.

4. **The describer's path opens up as it watches.** In the reasoner, the second half of a clip's path spans more dimensions than the first half (participation ratio). The difference grows with depth:
   * +0.1 at layer 0, +1.5 at layer 8, +3.0 at layer 28;
   * reversed playback: +0.9 to +2.4;
   * the 16 fps view: +1.4 to +3.4 at the same *token* positions, although they cover half the time;
   * shuffled frames: −0.4 to +0.6 at layers 8–24;
   * V-JEPA 2, the vision tower, the generator and pixels: within ±0.4.

   So the opening follows how many coherent frames the causal reasoner has integrated, not physical time and not the direction of time. It is a property of how the describer accumulates context, not of the events.

5. **Change has a subspace of its own, but not because of time.** Take the direction of each clip's change (the linear trend of its path). Fit 8 axes on all families but one, then measure how much of the held-out family's change falls inside them:
   * V-JEPA 2: 0.36–0.56 (8 random axes: 0.008);
   * the axes along which clips *differ* capture 0.43 at the input and 0.05 at the last layer. Deep in V-JEPA 2, the directions in which a clip changes are nearly orthogonal to the directions in which clips differ. Pixels keep them mixed (0.25 against 0.27).
   * Shuffled frames give the same capture (0.32–0.59). So this subspace collects any within-clip variation, not the temporal order of events.
   * The generator behaves like V-JEPA 2: 0.19–0.37 beyond its input layer (shuffled 0.24–0.44; the axes along which clips differ: 0.06–0.17).
   * The reasoner: 0.14–0.21 (shuffled 0.13–0.26).

   Identification: the reasoner's main change axis follows how much motion a clip has (Spearman −0.4 to −0.5 with motion energy).

<img src="docs/figures/e02_change_and_scale.png" width="100%" alt="Three panels: share of a held-out family's change direction captured by 8 change axes of the other families, by depth, with shuffled-frame and between-clip-axis baselines; temporal spectra of the paths at 8 and 16 fps; mean squared displacement against time lag on log axes.">

*Left: change inside a shared subspace (finding 5). Middle: V-JEPA 2's ripple sits at the same frequency per token at both frame rates (finding 2). Right: displacement against lag at two time scales (finding 7).*

6. **No arrow of time in the shape of the paths.** With the same frame pairs per tubelet, playing a clip backwards changes V-JEPA 2's turning angle by −0.17 to +0.18°, and every interval includes 0. A first version that shifted the tubelet pairing by one frame showed a spurious +1.5 to +2.2°. The reasoner: −0.04 to −0.21°, with 40–50 % of clips bending more when reversed. The generator: −1.0° in its first layers, where its causal video encoder treats the first frame on its own, and within ±0.2° deeper. [Figure](docs/figures/e02_arrow_of_time.png).

7. **Multiscale.** In every model, displacement grows with time lag far more slowly than in pixels. The mean squared displacement exponent is 0.2–0.6 in the models, against 0.8–0.9 in pixels. At sub-second scales the pooled paths are dominated by jitter, and their slow structure shows only at longer lags.

### Imagined against observed (E01's open question)

<img src="docs/figures/e02_imagined_frames.jpg" width="70%" alt="Rows of frames for melting, explosion, combustion, liquid motion, deformation and gas motion: the real clip, then two imagined continuations. The imagined frames often switch to an unrelated grey scene right after the given frames.">

*Six WISA-80K clips. Frames 0–16 were given; frames 20–32 are real (top row of each block) or imagined by the generator with two noise seeds. Several imagined futures cut to a new scene.*

<img src="docs/figures/e02_imagined.png" width="100%" alt="Four panels: the cosine between imagined and real change by depth, with a mean-reversion baseline and the match after projecting it out; seed-to-seed agreement; match for continuous versus scene-cutting imaginations; and the ratio of imagined to real change size.">

8. **The generator's imagined futures are consistent, but they are not the real future, and half of them leave the scene.** The generator was given frames 0–16 and imagined frames 17–32, twice. Each stream then watched the imagined video and the real one, both passed through the same VAE. The comparison is between changes: from the last given frame to the future frames.
   * **Drift back towards the average clip explains much of the apparent match.** That drift alone matches the real change at 0.15–0.39 (cosine). The imagined change matches at 0.18–0.34; other clips match at 0.00.
   * **Beyond that drift, the imagined change still points towards the same clip's real change.** Generator 0.08–0.21, V-JEPA 2 0.08–0.27, reasoner 0.13–0.20. The right clip ranks in the top 5–33 % of 160, and in the top 5 % in the reasoner's last layers.
   * **Two imaginations agree with each other far more than with reality:** 0.41–0.65 beyond the drift. The imagined change is also 1.2–2.7 times larger than the real one.
   * **Half the imagined futures cut to a new scene.** Pixel continuity with the last given frame has a median of 0.78 for real futures and 0.59 for imagined ones. 24 % of imagined futures fall below 0.3, against 9 % of real ones. Only 47 % of clips kept the scene in both seeds. In those, agreement beyond the drift is higher:
     * reasoner: 0.15–0.26, against 0.11–0.16 where the scene broke;
     * V-JEPA 2, beyond its first third: 0.13–0.23, against 0.03–0.09.
   * **Inside the generator while it imagines**, the imagined tokens' change agrees with the observed change at only 0.03–0.13 beyond the drift, from layer 4 on, at every denoising step.
   * **This is a negative result about the setup as much as about the model.** On two test clips, the scene still broke with guidance 6 and 35 steps, with prompt templates on, at a frame rate of 24, and with the reasoner's own caption as prompt. A longer generation (93 frames) from 2 given latent frames continued one of the two. E01's imagined frames came from the same short, square setup. So E01's finding 4 describes information flowing into the noisy frames, not a coherent imagined continuation.

### What E02 establishes, and what it does not

**Established, within this setup:**
* Pooled paths through all four model streams are more jagged than pixel paths. None of them straightens.
* V-JEPA 2's pooled tubelet paths carry a ripple locked to token position. It mimics both curvature and an arrow of time.
* Path shapes do not follow phenomenon families, yet different models agree on them beyond what pixels explain. Their main axis, steady progression against stationary fluctuation, cuts across families.
* The reasoner's path gains dimensions as it integrates coherent frames. The gain follows token count, not physical time.
* Within-clip change lives in a shared subspace. Deep in V-JEPA 2 and the generator, that subspace is nearly orthogonal to the axes along which clips differ. It is equally present for shuffled frames, so it is not about the order of events.
* In this setup, imagined futures are self-consistent but do not reproduce the observed change, and about half of them cut to a new scene.

**Not established:**
* That the models use any of this geometry. Nothing here is causal.
* Anything about geometry that mean pooling destroys, or about full-resolution pixels.
* Whether V-JEPA 2 agrees with the generator because both simulate, or because both encode space and time jointly.
* Whether imagination configured to the model's training regime (resolution, frame rate, length) would match the real future.
* Any unfamiliar structure. Everything E02 found either has a familiar name or is a measurement artefact. That is the honest summary of this first pass.

**What E02 suggests next:**
* trajectories of token arrays rather than means;
* imagination in the generator's native regime before comparing geometries;
* an intervention along the shared change subspace, to test whether it carries change or only variance.

### Closest prior work

* **Perceptual straightening.** [Hénaff, Goris & Simoncelli 2019](https://www.nature.com/articles/s41593-019-0377-4) proposed that human vision straightens the curved pixel trajectories of natural videos. [*Temporal Straightening for Latent Planning*](https://arxiv.org/abs/2603.12231) (ICML 2026) regularises a JEPA world model towards straight latent paths and reports that the prediction objective alone straightens them somewhat. [CroBo](https://arxiv.org/abs/2603.13904) measures 103° per step for DINOv2 on natural videos, against 75° for its dynamics-aware encoder. E02's per-frame vision tower (102–107°) agrees with that DINOv2 figure. What E02 adds is the same measurement for Cosmos 3's reasoner and generator and for V-JEPA 2 against matched controls, and the finding that none of them straightens pooled paths.
* **The arrow of time in multimodal models.** [Xue, Luo & Grauman 2025](https://vision.cs.utexas.edu/projects/SeeAoT/) (NeurIPS) find that large multimodal models answer most video questions equally well with frames forward, shuffled or reversed. [Matta et al. 2025](https://arxiv.org/abs/2510.26241) build a psychophysics benchmark for it. E02 finds the same insensitivity in the *shape* of internal paths, after removing an artefact that mimics an arrow of time.
* **Imagined against real futures.** [Physics-IQ](https://arxiv.org/abs/2501.09038) (Motamed et al., WACV 2026) compares video models' continuations of real clips with the real continuations in pixel space and finds weak physical understanding. E02 makes the comparison inside the models' representations, per clip, against shuffled-pair nulls.
* **Convergence across models** ([Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987); [*What Converges? Structure over Geometry*](https://arxiv.org/abs/2609.27252)) has been measured on points. E02's shape agreement measures it on paths, with appearance partialled out.

### Limits of E02

* Every point is a mean over space. Pooling created V-JEPA 2's ripple and may hide geometry that lives in where things are.
* The pixel baseline is a 32 × 32 blur, which makes pixel paths smooth. A full-resolution or optical-flow baseline would be fairer to the models.
* Each clip lasts 4 s, at two time scales, with 9–33 points per path, so higher-order shape features are coarse.
* The family labels come from WISA-80K. They name the physics involved, not the visual event, and several overlap (collision, rigid-body motion, elastic motion).
* The generator imagined with 20 denoising steps, no guidance and a neutral prompt; better-quality imagination may behave differently.
* One model of each kind, and no causal tests: nothing here shows that the models *use* these geometries.

## Where this goes next

E01's measurements were fixed in advance: known variables, one pooled point per clip. The project's question is about structure nobody specified. So the next steps build on what E01 found, and they move from the geometry of *points* (where each observation sits) to the geometry of *transformations* (what governs how one state becomes another). They deliberately avoid two traps.

* **More predefined physics probes.** The calibration worlds have done their job, and the bouncing balls are not refined further unless a specific question needs it.
* **Decorative embedding maps.** A 3-D projection is not the geometry of a 2,048-dimensional space. Two moments of one video are not two viewpoints of one event. And video–caption agreement is partly built in by paired training.

The roadmap is not a queue. An unusual finding is followed before the next planned step. E02 found nothing unusual, so its leads below are proposals, not commitments.

| E01 lead | what to ask next |
|---|---|
| direction loops, crumpled higher harmonics | how elementary shapes combine as the world gets richer; are the higher harmonics meaningful structure or artefact? |
| additive (simulator) vs. bound (describer) | what the reasoner's interaction part encodes; whether describing imposes a different geometry on the same world than simulating |
| imagined frames acquire structure | whether an imagined future has the same geometry as the same future observed |
| about 60 % shared neighbourhoods | what is shared beyond appearance and semantics |
| readable but not said | whether that geometry takes part in producing the answer at all |

* **E02, the latent world as trajectories: done**, see [E02 — what we found](#e02--what-we-found). Paths through every stream for 160 real events, with controls built in. No straightening, no arrow of time in path shape, a token-position artefact in V-JEPA 2, path shapes that cross phenomenon families and on which models agree beyond pixels, and imagined futures that are consistent but not real. Nothing unfamiliar yet.
* **E03, what survives a change of manifestation.** Use genuinely different manifestations of the same event: synchronized first- and third-person cameras, narration and audio from [Ego-Exo4D](https://ego-exo4d-data.org/). Its licence must be accepted before download, and a small subset is enough. The question is whether the *changes* within an event keep a common organisation across observers and descriptions. Here E01's imagined frames get their real test: generate the future of a clip, then compare that geometry with the same future frames when actually observed.
* **E04, is the geometry causally real?** Intervene on whatever structures E02 and E03 find, and on E01's readable-but-unsaid direction. Does the answer change? Does the imagined future move? Does a change propagate coherently through prediction, description and generation, including for unfamiliar events? A small intervention moves forward as soon as something promising appears.
* **E05, more manifestations of reality.** Sound and other modalities with Cosmos 3 Nano (16B, with audio, on one 48–80 GB GPU), then LTX-2, and Atlas when its weights are released. How do the structures change when a system's access to reality becomes richer?
* **E06, the observer within the world.** If something real emerges, reconnect with [inward-cognition](https://github.com/Pixedar/inward-cognition) and its Jacobian lens (J-space). What is the relationship between the represented world and the mechanisms through which a system accesses and expresses it?

The aim is not to show that the model represents the world. It is to find out what kind of mathematical thing the represented world becomes inside it.
