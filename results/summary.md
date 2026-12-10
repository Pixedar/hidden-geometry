| measurement | V-JEPA 2 encoder | Cosmos 3 vision tower | Cosmos 3 reasoner, video tokens | Cosmos 3 reasoner, answer position | Cosmos 3 generator, given frames | Cosmos 3 generator, imagined frames | raw pixels | true ball positions |
|---|---|---|---|---|---|---|---|---|
| Direction of motion, R² (unseen background) | 0.94 (L22) | 0.00 (L12) | 0.94 (L13) | 0.97 (L28) | 0.34 (L23) | 0.49 (L20) | -2.65 | 1.00 |
| Direction, mean angular error (°) | 7 (L21) | 89 (L9) | 8 (L21) | 6 (L28) | 29 (L23) | 41 (L20) | 109 | 0 |
| Axis of motion, R² (unseen background) | 0.87 (L24) | 0.00 (L0) | 0.70 (L12) | 0.86 (L27) | -0.03 (L18) | 0.00 (L0) | -5.62 | -0.00 |
| Background accuracy (lowest layer value) | 1.00 (L0) | 1.00 (L0) | 1.00 (L0) | 0.33 (L0) | 1.00 (L0) | 0.33 (L0) | 1.00 | 0.33 |
| Direction loop, H₁ lifetime / diameter | 0.47 (L9) | 0.05 (L27) | 0.16 (L28) | 0.27 (L28) | 0.53 (L5) | 0.62 (L5) | 0.14 | 0.70 |
| Red ball θ₁, R² (unseen blue directions) | 0.99 (L23) | 0.00 (L0) | 0.98 (L14) | 0.97 (L16) | 0.99 (L12) | 0.99 (L11) | 1.00 | 1.00 |
| Blue ball θ₂, R² (unseen red directions) | 0.99 (L23) | 0.00 (L0) | 0.98 (L17) | 0.96 (L15) | 0.99 (L12) | 1.00 (L14) | 1.00 | 1.00 |
| Additive share f(θ₁)+g(θ₂) | 0.99 (L0) | 0.99 (L2) | 0.58 (L14) | 0.58 (L21) | 0.98 (L0) | 0.97 (L4) | 1.00 | 1.00 |
| Gravity g, R² (unseen launches) | 0.95 (L24) | 0.22 (L10) | 0.72 (L21) | 0.72 (L28) | 0.93 (L13) | 0.91 (L14) | -0.01 | 0.71 |
| Bounciness e, R² (unseen launches) | 0.84 (L17) | 0.56 (L7) | 0.74 (L17) | 0.74 (L20) | 0.32 (L9) | 0.33 (L8) | -0.04 | 0.45 |
| Arrow of time, accuracy (unseen launches) | 1.00 (L15) | 0.50 (L0) | 1.00 (L4) | 1.00 (L6) | 1.00 (L6) | 0.99 (L5) | 0.43 | 1.00 |

Cosmos 3 reasoner, spoken answer (final layer): direction error 23°; arrow of time accuracy 0.61 (says 'forward' with mean p = 0.52); red-ball direction error 68° (vs. blue ball 111°).
