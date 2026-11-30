# Tuned MuonH control on seed zero

Vanilla tuned MuonH reached **3.276420** validation loss after 3,250 updates. Input-only whitening with a refresh every 15 updates reached **3.274692**, a reduction of **0.001728 nats** on the matched seed.

| Seed-zero run | Final validation loss |
|---|---:|
| Input-only MuonH | 3.274692 |
| Vanilla tuned MuonH | 3.276420 |
| Tuned Muon | 3.278141 |

![Seed-zero validation losses from update 125 and over the final 550 updates](comparison.png)

Both MuonH runs used a matrix learning rate of 0.018 with linear decay over all 3,250 updates and momentum of 0.95. AdamW used learning rates of 0.910 for embeddings, 0.0064 for the output head, and 0.0195 for one-dimensional parameters, with 85% cooldown, betas of 0.8 and 0.95, epsilon of 1e-10, and weight decay of 0.001. Both processed 524,288 FineWeb tokens per update on four H100s. All 173 initial parameter tensors and the first training and validation batch fingerprints matched across the two MuonH runs on all four GPUs. The tuned Muon curve comes from its own seed-zero recipe.

[Upstream MuonH recipe](https://github.com/KellerJordan/modded-nanogpt/pull/324) · [Executed trainer](train.py) · [Training log](training.log) · [Losses at all 27 evaluations](comparison.csv) · [Input-only whitening settings](../input-only-full/inner/config.json)
