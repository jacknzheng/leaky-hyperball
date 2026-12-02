# Activation-SOAP + Option B (column gain) — seed 0, 4xA100

Run: `optb_g0.2` (`--mode act_soap --v-gamma 0.01 --cov-gamma 0.2 --gain-gamma 0.2 --act-frac 8 --stop-step 2900`), branch `option-b-gain`.
Columns scaled by g_j = (lambda_j/mean(lambda) + 0.2)^-1/2 after the SOAP second-moment division, before rotating back and msign.

| Run | Final val loss | Delta vs this run |
|---|---|---|
| gradient-SOAP ref (ref44) | 3.273050 | +0.021582 (Option B worse) |
| act_soap, no gain | 3.277338 | +0.017294 (Option B worse) |
| act_soap + Option B (gain_gamma 0.2) | 3.294632 | n/a |

Training time 4478s (step_avg 1544 ms), versus 4418s for no gain, so the gain adds about 1.4% overhead.

The gap to ref44 was +0.034 at step 1000, +0.028 at step 1875 and +0.0216 at the end. It narrowed throughout but never closed. Option B did not help in this configuration. Single seed, single gain_gamma; no further runs were made because of budget.
