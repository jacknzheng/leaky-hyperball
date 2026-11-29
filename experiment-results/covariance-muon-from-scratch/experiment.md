# Normalized covariance Muon from initialization

Authorized scope: seed 0, all 3250 updates, no validation-gap early stopping.
Question: does training with the optimizer throughout avoid the mid-training switch penalty and improve final validation loss?
Control: existing ordinary Muon seed-zero run, peak LR .0275, final loss 3.2774789333343506. No baseline rerun.
Intervention: normalized covariance update from the first update, with the exact baseline initialization and fresh momentum/AdamW states. All model, update and covariance function definitions are unchanged from the completed normalized continuation.

Settings: 12 layers, width 768, context 1024; 524288 train tokens/update; 10485760 validation tokens; eight H100 GPUs; PyTorch 2.11.0 CUDA 12.8. Peak matrix LR .0275, original plateau/cooldown ending at 3250. Auxiliary AdamW unchanged. Matrix weight decay .05. Covariance floor max(1e-12,1e-6*mean output energy), damping max(1e-12,.01*trace(C)/width), covariance EMA .95 per refresh, refresh every 25 updates beginning with update 1. No shape multiplier.

Initialization caveat: zero projection weights imply zero outputs; the specified floor is active. This can affect the covariance EMA for many updates. We retain it and record floor fractions, covariance spectrum and measured displacement rather than adding an unrequested warmup or changing the floor.

Measurements: loss, core/probe timing, all 72 matrix norms and displacement, spectrum/damping, floor fractions, normalized polar norm; initial weight digests; checkpoints every 500 updates and at 3250.

Interpretation: improved final loss supports this complete from-start configuration on seed zero; it does not prove the prior spike alone caused the previous final gap. A smooth start with worse final loss separates switching disruption from overall efficacy. A persistent floor-dominated metric identifies an initialization limitation, not failure of every covariance optimizer. Numerical/infrastructure failures are execution failures and will be repaired/resumed where possible. No poor-loss stop is permitted.

Compute: temporary Runpod pod sr6apexbvtr29k, eight H100 SXM at $35.12/hour, existing private network volume; release compute after preserving results. No extra sweep or seed.
