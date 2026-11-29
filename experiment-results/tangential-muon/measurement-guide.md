# Reading the measurements

Every sample contains all 72 hidden weight matrices. Sampling occurs on updates 1 and 10 (the startup check), then every 25 updates through 3250. Each CSV row identifies its matrix and update number.

- `weight_pre`, `weight_post`: Frobenius norm, the square root of the sum of squared matrix entries, before and after the update.
- `grad_norm`: the same norm for the raw gradient of mean token loss. This is measured before momentum or Muon transforms it.
- `raw_radial_signed`: the raw gradient's component along the outward weight direction. `raw_radial_norm` is its absolute size. Because the optimizer descends against the gradient, a positive raw radial component tends to shrink the radius.
- `muon_radial_signed`, `muon_radial_norm`: the corresponding component of the unconstrained Muon proposal. The constrained arm logs this reference proposal as a diagnostic, although its final direction comes from the constrained solve.
- `log_radius_change`: intended change in log radius, equal to −LR × gradient_dot_weight / α. `radius_change` is the measured new radius minus the old radius.
- `intended_angle`: LR × tangent_norm / c. `actual_angle` is measured from the old and new weight directions. Angles are in radians. The two `angle_over_lr` columns let you inspect proportionality directly; they need not be constant if the direction norm changes.
- `tangency_residual`: absolute dot product of the final direction with the unit weight direction; ideally zero.
- `tangent_spectral_norm`: the largest singular value of the final tangential direction; the constrained arm bounds this by one. This bound does not apply to the full finite parameter displacement.
- `gradient_alignment`: dot product of the raw mean-token gradient with the tangential direction. A positive number means the negative update points downhill to first order.
- `normalized_dual_gap_bound`: numerical estimate of remaining constrained-solver objective error, normalized by max(dual upper estimate, 1) after scaling the momentum input to unit Frobenius norm. Zero in the projected arm is a placeholder, not an optimality claim.
- `dual_evaluations`: polar evaluations in the constrained solve; one denotes the projected arm's single polar computation.
- `actual_displacement_radial_signed`, `actual_displacement_radial_norm`, `actual_displacement_tangent_norm`: derived in the exported CSV from the measured pre/post radii and actual angle. The displacement's radial part includes spherical curvature, so it differs from the change in radius alone.

Raw JSONL logs additionally contain whole-model gradient and weight norms and the actual scheduled learning rate. Loss CSVs contain fixed-set validation loss, the seed, mode, and timing. Per-segment training time excludes validation; segment wall time includes validation, compilation in the training section, and checkpoint work, but excludes process startup, data staging and GPU provisioning. The report sums the successful startup and continuation segments.
