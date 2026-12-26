# Telemetry

Training telemetry records model and optimizer statistics for monitoring and
analysis. The lattice maintains running means, variance estimates, and slope
and outlier statistics at multiple update levels. CSV output records measured
values. The observer API can classify conditions.

## Lattice statistics

[TelemetryLattice_GPU.cu](../../../resources/models/GRIM-text/Shared/Telemetry/TelemetryLattice_GPU.cu)
implements the update; [TelemetryState_GPU.hpp](../../../resources/models/GRIM-text/Shared/Telemetry/TelemetryState_GPU.hpp)
defines its persistent state. For one stream/level observation `x`:

```text
mu_raw <- beta_mu * mu_raw + (1-beta_mu) * x
m2_raw <- beta_mu * m2_raw + (1-beta_mu) * x*x
beta_power <- beta_power * beta_mu
mu = mu_raw / (1-beta_power)
m2 = m2_raw / (1-beta_power)
sigma = sqrt(max(m2-mu*mu, epsilon*mu*mu, 0))
```

The kernel records `sigma_jump = sigma - old_sigma_prev`, updates `v_sigma`,
then assigns `sigma_prev = sigma`. The kernel computes the slope **after** this assignment. At that point,
`sigma_prev` holds the current sigma and the slope uses that value in its
denominator.

Raw and normalized first-sample slopes are zero. The scale-aware floor can
produce nonzero first-sample sigma for nonzero observations; a zero observation
can still have zero sigma. The first-sample guard prevents a slope spike even if the initial variance is
zero.

| Metric | Dependency |
|---|---|
| `sigma_tilde` | `sigma/(abs(mu)+epsilon)` |
| `sigma_jump` | Current minus stored prior sigma, without sigma division |
| `v_sigma` | EMA of squared sigma jump |
| `delta_raw` | Guarded `x-old_mu_prev`, without sigma |
| `delta_bar_raw` | EMA of raw delta, without sigma normalization |
| `delta_bar` | EMA of guarded `(x-old_mu_prev)/(sigma_prev+epsilon)` after assignment |
| `p` | EMA of normalized slope's sign |
| `k_out` | `k_out0 * (1 + alpha_v * safeSqrt(v_sigma,epsilon))` |
| `c_out` | `mu + k_out * sigma` |
| `outlier_raw` | `x-c_out`: no sigma division, but cutoff still depends on sigma |
| `r_out`, `ell_out` | EMAs of the sigmoid outlier gate |
| `mu_ex` | EMA of `max(0,x-c_out)` |
| `delta_mu` | Fast mean minus slow anchor mean, not sigma-normalized |
| `delta_sigma` | Sigma minus slow sigma anchor |

Higher levels update on their stride using the preceding level's mean and the
same bias correction/floor/slope guards. Raw counterparts omit specific normalization steps. An adaptive cutoff can
still depend on sigma, as the `outlier_raw` expression demonstrates.

## Active measurement and logging

[TelemetryUpdate.cu](../../../resources/models/GRIM-text/Shared/Telemetry/TelemetryUpdate.cu),
the lattice, and [TelemetryCsvLogger.cu](../../../resources/models/GRIM-text/Shared/Telemetry/TelemetryCsvLogger.cu)
measure and log training statistics. When interpreting spikes, identify the
log or CSV file, stream, level, sample count, and selected configuration. See
[log attribution](log-file-convention.md).

## Monitoring boundary

[TelemetryControl_GPU.hpp](../../../resources/models/GRIM-text/Shared/Telemetry/TelemetryControl_GPU.hpp)
exposes Continue/FatalError. `ControlDecision` is 48 bytes with action,
spike severity, accumulation-bug flags, ratio, normalized gradient, error code,
and padding. Persistent observer state is 64 bytes.

[TelemetryControl_GPU.cu](../../../resources/models/GRIM-text/Shared/Telemetry/TelemetryControl_GPU.cu)
can classify spike severity and repeated low-gradient/nonzero-loss conditions.
Its diagnostic normalized gradient is not a command to modify parameter grads.

[TelemetryInitInputs.cu](../../../resources/models/GRIM-text/training/Phases/Startup/Telemetry/TelemetryInitInputs.cu)
builds the observer configuration, and [Phase1_Startup.hpp](../../../resources/models/GRIM-text/training/Phases/Phase1_Startup.hpp)
owns the configuration and controller fields. The live Phase 2 loop does not
invoke `TelemetryControl::evaluate()` for per-step decisions.

Actual [Phase2 checks](../../../resources/models/GRIM-text/training/Phases/Phase2_TrainingLoop.cu)
and [autograd checks](../../../resources/models/GRIM-text/training/Autograd/AutogradTraining.cu)
reject invalid/empty payloads, verify gradient delivery, check finite gradients
at the clipping boundary, and check updated weights. Accumulation weighting, global clipping, LR scheduling, and configured
optimizer updates remain part of the active training loop.
