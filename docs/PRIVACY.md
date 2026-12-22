# Telemetry Privacy: Baseline Mechanism

Status: **proposal for guide review**. Nothing here is implemented in FedClient yet, and no privacy
guarantee may be claimed until it is.

## Early test

`python -m evaluation.ldp_prototype` measures straggler detection when telemetry is released under
ε-local differential privacy. It uses simulated runs, averaged over five train/test splits.
Full results are in [ldp_prototype_results.json](../evaluation/ldp_prototype_results.json).

| Release method | ε per record | Recall | Precision |
|---|---|---|---|
| No noise | - | 0.86 | 0.83 |
| Laplace noise on six metrics | 8 | 0.33 | 0.03 |
| Laplace noise on six metrics | 64 | 0.36 | 0.38 |
| Laplace noise on training time and bandwidth | 64 | 0.52 | 0.49 |
| **Local flag with randomised response** | **8** | **0.85** | **0.80** |
| Local flag with randomised response | 4 | 0.83 | 0.46 |
| Local flag with randomised response | 1 | 0.66 | 0.05 |

**Finding:** noise on individual metrics hides stragglers even at very weak privacy. If each client
instead runs the detector on its own clean readings and releases one noised yes/no answer, detection
survives at ε = 8 and becomes unreliable at ε = 4 and below.

Laplace recall at small ε is misleading: the model flags many healthy clients, as the precision shows.

## Proposed baseline

1. **Straggler flag:** randomised response, computed on the client.
2. **Numeric metrics:** clip to fixed public ranges and add Laplace noise (δ = 0). Use these for trends
   across many clients, not for judging one client.
3. **Budget:** charge every released value to the telemetry account, using basic sequential composition.
   Training-time DP stays in its own account.

This keeps the report's design (`LDPPerturber` on the client, per-metric noise, separate accounts) and
adds the local flag as one more released value.

## Limits to state openly

- **ε = 8 per record is weak privacy, and it adds up.** Ten rounds cost ε = 80 for the flag alone.
  Reporting less often is the simplest way to reduce this.
- Not protected: participation, message timing, client version, hyperparameters and update hashes.
- Results are from simulated telemetry. The client-side detector was trained on clean simulated data
  and has not been tested on real clients.
- Simple floating-point Laplace sampling has known weaknesses. Use a vetted implementation for the
  real `LDPPerturber`.
- Root-cause analysis (Increment 3) also reads telemetry, so it needs its own test under noise.

## Decision needed

Agree with the guide on the ε values, how often clients report, and whether the local flag is accepted.
