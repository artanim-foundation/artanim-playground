# AFI and cross-correlation

What we compute, what the literature calls it, and how we could match the strict definition.

The AFI formula in `validation/evaluate_animation_fidelity_unity.py:compute_afi`
is labeled "cross-correlation similarity" in some places but is strictly a
cosine similarity.
Both names appear in the motion-synthesis literature for the same operation.
This note details the math and terminology.

AFI = cosine similarity between two signals = normalized
cross-correlation (NCC) evaluated at lag τ = 0.
It is a single scalar, not the full cross-correlation function.
This is a deliberate design choice.
If we ever want true phase-invariance, compute NCC at all lags via FFT and take
the max.

## The strict cross-correlation definition (Wikipedia)

For two real-valued, finite-energy signals `f, g : ℤ → ℝ^d`, the
cross-correlation is a **function of a time lag τ**:

```
(f ⋆ g)[τ] = Σ_t f(t) · g(t + τ)
```

Its normalized form (NCC):

```
NCC(τ) = (f ⋆ g)[τ] / (||f||₂ · ||g||₂)
```

So NCC is a *vector* indexed by τ — one scalar per candidate alignment offset.
Two uses in signal processing:

1. **Detecting whether two signals are shifted copies of each other**: compute
   `max_τ NCC(τ)` — if close to 1, they align at some lag.
2. **Estimating the optimal alignment lag**: `τ* = argmax_τ NCC(τ)`.

## What AFI actually computes

`compute_afi` in `validation/evaluate_animation_fidelity_unity.py` does this,
per-signal (vel 22D, ee 4D, or full 26D):

```python
def _cosine_similarity(a, b):
    a_flat = a.reshape(-1)        # flatten (N_frames, D) → (N·D,)
    b_flat = b.reshape(-1)
    dot = float(np.dot(a_flat, b_flat))
    norm = float(np.linalg.norm(a_flat) * np.linalg.norm(b_flat))
    return np.clip(dot / norm, -1, 1)
```

That is the **cosine similarity** of the two flattened signals. It is
equivalent to `NCC(τ=0)`:

```
AFI = NCC(0) = Σ_t f(t) · g(t) / (||f||₂ · ||g||₂)
```

— a single scalar, one sample of the cross-correlation function.

The naming ambiguity: many motion papers (DreCon, HumanMAC, ours) casually call
this quantity "cross-correlation" because the two terms coincide when the time
axis is assumed pre-aligned. Strictly, in signal-processing terminology,
"cross-correlation" would describe the full lag-indexed function and we are
computing one of its samples. We keep the name "Animation Fidelity Index" to
avoid this confusion.

## Phase invariance — what AFI does and does not give us

The design intent for AFI was: "signals in opposite phase should still count as
correlated motion, just with wrong timing".

- **Non-negativity of the per-frame magnitudes** (celerity `|ω|`, EE-to-root
  distance) guarantees `AFI ∈ [0, 1]` when EE is not mean-centered, and
  guarantees `AFI ≥ 0` on the vel-only portion. It does NOT guarantee
  phase-invariance. Two sine waves shifted by π/2 with the same magnitude
  profile `|sin|`, `|cos|` have cos sim ≈ 0.637, not 1 — correlated but not
  identical.
- To achieve true phase-invariance you need `max_τ NCC(τ)` (or restrict τ to a
  gait period), not `NCC(0)`.

So the correct statement is:

> AFI is invariant to the **sign** of the underlying angular velocity — i.e.
> an agent that swings its arm the "wrong way" still scores high because both
> signals see the same magnitude envelope. It is NOT invariant to **temporal
> phase offset** between the agent and the reference.

We verified this with a dedicated figure (`validation/generate_crosscorr_lag_demo.py`
→ `.../combined/crosscorr_lag_demo.png`) that plots the three quantities on
real AFI signal pairs:

| Measure | Formula | Phase-invariant? |
|---|---|---|
| AFI (lag 0 NCC) | `Σ f(t)·g(t) / (‖f‖‖g‖)` | No |
| Max-lag NCC | `max_τ Σ f(t)·g(t+τ) / (‖f‖‖g‖)` | Yes (over allowed τ range) |
| FFT NCC curve | `IFFT( F*·G̅ ) / (‖f‖‖g‖)` | Per-lag visualization |

## Upgrade path if we want true phase-invariance

Implement via FFT; `O(N log N)` instead of `O(N·N_lags)`:

```python
def ncc_max_lag(f, g, max_lag_frames):
    # f, g: (N, D) signals, L2-normalized per full signal
    F = np.fft.rfft(f - f.mean(axis=0), axis=0, n=2*len(f))
    G = np.fft.rfft(g - g.mean(axis=0), axis=0, n=2*len(f))
    xcorr = np.fft.irfft(F * np.conj(G), axis=0)  # (2N, D)
    xcorr = np.sum(xcorr, axis=1) / (np.linalg.norm(f) * np.linalg.norm(g))
    # Restrict to ±max_lag_frames to avoid matching against cyclic shifts
    lag_idx = np.concatenate([np.arange(max_lag_frames), -np.arange(1, max_lag_frames)[::-1]])
    return float(np.max(xcorr[lag_idx]))
```

When we want this:

1. When comparing agents with **different phase timing** (one agent one step
   behind REF by design — e.g. delayed contacts in a `Sad` walk) — NCC(0)
   unfairly penalizes them.
2. When comparing across **different cycle lengths** — NCC(0) requires
   time-warping or length normalization first. `max_τ NCC(τ)` handles it
   naturally if τ is allowed to span a full cycle.

When we don't want this:

1. If phase drift relative to REF is itself a failure mode we care to detect
   (e.g. "the agent lagged REF by 200 ms and caught up" — a latency bug we
   want AFI to flag). NCC(0) will report this as a lower score; max-lag NCC
   will hide it.
2. When the gait period is unstable — `argmax_τ` gets noisy. DreCon handles
   this by pre-aligning at contact events and only then taking NCC(0).

Our current position: **keep AFI = NCC(0)** because (a) all our REF trajectories
are time-warped to the agent's clock via phase encoding before comparison, so
zero-lag alignment is already achieved upstream; (b) we want phase drift to
show up as an error, not be hidden; (c) NCC(0) is cheaper and simpler.

## Related reading

- DreCon (Bergamin et al., 2019) — uses lag-0 NCC on pre-aligned gait
  trajectories, same choice as us, different labeling.
- Wikipedia, ["Cross-correlation"](https://en.wikipedia.org/wiki/Cross-correlation)
  — full definition including lag variable.
- NumPy's `np.correlate`, `scipy.signal.correlate`, `scipy.signal.correlation_lags`
  — compute the full lag-indexed function.
- Our implementation: `validation/evaluate_animation_fidelity_unity.py:compute_afi`,
  `_cosine_similarity` (line ~475).

## Changelog

- 2026-04-24: Initial version after clarifying the Wikipedia-definition question.
  AFI left at NCC(0); demo figure added; no code change beyond documentation.
