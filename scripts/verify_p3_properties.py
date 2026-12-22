#!/usr/bin/env python3
"""Verify P3 fundamental properties are preserved in the GDNP3 graft.

The defining P3 properties:
  1. SIGNED cubic kernel: κ₃(q,k) = (qᵀk)³ — can be negative
  2. Cubic feature map: ψ(x) = α·x[a]·x[b]·x[c], unbiased E[ψ(q)ᵀψ(k)] = (qᵀk)³
  3. Odd map: ψ(-x) = -ψ(x) (cubic is odd)
  4. alpha = sqrt(head_dim³ / D) scaling
  5. L2 norm with eps floor preserves sign (positive scalar divide)

Run: PYTHONPATH=src python3 scripts/verify_p3_properties.py
"""

import os
import sys
import math
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gdnp3 import P3FeatureMap, GDNP3Attention


def test_unbiased_cubic_kernel():
    """E[ψ(q)ᵀψ(k)] = (qᵀk)³ — unbiased over subsampling, for FIXED q,k.

    The subsampled cubic map has inherent variance (products of 6 normals),
    so use small d and near-full D coverage to make unbiasedness verifiable.
    """
    print("Test 1: Unbiased cubic kernel (fixed q,k, avg over subsamplings)")
    d = 16
    D = 2048   # d³ = 4096, so 50% coverage -> low estimator variance

    q = torch.randn(6, d)
    k = torch.randn(6, d)
    true_cubic = (q * k).sum(-1) ** 3

    n_subsamples = 300
    estimates = torch.zeros(6)
    for s in range(n_subsamples):
        fm = P3FeatureMap(d, D, layer_idx=s)
        psi_q = fm(q.float())
        psi_k = fm(k.float())
        estimates += (psi_q * psi_k).sum(-1)
    estimates /= n_subsamples

    print(f"  True (qᵀk)³:   {[round(e, 2) for e in true_cubic.tolist()]}")
    print(f"  E[ψ(q)ᵀψ(k)]:  {[round(e, 2) for e in estimates.tolist()]}")
    rel_err = (estimates - true_cubic).abs().mean() / (true_cubic.abs().mean() + 1e-3)
    print(f"  Mean |bias| / mean |value|: {rel_err:.4f}")
    assert rel_err < 0.25, f"Unbiased estimate mismatch {rel_err:.4f}"
    print("  PASS ✓ (unbiased over subsampling)\n")


def test_signed_cubic():
    """The cubic kernel is SIGNED: anti-aligned tokens get negative attention."""
    print("Test 2: Signed cubic kernel (negative attention)")
    # q and -q: (qᵀ(-q))³ = (-|q|²)³ = -|q|⁶ < 0
    q = torch.randn(4, 64)
    psi_q = P3FeatureMap(64, 512, 0)(q.float())
    psi_neg = P3FeatureMap(64, 512, 0)((-q).float())

    # Aligned: positive; anti-aligned: negative
    aligned = (psi_q * psi_q).sum(-1)       # (qᵀq)³ > 0
    anti = (psi_q * psi_neg).sum(-1)        # (qᵀ(-q))³ < 0

    print(f"  Aligned attention (should be +): {aligned.mean():.4f}")
    print(f"  Anti-aligned attention (should be -): {anti.mean():.4f}")
    assert (aligned > 0).all(), "Aligned tokens must have positive attention"
    assert (anti < 0).all(), "Anti-aligned tokens must have NEGATIVE attention (signed property)"
    print("  PASS ✓ (signed cubic preserved: repulsion for anti-aligned)")


def test_odd_map():
    """ψ(-x) = -ψ(x): the cubic map is odd (this is what makes it signed)."""
    print("\nTest 3: Odd cubic map ψ(-x) = -ψ(x)")
    fm = P3FeatureMap(64, 512, 0)
    x = torch.randn(8, 64)
    psi_x = fm(x.float())
    psi_neg = fm((-x).float())
    assert torch.allclose(psi_neg, -psi_x, atol=1e-5), "psi must be odd"
    print("  PASS ✓ (odd map: psi(-x) = -psi(x), source of signedness)")
    print(f"  alpha = {fm.alpha:.4f} = sqrt({64}³/{512}) = {math.sqrt(64**3/512):.4f}")


def test_sign_survives_normalization():
    """L2 norm (eps floor) divides by positive scalar — sign is preserved."""
    print("\nTest 4: L2 norm preserves sign (positive scalar divide)")
    fm = P3FeatureMap(64, 512, 0)
    x = torch.randn(8, 64)
    psi = fm(x.float())
    psi_norm = torch.nn.functional.normalize(psi, p=2, dim=-1, eps=1e-4)

    # sign(psi_norm) == sign(psi) everywhere
    sign_matches = (torch.sign(psi_norm) == torch.sign(psi)).float().mean()
    print(f"  Sign preservation after L2 norm: {sign_matches:.4f} (should be 1.0)")
    assert sign_matches > 0.999, "L2 norm must preserve sign"
    # Unit norm check
    norms = psi_norm.norm(dim=-1)
    print(f"  Unit norm: {norms.mean():.4f} (should be ~1.0)")
    assert (norms > 0.99).all() and (norms < 1.01).all()
    print("  PASS ✓")


def test_forward_signed_readout():
    """The full GDNP3 readout o = ψ(q)ᵀS can be negative for anti-aligned."""
    print("\nTest 5: Full GDNP3 forward preserves signed readout")
    mixer = GDNP3Attention(3072, 16, 1, 256, subsample_dim=256, layer_idx=0,
                           beta_init=0.5, lam_init=0.9)
    x = torch.randn(2, 32, 3072)
    with torch.no_grad():
        out, _ = mixer(x)

    # Output should have both positive and negative values (signed propagation)
    pos = (out > 0).float().mean()
    neg = (out < 0).float().mean()
    print(f"  Positive fraction: {pos:.3f}, Negative fraction: {neg:.3f}")
    assert pos > 0.1 and neg > 0.1, "Output must be signed (both signs present)"
    print("  PASS ✓ (readout propagates through signed cubic)\n")


if __name__ == "__main__":
    print("=" * 60)
    print("P3 Fundamental Properties Verification")
    print("=" * 60)
    test_unbiased_cubic_kernel()
    test_signed_cubic()
    test_odd_map()
    test_sign_survives_normalization()
    test_forward_signed_readout()
    print("=" * 60)
    print("ALL P3 PROPERTIES PRESERVED ✓")
    print("=" * 60)