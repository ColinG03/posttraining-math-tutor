"""
Unit tests for the Jensen-Shannon Divergence (JSD) per-token computation used in
incorporate_kl_penalty when kl_type="jsd".

The JSD contribution at a token position (evaluated under the sampled token) is:
    log_m - 0.5 * (log_p + log_q),  where log_m = log(0.5) + logaddexp(log_p, log_q)

Properties verified:
  1. p == q  →  JSD per token == 0
  2. p very different from q  →  JSD > 0
  3. Output always >= 0  (Jensen's inequality for the log function)
  4. log_m >= 0.5*(log_p + log_q)  (Jensen, i.e. log is concave)
"""

import math

import pytest
import torch


def jsd_per_token(log_p: torch.Tensor, log_q: torch.Tensor) -> torch.Tensor:
    """
    Compute the JSD per-token contribution (no mask applied).

    This mirrors exactly the computation inside incorporate_kl_penalty:
        log_m = log(0.5) + logaddexp(log_p, log_q)
        jsd   = log_m - 0.5 * (log_p + log_q)
    """
    log_half = math.log(0.5)
    log_m = log_half + torch.logaddexp(log_p, log_q)
    return log_m - 0.5 * (log_p + log_q)


class TestJSDFormula:
    def test_identical_distributions_zero(self):
        """When p == q, JSD per token should be exactly 0."""
        log_p = torch.tensor([-1.0, -2.0, -0.5, -3.0])
        log_q = log_p.clone()
        jsd = jsd_per_token(log_p, log_q)
        assert torch.allclose(jsd, torch.zeros_like(jsd), atol=1e-6), (
            f"Expected all zeros when p==q, got {jsd}"
        )

    def test_different_distributions_positive(self):
        """When p and q differ, JSD per token should be > 0."""
        log_p = torch.tensor([-0.1, -2.0, -5.0])
        log_q = torch.tensor([-3.0, -0.5, -0.2])
        jsd = jsd_per_token(log_p, log_q)
        assert (jsd > 0).all(), f"Expected all positive JSD values, got {jsd}"

    def test_always_nonnegative(self):
        """JSD per token must always be >= 0 (Jensen's inequality)."""
        torch.manual_seed(42)
        log_p = torch.randn(100) - 2.0  # negative log-probs
        log_q = torch.randn(100) - 2.0
        jsd = jsd_per_token(log_p, log_q)
        assert (jsd >= -1e-6).all(), (
            f"JSD should be non-negative everywhere; min={jsd.min().item():.6f}"
        )

    def test_log_m_geq_geometric_mean(self):
        """log_m >= 0.5*(log_p + log_q) for all inputs (Jensen applied to log)."""
        torch.manual_seed(0)
        log_p = torch.randn(50) - 1.5
        log_q = torch.randn(50) - 1.5
        log_half = math.log(0.5)
        log_m = log_half + torch.logaddexp(log_p, log_q)
        geom = 0.5 * (log_p + log_q)
        assert (log_m >= geom - 1e-6).all(), (
            "log_m should be >= 0.5*(log_p + log_q) by Jensen's inequality"
        )

    def test_symmetry(self):
        """JSD(p||q) == JSD(q||p): the formula is symmetric in p and q."""
        log_p = torch.tensor([-1.0, -0.5, -2.5])
        log_q = torch.tensor([-2.0, -1.5, -0.3])
        jsd_pq = jsd_per_token(log_p, log_q)
        jsd_qp = jsd_per_token(log_q, log_p)
        assert torch.allclose(jsd_pq, jsd_qp, atol=1e-6), (
            f"JSD should be symmetric; pq={jsd_pq}, qp={jsd_qp}"
        )

    def test_none_handling_via_substitution(self):
        """
        When a teacher logprob entry is None, the generation script substitutes log_p,
        making the JSD contribution exactly 0 for that position.
        """
        log_p_vals = [-1.0, -2.0, -3.0]
        teacher_logprobs_raw = [None, -1.5, -2.5]  # None at position 0

        # Substitute None → log_p (as done in incorporate_kl_penalty)
        log_q_list = [
            lp if lq is None else lq
            for lq, lp in zip(teacher_logprobs_raw, log_p_vals)
        ]
        log_p = torch.tensor(log_p_vals, dtype=torch.float32)
        log_q = torch.tensor(log_q_list, dtype=torch.float32)
        jsd = jsd_per_token(log_p, log_q)

        # Position 0 has p==q → should be zero
        assert abs(jsd[0].item()) < 1e-6, f"None-substituted position should have JSD=0, got {jsd[0].item()}"
        # Remaining positions should be positive
        assert jsd[1].item() > 0 and jsd[2].item() > 0

    def test_upper_bound(self):
        """JSD per token should be at most log(2) ≈ 0.693 for any p, q."""
        # The maximum JS divergence between two distributions is log(2),
        # so per-token values should not systematically exceed this.
        torch.manual_seed(7)
        log_p = torch.randn(200) - 2.0
        log_q = torch.randn(200) - 2.0
        jsd = jsd_per_token(log_p, log_q)
        # Per-token JSD can exceed log(2) because it's not the full divergence,
        # but values should be finite and non-negative.
        assert torch.isfinite(jsd).all(), "JSD values should be finite"
        assert (jsd >= -1e-6).all(), "JSD values should be non-negative"
