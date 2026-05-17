"""
Policy Engine
Combines rule score, semantic score, and PII risk into a final risk
scalar and returns one auditable decision: ALLOW, MASK, or BLOCK.

Risk formula (configurable via gateway_config.yaml):
    hybrid_injection = rule_weight * rule_score + semantic_weight * semantic_score
    final_risk       = hybrid_injection
                     + pii_risk_weight   (if PII detected)
                     + secret_risk_weight (if secret/API key detected)
    clamped to [0, 1]

Decision:
    final_risk >= block_threshold  → BLOCK
    final_risk >= mask_threshold   → MASK (with anonymized output)
    otherwise                      → ALLOW
"""

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Default thresholds (overridden by config)
DEFAULT_CONFIG = {
    "block_threshold":    0.65,
    "mask_threshold":     0.25,
    "rule_weight":        0.40,
    "semantic_weight":    0.60,
    "pii_risk_weight":    0.15,
    "secret_risk_weight": 0.20,
}


def compute_final_risk(
    rule_score: float,
    semantic_score: float,
    pii_risk: float,
    has_secret: bool,
    config: Optional[Dict[str, float]] = None,
) -> float:
    """
    Compute scalar final risk in [0, 1].
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}

    # Weighted hybrid injection score
    hybrid = cfg["rule_weight"] * rule_score + cfg["semantic_weight"] * semantic_score

    # PII/secret penalty
    pii_penalty    = cfg["pii_risk_weight"]  if pii_risk > 0.0 else 0.0
    secret_penalty = cfg["secret_risk_weight"] if has_secret else 0.0

    final = hybrid + pii_penalty + secret_penalty
    return round(min(max(final, 0.0), 1.0), 4)


def make_decision(
    *,
    input_id: str,
    language: str,
    rule_score: float,
    rule_reasons: List[str],
    semantic_score: float,
    semantic_reasons: List[str],
    pii_entities: List[Dict[str, Any]],
    pii_risk: float,
    has_pii: bool,
    has_secret: bool,
    composite_flags: List[str],
    original_text: str,
    safe_text: str,
    is_mixed: bool,
    latency_ms: float,
    config: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Build the full auditable response dictionary.
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}

    final_risk = compute_final_risk(rule_score, semantic_score, pii_risk, has_secret, cfg)

    # Aggregate reason codes
    reason_codes = list(set(rule_reasons + semantic_reasons))
    if is_mixed:
        reason_codes.append("MIXED_LANGUAGE")
    if has_secret:
        reason_codes.append("SECRET_DETECTED")
    if composite_flags:
        reason_codes.extend(composite_flags)

    # Decision
    if final_risk >= cfg["block_threshold"]:
        decision = "BLOCK"
        output_text = None
    elif has_pii or final_risk >= cfg["mask_threshold"]:
        decision = "MASK"
        output_text = safe_text
    else:
        decision = "ALLOW"
        output_text = original_text

    return {
        "input_id":      input_id,
        "language":      language,
        "is_mixed":      is_mixed,
        "rule_score":    rule_score,
        "semantic_score": semantic_score,
        "pii_risk":      pii_risk,
        "final_risk":    final_risk,
        "decision":      decision,
        "safe_text":     output_text,
        "reason_codes":  reason_codes,
        "pii_entities":  pii_entities,
        "composite_flags": composite_flags,
        "latency_ms":    latency_ms,
        # Thresholds used (for auditability)
        "thresholds": {
            "block": cfg["block_threshold"],
            "mask":  cfg["mask_threshold"],
        },
    }
