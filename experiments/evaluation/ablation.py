from typing import Any


CONFIDENCE_COMPONENTS = (
    "semantic_similarity",
    "evidence_relevance",
    "evidence_agreement",
    "evidence_coverage",
    "retrieval_stability",
)


def renormalize_without(
    weights: dict[str, float],
    excluded_component: str,
) -> dict[str, float]:
    """
    Return a new weight dictionary with `excluded_component` set to 0.0
    and remaining weights renormalized to sum to 1.0.
    """
    if excluded_component not in CONFIDENCE_COMPONENTS:
        raise ValueError(f"Unknown confidence component: {excluded_component}")

    remaining = {
        name: (0.0 if name == excluded_component else float(weights.get(name, 0.0)))
        for name in CONFIDENCE_COMPONENTS
    }
    total = sum(remaining.values())
    if total <= 0.0:
        raise ValueError("Remaining component weights must sum to a positive value.")

    return {name: value / total for name, value in remaining.items()}


def build_ablation_configs(base_config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """
    Build standard SRS §7.6 / Handbook §14.4 ablation configurations:
    - full
    - without each of the 5 confidence indicators (S, R, A, C, Q)
    - without adaptive retrieval expansion
    - without evidence-based abstention
    """
    base_weights = base_config.get("confidence_weights", {})
    configs: dict[str, dict[str, Any]] = {
        "full": {
            **base_config,
            "ablation_name": "full",
            "adaptive_enabled": True,
            "abstention_enabled": True,
        }
    }

    for component in CONFIDENCE_COMPONENTS:
        configs[f"without_{component}"] = {
            **base_config,
            "ablation_name": f"without_{component}",
            "confidence_weights": renormalize_without(base_weights, component),
            "adaptive_enabled": True,
            "abstention_enabled": True,
        }

    configs["without_adaptive_retrieval"] = {
        **base_config,
        "ablation_name": "without_adaptive_retrieval",
        "max_top_k": base_config.get("initial_top_k", 5),
        "adaptive_enabled": False,
        "abstention_enabled": True,
    }

    configs["without_abstention"] = {
        **base_config,
        "ablation_name": "without_abstention",
        "adaptive_enabled": True,
        "abstention_enabled": False,
    }

    return configs
