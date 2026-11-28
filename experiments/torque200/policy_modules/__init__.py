"""Static Actor module declarations, available without a training runtime."""

from .registry import DEFAULT_POLICY_ID, LayerSpec, PolicySpec, list_policies, load_policy, parse_policy

__all__ = ["DEFAULT_POLICY_ID", "LayerSpec", "PolicySpec", "list_policies", "load_policy", "parse_policy"]
