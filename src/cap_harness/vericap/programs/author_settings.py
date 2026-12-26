"""Public model settings shared by registration and fresh author processes."""

ASTRA_MODEL = "gpt-6.3-astra"
AGY_MODEL = "gemini-helium"
AGY_DEVELOPMENT_EFFORT = "high"
FORMAL_EFFORT = "high"
DEVELOPMENT_EFFORT = FORMAL_EFFORT


def author_settings(planner: str, *, qualification: bool = False) -> dict[str, str]:
    """Select the model and effort without sending task or split identifiers."""
    kind = planner.partition("+")[0]
    if qualification:
        if kind not in {"v5-astra", "v5-exchange"}:
            raise ValueError("formal model qualification requires v5-astra or verified v5-exchange")
        return {"model": ASTRA_MODEL, "reasoning_effort": FORMAL_EFFORT}
    if kind in {"v5-astra","v5-codex","v5-codex-recovery"}:
        return {"model": ASTRA_MODEL, "reasoning_effort": DEVELOPMENT_EFFORT}
    if kind in {"v5-agy", "v5-agy-recovery"}:
        return {"model": AGY_MODEL, "effort": AGY_DEVELOPMENT_EFFORT}
    return {}
