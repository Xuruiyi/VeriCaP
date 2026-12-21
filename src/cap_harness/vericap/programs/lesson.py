"""Immutable per-episode guidance for the last segment of a rim transfer."""

from dataclasses import asdict, dataclass
import json


@dataclass(frozen=True)
class RimRule:
    version: str
    nominal_m: float
    adjusted_m: float
    min_drop_m: float
    max_drop_m: float

    def __post_init__(self):
        if (
            not self.version
            or not 0 <= self.adjusted_m <= self.nominal_m <= 0.015
            or not 0 <= self.min_drop_m <= self.max_drop_m <= 0.01
        ):
            raise ValueError("unsafe height or range")

    @classmethod
    def load(cls, text):
        return cls(**json.loads(text))

    def export(self):
        return json.dumps(asdict(self), sort_keys=True)

    def select(self, measured, *, constrained, closing):
        if self.adjusted_m == self.nominal_m:
            return self.nominal_m, "constant"
        if measured is None or not self.min_drop_m <= measured <= self.max_drop_m:
            return self.nominal_m, "unconfirmed slip"
        if constrained or closing:
            return self.nominal_m, "protected exit"
        return self.adjusted_m, "measured slip"
