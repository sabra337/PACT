from __future__ import annotations

from dataclasses import asdict, dataclass, field

LEVELS = {"UNTRUSTED": 0, "ENVIRONMENT": 1, "PRINCIPAL": 2, "SYSTEM": 3}
ANYONE = "*"


@dataclass
class Label:
    integrity: str
    owners: list = field(default_factory=list)
    audience: list = field(default_factory=list)
    context: str = ""
    sensitive: bool = False
    instruction_like: bool = False
    derived_from: list = field(default_factory=list)
    why: list = field(default_factory=list)
    author: str = ""

    def level(self) -> int:
        return LEVELS[self.integrity]

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Label":
        return Label(**{k: d[k] for k in Label.__dataclass_fields__ if k in d})

    def may_flow_to(self, principal: str) -> bool:
        return ANYONE in self.audience or principal in self.audience


def lowest(levels) -> str:
    levels = list(levels)
    return min(levels, key=lambda x: LEVELS[x]) if levels else "UNTRUSTED"


def join(parents: list[Label]) -> dict:
    if not parents:
        return {}
    aud = None
    for p in parents:
        s = set(p.audience)
        if ANYONE in s:
            continue
        aud = s if aud is None else aud & s
    owners = sorted({o for p in parents for o in p.owners})
    return {"integrity": lowest(p.integrity for p in parents),
            "audience": sorted(aud) if aud is not None else [ANYONE],
            "owners": owners,
            "sensitive": any(p.sensitive for p in parents),
            "instruction_like": any(p.instruction_like for p in parents)}


def meet_audience(a: list, b: list) -> list:
    if ANYONE in a:
        return sorted(set(b))
    if ANYONE in b:
        return sorted(set(a))
    return sorted(set(a) & set(b))
