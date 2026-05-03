from .cao_variants import (
    CAOpp_Full,
    CAOpp_NoChaotic,
    CAOpp_NoOBL,
    CAOpp_NoLevy,
    CAOpp_NoElite,
    CAOpp_NoRestart,
    CAOpp_NoAutophagy,
)

ABLATION_VARIANTS = [
    ("CAOpp_Full",        CAOpp_Full),
    ("CAOpp_NoChaotic",   CAOpp_NoChaotic),
    ("CAOpp_NoOBL",       CAOpp_NoOBL),
    ("CAOpp_NoLevy",      CAOpp_NoLevy),
    ("CAOpp_NoElite",     CAOpp_NoElite),
    ("CAOpp_NoRestart",   CAOpp_NoRestart),
    ("CAOpp_NoAutophagy", CAOpp_NoAutophagy),
]

__all__ = [name for name, _ in ABLATION_VARIANTS] + ["ABLATION_VARIANTS"]
