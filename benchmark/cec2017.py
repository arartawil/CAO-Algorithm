"""
CEC2017 Benchmark Suite Loader (F1-F29)

Supports dimensions 10 and 30 via the `opfunu` library.
"""

from opfunu.cec_based import cec2017

FUNC_NAMES = {
    1: "Bent Cigar",
    2: "Sum Diff Powers",
    3: "Zakharov",
    4: "Rosenbrock",
    5: "Rastrigin",
    6: "Schaffer F6",
    7: "Lunacek Bi-Rastrigin",
    8: "Non-Cont Rastrigin",
    9: "Levy",
    10: "Schwefel",
    11: "HGBat",
    12: "Katsuura",
    13: "HappyCat",
    14: "Exp Griewank-Rosen",
    15: "Schaffer Expanded",
    16: "Hybrid 1",
    17: "Hybrid 2",
    18: "Hybrid 3",
    19: "Hybrid 4",
    20: "Hybrid 5",
    21: "Hybrid 6",
    22: "Composition 1",
    23: "Composition 2",
    24: "Composition 3",
    25: "Composition 4",
    26: "Composition 5",
    27: "Composition 6",
    28: "Composition 7",
    29: "Composition 8",
}

FUNC_TYPES = {
    **{i: "Unimodal" for i in range(1, 4)},
    **{i: "Multimodal" for i in range(4, 11)},
    **{i: "Hybrid" for i in range(11, 22)},
    **{i: "Composition" for i in range(22, 30)},
}


def load_cec2017(dim=30):
    """
    Load all 29 CEC2017 benchmark functions for a given dimensionality.

    Parameters
    ----------
    dim : int
        Problem dimension (typically 10 or 30).

    Returns
    -------
    funcs : dict
        Mapping from function ID (1-29) to a dict with keys:
        ``"func"`` (callable), ``"optimum"`` (float), ``"name"`` (str),
        ``"type"`` (str).
    """
    funcs = {}
    for fid in range(1, 30):
        cls = getattr(cec2017, f"F{fid}2017")
        obj = cls(ndim=dim)
        funcs[fid] = {
            "func": obj.evaluate,
            "optimum": obj.f_global,
            "name": FUNC_NAMES[fid],
            "type": FUNC_TYPES[fid],
        }
    return funcs
