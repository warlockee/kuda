"""Native code targets. Importing this module does not load torch or CUDA."""

AMPERE = (80, 86, 87)
ADA = (89,)
NATIVE_BF16 = (*AMPERE, *ADA)
SUPPORTED = (70, 75, *AMPERE, *ADA)
CAPABILITIES = tuple(divmod(sm, 10) for sm in SUPPORTED)


def parse_archs(spec):
    """Resolve an explicit build list, including the ampere, ada and all aliases."""
    aliases = {"ampere": AMPERE, "ada": ADA, "all": SUPPORTED}
    result = set()
    for raw in spec.split(","):
        item = raw.strip()
        if item in aliases:
            result.update(aliases[item])
            continue
        sm = item.removeprefix("sm_")
        if sm not in {str(i) for i in SUPPORTED}:
            raise ValueError(
                f"Unsupported target {raw!r}. Choose from {SUPPORTED}, ampere, ada or all"
            )
        result.add(int(sm))
    return sorted(result)
