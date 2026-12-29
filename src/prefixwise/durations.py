"""Plain duration labels for offline reports. Measurements stay in nanoseconds."""


def duration(ns: int, *, minutes: bool = False) -> str:
    if not ns:
        return "0 ms"
    if ns < 1_000:
        return f"{ns} ns"
    if ns < 1_000_000:
        return f"{ns / 1_000:g} µs"
    if ns < 1_000_000_000:
        return f"{ns / 1_000_000:g} ms"
    ms = (ns + 500_000) // 1_000_000
    whole, rest = divmod(ms, 60_000) if minutes else (0, ms)
    seconds = f"{rest / 1_000:.3f}".rstrip("0").rstrip(".")
    return f"{whole}m {seconds}s" if whole else f"{seconds}s"
