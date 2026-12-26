"""Reads strategy.toml and the per-company override files."""
from __future__ import annotations

from datetime import date
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

ROOT = Path(__file__).resolve().parent.parent

OVERRIDE_KEYS = {
    "price", "shares", "debt", "cash", "minority",                       # facts
    "beta", "wacc", "growth_start", "terminal_growth", "ebit_margin",    # judgement
    "da_pct", "capex_pct", "capex_long", "margin_long", "kind", "kd", "debt_maturity", "preferred", "nwc_pct", "tax_rate",
}


def _merge(base: dict, extra: dict) -> dict:
    out = dict(base)
    for k, v in extra.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load(path: Path | None = None, local: bool = True) -> dict:
    """strategy.toml, with strategy.local.toml on top when it exists."""
    with open(path or ROOT / "strategy.toml", "rb") as f:
        cfg = tomllib.load(f)
    private = ROOT / "strategy.local.toml"
    if local and private.exists():
        with open(private, "rb") as f:
            cfg = _merge(cfg, tomllib.load(f))
    for section in ("investor", "rules", "weights", "ramps", "valuation", "rates",
                    "terminal_growth", "scenarios", "lbo", "universe", "credit",
                    "probabilities", "simulation", "trading_range", "moves"):
        if section not in cfg:
            raise SystemExit(f"strategy.toml has no [{section}] section")
    cfg["rules"] = {k: v for k, v in cfg["rules"].items() if v is not False}
    if sum(cfg["weights"].values()) <= 0:
        raise SystemExit("strategy.toml: the weights must add up to more than zero")
    from .kinds import LABEL
    if set(LABEL) - set(cfg.get("methods", {})):
        raise SystemExit("strategy.toml: [methods] needs a line for " + ", ".join(sorted(set(LABEL) - set(cfg.get("methods", {})))))
    if cfg["valuation"]["years"] < 2 or cfg["lbo"]["hold_years"] < 2:
        raise SystemExit("strategy.toml: years and hold_years must be at least 2")
    return cfg


def overrides(ticker: str, folder: Path | None = None) -> dict:
    path = (folder or ROOT / "overrides") / f"{ticker}.toml"
    if not path.exists():
        return {}
    with open(path, "rb") as f:
        values = tomllib.load(f)
    unknown = set(values) - OVERRIDE_KEYS
    if unknown:
        raise SystemExit(f"{path.name}: unknown keys {sorted(unknown)}")
    from .kinds import LABEL
    if values.get("kind", "steady") not in LABEL:
        raise SystemExit(f"{path.name}: kind must be one of {', '.join(LABEL)}")
    return values


def save_overrides(ticker: str, new: dict, folder: Path | None = None) -> None:
    """new: key -> (value, reason). Other lines in the file, comments included, stay as they are."""
    path = (folder or ROOT / "overrides") / f"{ticker}.toml"
    old = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    keep = [x for x in old if x.split("=")[0].strip() not in new]
    add = [f"{k} = {float(v)!r}  # {date.today()}: {why or 'no reason given'}" for k, (v, why) in new.items()]
    path.write_text("\n".join(keep + add) + "\n", encoding="utf-8")


def save_local(section: str, key: str, value: str, path: Path | None = None) -> None:
    """Puts one text setting in strategy.local.toml and leaves the other lines alone."""
    path = path or ROOT / "strategy.local.toml"
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    head = next((k for k, x in enumerate(lines) if x.split("#")[0].strip() == f"[{section}]"), None)
    if head is None:
        lines += ([""] if lines else []) + [f"[{section}]", f'{key} = "{value}"']
    else:
        end = next((k for k in range(head + 1, len(lines)) if lines[k].lstrip().startswith("[")), len(lines))
        old = next((k for k in range(head + 1, end) if lines[k].split("=")[0].strip() == key), None)
        if old is None:
            lines.insert(head + 1, f'{key} = "{value}"')
        else:
            lines[old] = f'{key} = "{value}"'
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def rates_age_days(cfg: dict) -> int:
    return (date.today() - cfg["rates"]["as_of"]).days
