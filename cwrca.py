"""cwrca.py -- shared utilities for service-desk ticket root-cause analysis.

Spine: Judea Pearl's Ladder of Causation (The Book of Why).
  Rung 1  Association     -> 01_associate.py      : what *co-occurs* with bad outcomes
  Rung 2  Intervention    -> 02_intervene.py       : what *causes* them (confounders removed)
  Rung 3  Counterfactual  -> 03_counterfactual.py  : what *would have* prevented a breach
  (opt.)  Discovery       -> 04_discover.py        : let the data sketch the DAG

This module only handles the un-glamorous 80%: loading a service-desk / PSA
report export, mapping its columns to canonical names, parsing dates/numbers,
and deriving the outcome flags every downstream script depends on. It is
source-agnostic: point config.yaml at whatever headers your export uses.

(The module name is historical -- it predates the tool being generalized off any
one ticketing system. Nothing in here is tied to a specific vendor.)
"""
from __future__ import annotations
import os
import warnings
import numpy as np
import pandas as pd

try:
    import yaml
except ImportError:  # pragma: no cover
    raise SystemExit("Missing dependency: pip install pyyaml")

CANONICAL = [
    "ticket_id", "company", "board", "ticket_type", "subtype", "item",
    "priority", "status", "source", "tech", "date_entered", "date_resolved",
    "date_closed", "sla_due", "config_item", "agreement", "actual_hours",
    "sla_status", "reopened",
]
DATE_FIELDS = ["date_entered", "date_resolved", "date_closed", "sla_due"]


# --------------------------------------------------------------------------- #
# config + IO
# --------------------------------------------------------------------------- #
def load_config(path="config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def ensure_outdir(path="outputs") -> str:
    os.makedirs(path, exist_ok=True)
    return path


def load_tickets(data_path: str, cfg: dict) -> pd.DataFrame:
    """Read a ticket export (.csv/.tsv/.xlsx), rename to canonical fields, parse types."""
    ext = os.path.splitext(data_path)[1].lower()
    if ext in (".xlsx", ".xlsm", ".xls"):
        raw = pd.read_excel(data_path)
    else:
        sep = "\t" if ext == ".tsv" else ","
        raw = pd.read_csv(data_path, sep=sep)

    raw.columns = [str(c).strip() for c in raw.columns]
    colmap = cfg.get("columns", {})
    # build {actual_csv_header -> canonical}
    rename = {}
    present = {c.lower(): c for c in raw.columns}
    for canon, header in colmap.items():
        if header is None:
            continue
        actual = present.get(str(header).lower())
        if actual is not None:
            rename[actual] = canon
    df = raw.rename(columns=rename)

    # keep canonical columns that exist; create missing optional ones as NA
    for canon in CANONICAL:
        if canon not in df.columns:
            df[canon] = np.nan
    df = df[[c for c in CANONICAL]].copy()

    for f in DATE_FIELDS:
        df[f] = pd.to_datetime(df[f], errors="coerce")
    df["actual_hours"] = pd.to_numeric(df["actual_hours"], errors="coerce")

    # tech field may hold "Primary, Secondary" -> take the primary resource
    df["tech"] = (
        df["tech"].astype("string").str.split(",").str[0].str.strip().fillna("Unassigned")
    )
    for c in ["company", "board", "ticket_type", "priority", "item", "config_item"]:
        df[c] = df[c].astype("string").fillna("(blank)")

    df.attrs["n_loaded"] = len(df)
    return df


# --------------------------------------------------------------------------- #
# outcomes
# --------------------------------------------------------------------------- #
def _business_hours_between(start: pd.Series, end: pd.Series, cfg_bh: dict) -> pd.Series:
    """Vectorized-ish business-hours delta in hours. Simple, calendar-day based."""
    sh, eh = cfg_bh.get("start", 8), cfg_bh.get("end", 17)
    workdays = set(cfg_bh.get("workdays", [0, 1, 2, 3, 4]))
    day_len = eh - sh
    out = np.full(len(start), np.nan)
    for i, (s, e) in enumerate(zip(start, end)):
        if pd.isna(s) or pd.isna(e) or e < s:
            continue
        total = 0.0
        cur = s
        while cur.date() <= e.date():
            if cur.weekday() in workdays:
                d_start = cur.replace(hour=sh, minute=0, second=0, microsecond=0)
                d_end = cur.replace(hour=eh, minute=0, second=0, microsecond=0)
                lo = max(d_start, s) if cur.date() == s.date() else d_start
                hi = min(d_end, e) if cur.date() == e.date() else d_end
                if hi > lo:
                    total += (hi - lo).total_seconds() / 3600.0
            cur = (cur + pd.Timedelta(days=1)).normalize()
            if total > day_len * 400:  # safety guard
                break
        out[i] = total
    return pd.Series(out, index=start.index)


def derive_outcomes(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    df = df.copy()
    oc = cfg.get("outcomes", {})

    # ---- resolution time -------------------------------------------------- #
    end = df["date_resolved"].fillna(df["date_closed"])
    bh = oc.get("business_hours", {})
    if bh.get("enabled"):
        df["resolution_hours"] = _business_hours_between(df["date_entered"], end, bh)
    else:
        df["resolution_hours"] = (end - df["date_entered"]).dt.total_seconds() / 3600.0
    df.loc[df["resolution_hours"] < 0, "resolution_hours"] = np.nan

    # ---- SLA breach ------------------------------------------------------- #
    sla = oc.get("sla", {})
    mode = sla.get("mode", "status")
    if mode == "status":
        vals = [str(v).lower() for v in sla.get("breach_values", [])]
        s = df["sla_status"].astype("string").str.lower().fillna("")
        df["breached_sla"] = s.apply(lambda x: any(v in x for v in vals)) if vals else False
    elif mode == "duration":
        thr = float(sla.get("threshold_hours", 48))
        df["breached_sla"] = df["resolution_hours"] > thr
    elif mode == "duedate":
        # breach = resolved/closed after the SLA due timestamp (resolve-by)
        df["breached_sla"] = (
            df["sla_due"].notna() & end.notna() & (end > df["sla_due"])
        )
    else:
        df["breached_sla"] = False
    df["breached_sla"] = df["breached_sla"].astype(bool)

    # ---- long resolution (within-priority outlier) ----------------------- #
    pct = float(oc.get("long_resolution", {}).get("percentile", 0.90))
    grp = df.groupby("priority")["resolution_hours"]
    thresh = grp.transform(lambda x: x.quantile(pct))
    df["long_resolution"] = (df["resolution_hours"] > thresh).fillna(False)

    # ---- reopened --------------------------------------------------------- #
    if df["reopened"].notna().any():
        df["reopened"] = (
            pd.to_numeric(df["reopened"], errors="coerce").fillna(0) > 0
        )
    else:
        df["reopened"] = False
    return df


def detect_repeats(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Flag chronic/recurring tickets: same key recurring within a time window.

    Repeat tickets are the single strongest Rung-1 RCA signal -- they say
    'this keeps coming back', which is the everyday meaning of 'root cause'.
    """
    df = df.copy()
    rc = cfg.get("repeat_tickets", {})
    key = rc.get("key", ["company", "config_item", "ticket_type"])
    key = [k for k in key if k in df.columns]
    window = pd.Timedelta(days=int(rc.get("window_days", 30)))

    df = df.sort_values("date_entered")
    df["is_repeat"] = False
    df["repeat_group"] = df[key].astype("string").agg(" | ".join, axis=1)
    for _, idx in df.groupby("repeat_group").groups.items():
        sub = df.loc[idx].sort_values("date_entered")
        prev = None
        flags = []
        for t in sub["date_entered"]:
            flags.append(prev is not None and pd.notna(t) and (t - prev) <= window)
            if pd.notna(t):
                prev = t
        df.loc[sub.index, "is_repeat"] = flags
    return df


# --------------------------------------------------------------------------- #
# modeling helper (shared by Rung 3 + discovery)
# --------------------------------------------------------------------------- #
def build_breach_model(df: pd.DataFrame, features: dict, outcome="breached_sla"):
    """Fit a regularized logistic model P(outcome | features).

    `features` = {"categorical": [...], "numeric": [...]}.
    Returns (pipeline, predict_fn) where predict_fn(frame)->prob array.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    cat = [c for c in features.get("categorical", []) if c in df.columns]
    num = [c for c in features.get("numeric", []) if c in df.columns]
    work = df.dropna(subset=[outcome]).copy()
    for c in num:
        work[c] = pd.to_numeric(work[c], errors="coerce").fillna(work[c].median())
    for c in cat:
        work[c] = work[c].astype("string").fillna("(blank)")

    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # older sklearn
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)
    pre = ColumnTransformer([("cat", ohe, cat), ("num", "passthrough", num)])
    pipe = Pipeline([("pre", pre),
                     ("clf", LogisticRegression(max_iter=2000, C=1.0))])
    pipe.fit(work[cat + num], work[outcome].astype(int))

    def predict(frame: pd.DataFrame) -> np.ndarray:
        f = frame.copy()
        for c in num:
            f[c] = pd.to_numeric(f[c], errors="coerce").fillna(work[c].median())
        for c in cat:
            f[c] = f[c].astype("string").fillna("(blank)")
        return pipe.predict_proba(f[cat + num])[:, 1]

    return pipe, predict, (cat, num)


def banner(title: str) -> str:
    line = "=" * max(8, len(title))
    return f"\n{line}\n{title}\n{line}"
