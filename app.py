"""
Ask Your Spend: one-file Streamlit app.

Procurement managers type a question about their invoice spend and get a verified answer:
  * Data check agent   flags problems in the uploaded file (never changes data)
  * Approval queue     a named person approves or rejects every fix (and every "This looks wrong")
  * Cleaning step      applies approved fixes only, versioned, with a change log; raw file untouched
  * Question agent     a model (if an API key is set) or keyword + fuzzy matching reads the question
                       into a plan; pandas code computes every number
  * Verification agent recomputes every number independently; unverified answers are withheld
  * Excel              "See citations & calculation": source rows + live SUMIFS formulas

Run:  pip install -r requirements.txt  &&  streamlit run app.py
"""
from __future__ import annotations

import html
import io
import os
import re
import shutil


# =====================================================================================
#  ENGINE: schema
# =====================================================================================
# Load any customer invoice file into one standard shape, without changing any values.
#
# Thinking: customers export from different ERPs, so column names vary ("vendor",
# "invoice_date", "amt"...). We map known aliases to standard names, keep every
# value exactly as it was in the file, and give each row a `row` number equal to
# its line in the spreadsheet (header = line 1), so a reviewer can find it in Excel.
#
# Parsing is strict: a value that cannot be read as a number/date becomes NaN/NaT
# here and is reported by the data check as invalid. We never guess.

import hashlib
import re
from pathlib import Path

import pandas as pd

REQUIRED = ["invoice_id", "date", "supplier", "amount", "currency"]
OPTIONAL = ["category", "plant"]

ALIASES = {
    "invoice_id": ["invoice_id", "invoice id", "invoice_no", "invoice no", "invoice number",
                   "invoice_number", "inv_no", "inv no", "document_no", "doc no", "invoice"],
    "date": ["date", "invoice_date", "invoice date", "posting_date", "posting date", "doc_date", "bill_date"],
    "supplier": ["supplier", "vendor", "vendor_name", "vendor name", "supplier_name", "supplier name", "payee"],
    "category": ["category", "spend_category", "spend category", "commodity", "gl_category"],
    "plant": ["plant", "site", "location", "facility", "plant_name"],
    "amount": ["amount", "invoice_amount", "invoice amount", "amt", "value", "net_amount", "total"],
    "currency": ["currency", "curr", "currency_code", "ccy", "cur"],
}


class SchemaError(ValueError):
    pass


def _norm_col(c: str) -> str:
    return re.sub(r"\s+", " ", str(c).strip().lower().replace("-", "_"))


def map_columns(columns) -> dict:
    """Return {original_column: standard_name}. Raises if a required column is missing."""
    lookup = {}
    for std, names in ALIASES.items():
        for n in names:
            lookup[_norm_col(n)] = std
            lookup[_norm_col(n).replace(" ", "_")] = std
    mapping, used = {}, set()
    for c in columns:
        std = lookup.get(_norm_col(c)) or lookup.get(_norm_col(c).replace(" ", "_"))
        if std and std not in used:
            mapping[c] = std
            used.add(std)
    missing = [r for r in REQUIRED if r not in used]
    if missing:
        raise SchemaError(
            f"Could not find required column(s) {missing}. Columns in file: {list(columns)}. "
            "Add an alias in ays/schema.py ALIASES or rename the column.")
    return mapping


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_raw(path: str | Path) -> pd.DataFrame:
    """Read the file with every cell as text, exactly as stored."""
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xlsm", ".xls"):
        df = pd.read_excel(path, dtype=str, keep_default_na=False)
    else:
        df = pd.read_csv(path, dtype=str, keep_default_na=False, skipinitialspace=True)
    df = df.loc[~(df.apply(lambda r: "".join(map(str, r)).strip() == "", axis=1))]  # drop fully blank lines
    return df


def _parse_amount(s: str):
    """Strict: allow thousands commas, surrounding spaces and accounting brackets (1,500) = -1500.
    Anything else (letters, currency symbols) -> NaN, reported as invalid by the data check."""
    if s is None:
        return float("nan")
    t = str(s).strip()
    if t == "":
        return float("nan")
    neg = t.startswith("(") and t.endswith(")")
    t = t.strip("()").replace(",", "")
    try:
        v = float(t)
    except ValueError:
        return float("nan")
    return -v if neg else v


def load_invoices(path: str | Path) -> pd.DataFrame:
    """Standard columns + parsed helpers. Original text kept in *_raw columns."""
    raw = read_raw(path)
    mapping = map_columns(raw.columns)
    df = raw.rename(columns=mapping)[[c for c in REQUIRED + OPTIONAL if c in mapping.values()]].copy()
    for c in OPTIONAL:
        if c not in df.columns:
            df[c] = ""
    # spreadsheet line number: header is line 1, so first data row is line 2
    df.insert(0, "row", [int(i) + 2 for i in raw.index])
    for c in REQUIRED + OPTIONAL:
        df[c] = df[c].astype(str).str.strip()
    df["amount_raw"] = df["amount"]
    df["amount"] = df["amount_raw"].map(_parse_amount)
    df["date_raw"] = df["date"]
    df["date"] = pd.to_datetime(df["date_raw"], errors="coerce", format="mixed", dayfirst=False)
    df["currency"] = df["currency"].str.upper()
    return df.reset_index(drop=True)


# =====================================================================================
#  ENGINE: suppliers
# =====================================================================================
# Find the same supplier written different ways.
#
# Thinking: "Acme Packaging", "ACME Packaging Inc." and "Acme Packaging, Ltd" are one
# supplier to a procurement manager but three to a groupby. We
#   1. normalise: lowercase, strip accents and punctuation, drop leading "the" and
#      trailing legal suffixes (Inc, Co, Ltd, Pvt Ltd, LLC, GmbH...);
#   2. if two normalised names are identical -> same supplier, high confidence;
#   3. otherwise fuzzy-match what is left (difflib ratio) -> medium/low confidence.
# Nothing is renamed here; we only return clusters for a person to approve.

import re
import unicodedata
from difflib import SequenceMatcher

LEGAL_SUFFIXES = {
    "inc", "incorporated", "co", "company", "corp", "corporation", "ltd", "limited",
    "pvt", "private", "llc", "llp", "plc", "gmbh", "ag", "sa", "bv", "nv", "pty",
    "srl", "spa", "kg", "oy", "ab", "as", "pte",
}
HIGH, MEDIUM, LOW = "High", "Medium", "Low"
FUZZY_MEDIUM = 0.90   # e.g. "northline electricals" vs "northline electrical"
FUZZY_LOW = 0.82      # only if first word also matches


def normalise(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    s = s.lower().replace("&", " and ")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    tokens = s.split()
    if tokens and tokens[0] == "the":
        tokens = tokens[1:]
    while len(tokens) > 1 and tokens[-1] in LEGAL_SUFFIXES:
        tokens.pop()
    # "and co" / "& co" at the end
    while len(tokens) > 1 and tokens[-1] == "and":
        tokens.pop()
    return " ".join(tokens)


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def cluster_suppliers(names) -> dict:
    """Return {raw_name: cluster_key} plus match evidence.

    Output: (key_of, matches) where key_of maps each raw name to a cluster key and
    matches is a list of dicts describing each cluster with >1 raw spelling.
    """
    raw_names = sorted({str(n) for n in names if str(n).strip() and str(n).lower() != "nan"})
    norm = {n: normalise(n) for n in raw_names}
    parent = {n: n for n in raw_names}
    evidence = {}  # frozenset(pair) -> (confidence, score, reason)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i, a in enumerate(raw_names):
        for b in raw_names[i + 1:]:
            na, nb = norm[a], norm[b]
            if not na or not nb:
                continue
            if na == nb:
                union(a, b)
                evidence[frozenset((a, b))] = (HIGH, 1.0, "identical after removing case, punctuation and legal suffixes")
                continue
            score = similarity(na, nb)
            same_first = na.split()[0] == nb.split()[0]
            if score >= FUZZY_MEDIUM:
                union(a, b)
                evidence[frozenset((a, b))] = (MEDIUM, round(score, 2), f"names {score:.0%} similar after normalising")
            elif score >= FUZZY_LOW and same_first:
                union(a, b)
                evidence[frozenset((a, b))] = (LOW, round(score, 2), f"same first word, names {score:.0%} similar")

    groups = {}
    for n in raw_names:
        groups.setdefault(find(n), []).append(n)
    key_of, matches = {}, []
    for members in groups.values():
        key = norm[members[0]] or members[0].lower()
        for m in members:
            key_of[m] = key
        if len(members) > 1:
            pair_ev = [evidence[frozenset((a, b))] for i, a in enumerate(members)
                       for b in members[i + 1:] if frozenset((a, b)) in evidence]
            order = {HIGH: 0, MEDIUM: 1, LOW: 2}
            weakest = max(pair_ev, key=lambda e: order[e[0]])
            matches.append({"key": key, "members": members, "confidence": weakest[0],
                            "score": weakest[1], "reason": weakest[2]})
    return key_of, matches


# =====================================================================================
#  ENGINE: data_check
# =====================================================================================
# Data check agent: finds problems in any uploaded invoice file. It NEVER changes data.
#
# Every finding becomes an Issue on a review list with:
#   rows + the raw values, what probably happened, $ impact on total spend,
#   a suggested fix (machine-readable, so the cleaning step can apply it if approved),
#   a confidence level with a reason, and status = "pending".
#
# Impact definition (kept deliberately simple and consistent):
#   usd_impact = how much the NAIVE total (the amount column summed as if every row
#   were USD -- what a naive tool reports) changes if this one fix is approved on its
#   own. Impacts can overlap (e.g. a foreign-currency row that is also a duplicate),
#   so they are not strictly additive; the projected clean total is computed by
#   actually running the cleaning step, not by adding impacts.
#
# Thinking behind the rules is in comments next to each check.

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

VERSION = "data_check 0.1"

# Tunable thresholds (one place, so a customer can adjust them)
OUTLIER_RATIO = 5.0          # invoice >= 5x (or <= 1/5) the median of the supplier's other invoices
OUTLIER_MIN_PEERS = 2        # need at least 2 other invoices to judge "usual"
DECIMAL_SHIFT_TOLERANCE = 0.2  # amount / 10^k within the peers' range +/-20% => "extra zero" story
PERIOD_EDGE_DAYS = 7         # dates just outside the period are often cut-off timing, not errors
CATEGORY_DOMINANT_SHARE = 0.75
MOSTLY_EMPTY_SHARE = 0.5


@dataclass
class Issue:
    issue_id: str
    check: str
    title: str
    rows: list
    invoice_ids: list
    evidence: list
    what_probably_happened: str
    usd_impact: float | None
    impact_note: str
    suggested_fix: dict
    confidence: str
    confidence_reason: str
    status: str = "pending"
    decided_by: str | None = None
    decided_at: str | None = None
    decision_note: str | None = None
    param_overrides: dict = field(default_factory=dict)
    related_issues: list = field(default_factory=list)


# ---------------------------------------------------------------- helpers
def _usd(x):
    return None if x is None or pd.isna(x) else round(float(x), 2)


def _money(x):
    if x is None or pd.isna(x):
        return "unknown"
    sign = "-" if x < 0 else ""
    return f"{sign}${abs(x):,.0f}"


def _evidence(df, rows):
    cols = ["row", "invoice_id", "date_raw", "supplier", "category", "plant", "amount_raw", "currency"]
    sub = df[df["row"].isin(rows)][cols].rename(columns={"date_raw": "date", "amount_raw": "amount"})
    return sub.to_dict("records")


def load_fx(path) -> dict:
    if not path or not Path(path).exists():
        return {}
    fx = pd.read_csv(path, dtype={"currency": str})
    return {r.currency.upper(): {"units_per_usd": float(r.units_per_usd), "rate_date": str(r.rate_date),
                                 "source": str(r.source)} for r in fx.itertuples()}


def infer_period(dates: pd.Series):
    """If no period is given, assume the calendar quarter holding most invoices (flagged as inferred)."""
    d = dates.dropna()
    if d.empty:
        return None, None, "none (no valid dates)"
    q = d.dt.to_period("Q").mode().iloc[0]
    return q.start_time.normalize(), q.end_time.normalize(), f"inferred: calendar quarter {q} holds most invoices"


# ---------------------------------------------------------------- the agent
class DataCheck:
    def __init__(self, df: pd.DataFrame, period=None, fx=None):
        self.df = df
        self.fx = fx or {}
        self.issues: list[Issue] = []
        self._seq = {}
        if period:
            self.p_start, self.p_end = pd.Timestamp(period[0]), pd.Timestamp(period[1])
            self.period_source = "given by user"
        else:
            self.p_start, self.p_end, self.period_source = infer_period(df["date"])
        # supplier clusters: High/Medium matches are used as the "same supplier" key for
        # duplicate / outlier / category checks; Low matches are only flagged, not used.
        key_of, self.name_matches = cluster_suppliers(df["supplier"])
        strong = {m["key"]: m for m in self.name_matches if m["confidence"] in (HIGH, MEDIUM)}
        def key(n):
            k = key_of.get(n)
            if k is None:
                return None
            if k in strong:
                return k
            return n.strip().lower()  # weak/no cluster -> keep spelling distinct
        self.df = df.assign(supplier_key=df["supplier"].map(key))
        self.naive_total = float(df["amount"].sum(skipna=True))
        self.exact_dup_extras: set[int] = set()

    def _id(self, prefix):
        self._seq[prefix] = self._seq.get(prefix, 0) + 1
        return f"{prefix}-{self._seq[prefix]:02d}"

    def add(self, prefix, **kw):
        rows = sorted(int(r) for r in kw["rows"])
        ids = self.df[self.df["row"].isin(rows)]["invoice_id"].tolist()
        self.issues.append(Issue(issue_id=self._id(prefix), rows=rows, invoice_ids=ids,
                                 evidence=_evidence(self.df, rows), **{k: v for k, v in kw.items() if k != "rows"}))

    # 1 ------------------------------------------------------------ duplicates by invoice id
    def check_duplicate_ids(self):
        """Same invoice id more than once.
        Identical rows -> almost certainly a double export/upload (High).
        Same id, same supplier, different amount/date -> revised or re-sent invoice (Low: which copy is right?).
        Same id, different suppliers -> numbering collision between suppliers, usually fine (Low)."""
        df = self.df[self.df["invoice_id"] != ""]
        fields = ["supplier_key", "date_raw", "amount_raw", "currency", "category", "plant"]
        for inv, g in df.groupby("invoice_id", sort=False):
            if len(g) < 2:
                continue
            g = g.sort_values("row")
            first, extras = g.iloc[0], g.iloc[1:]
            if (g[fields].nunique(dropna=False) == 1).all():
                self.exact_dup_extras.update(extras["row"])
                self.add("DUP", check="duplicate_invoice_id",
                         title=f"Invoice {inv} appears {len(g)} times with identical details",
                         rows=g["row"],
                         what_probably_happened="The same invoice was exported or uploaded twice. Every field matches, "
                                                "so this is very unlikely to be two real purchases.",
                         usd_impact=_usd(-extras["amount"].sum()),
                         impact_note=f"{first['supplier']} is overstated by {_money(extras['amount'].sum())}.",
                         suggested_fix={"action": "exclude_rows", "params": {"rows": extras["row"].tolist()},
                                        "description": f"Keep row {first['row']}, exclude the copy(ies) "
                                                       f"{extras['row'].tolist()} from spend."},
                         confidence=HIGH, confidence_reason="All fields identical, including invoice id.")
            elif g["supplier_key"].nunique() > 1:
                self.add("DUP", check="duplicate_invoice_id",
                         title=f"Invoice number {inv} used by {g['supplier_key'].nunique()} different suppliers",
                         rows=g["row"],
                         what_probably_happened="Different suppliers can use the same invoice numbering. "
                                                "Probably two genuine invoices, but duplicate checks keyed on id alone would be wrong.",
                         usd_impact=0.0, impact_note="No change if confirmed as separate invoices.",
                         suggested_fix={"action": "confirm", "params": {},
                                        "description": "Confirm these are separate invoices (no data change)."},
                         confidence=LOW, confidence_reason="Shared numbers across suppliers are common and usually legitimate.")
            else:
                self.add("DUP", check="duplicate_invoice_id",
                         title=f"Invoice {inv} appears {len(g)} times with different details",
                         rows=g["row"],
                         what_probably_happened="Same supplier and invoice number but the amount/date/other fields differ: "
                                                "likely a revised or re-sent invoice, so only one copy should count.",
                         usd_impact=_usd(-extras["amount"].sum()),
                         impact_note="Impact assumes the first copy is the valid one; the reviewer should pick the right copy.",
                         suggested_fix={"action": "exclude_rows", "params": {"rows": extras["row"].tolist()},
                                        "description": f"Exclude the later copy(ies) {extras['row'].tolist()} "
                                                       f"(override 'rows' to keep a different copy)."},
                         confidence=LOW, confidence_reason="We cannot tell which version is correct from the file alone.")

    # 2 ------------------------------------------------------------ same supplier + date + amount
    def check_duplicate_sda(self):
        """Different invoice ids but same supplier, date, amount and currency: possible double billing.
        Medium, because recurring services (e.g. daily freight runs at a fixed rate) can genuinely repeat."""
        df = self.df[~self.df["row"].isin(self.exact_dup_extras) & self.df["amount"].notna() & self.df["date"].notna()]
        for _, g in df.groupby(["supplier_key", "date", "amount", "currency"], sort=False):
            g = g.drop_duplicates("invoice_id").sort_values("row")
            if len(g) < 2:
                continue
            first, extras = g.iloc[0], g.iloc[1:]
            self.add("DUP", check="duplicate_supplier_date_amount",
                     title=f"{first['supplier']}: {len(g)} invoices on {first['date'].date()} for the same amount "
                           f"({first['amount_raw']} {first['currency']})",
                     rows=g["row"],
                     what_probably_happened="Different invoice numbers, but same supplier, date and amount. Possibly "
                                            "the supplier billed twice or the invoice was re-keyed with a new number.",
                     usd_impact=_usd(-extras["amount"].sum()),
                     impact_note=f"If a duplicate, {first['supplier']} is overstated by {_money(extras['amount'].sum())}.",
                     suggested_fix={"action": "exclude_rows", "params": {"rows": extras["row"].tolist()},
                                    "description": f"Exclude {extras['row'].tolist()} after checking with AP/the PO."},
                     confidence=MEDIUM,
                     confidence_reason="Exact match on supplier, date and amount, but repeat services can be genuine.")

    # 3 ------------------------------------------------------------ supplier spelled different ways
    def check_supplier_names(self):
        """Pick the spelling used on most invoices (tie -> more spend) as the canonical name."""
        for m in self.name_matches:
            sub = self.df[self.df["supplier"].isin(m["members"])]
            stats = sub.groupby("supplier").agg(n=("row", "size"), spend=("amount", "sum"))
            canonical = stats.sort_values(["n", "spend"], ascending=False).index[0]
            others = sub[sub["supplier"] != canonical]
            before = stats.loc[canonical, "spend"]
            after = sub["amount"].sum()
            self.add("NAME", check="supplier_name_variant",
                     title=f"Same supplier written {len(m['members'])} ways: " + " / ".join(f'"{x}"' for x in m["members"]),
                     rows=sub["row"],
                     what_probably_happened="Different people or systems typed the supplier name differently. "
                                            "Grouping by name splits one supplier's spend into pieces.",
                     usd_impact=0.0,
                     impact_note=f"Total spend unchanged. '{canonical}' supplier total goes from {_money(before)} "
                                 f"to {_money(after)}; supplier rankings and concentration change.",
                     suggested_fix={"action": "set_supplier",
                                    "params": {"rows": others["row"].tolist(), "value": canonical},
                                    "description": f"Rename {sorted(set(others['supplier']))} to '{canonical}' "
                                                   f"and remember this alias for future uploads."},
                     confidence=m["confidence"], confidence_reason=m["reason"])

    # 4 ------------------------------------------------------------ non-USD currency
    def check_currency(self):
        """One issue per foreign currency. The issue is certain; the RATE is the judgment call
        (which rate, which date), so the rate comes from a config file and must be confirmed."""
        valid = self.df["currency"].str.fullmatch(r"[A-Z]{3}")
        foreign = self.df[valid & (self.df["currency"] != "USD")]
        for cur, g in foreign.groupby("currency"):
            rate = self.fx.get(cur)
            if rate:
                converted = g["amount"].sum() / rate["units_per_usd"]
                impact = converted - g["amount"].sum()
                note = (f"Counted as dollars, these rows add {_money(g['amount'].sum())}; converted at "
                        f"{rate['units_per_usd']} {cur}/USD they are about {_money(converted)}. Rate source: {rate['source']}.")
                conf, reason = HIGH, (f"Currency is explicitly {cur}. The rate ({rate['units_per_usd']} as of "
                                      f"{rate['rate_date']}) still needs finance's confirmation.")
                params = {"rows": g["row"].tolist(), "currency": cur, "units_per_usd": rate["units_per_usd"],
                          "rate_date": rate["rate_date"], "rate_source": rate["source"]}
            else:
                impact, note = None, f"No rate for {cur} in config/fx_rates.csv; impact unknown until a rate is given."
                conf, reason = HIGH, f"Currency is explicitly {cur}; reviewer must supply the rate."
                params = {"rows": g["row"].tolist(), "currency": cur, "units_per_usd": None,
                          "rate_date": None, "rate_source": None}
            self.add("FX", check="non_usd_currency",
                     title=f"{len(g)} invoice(s) in {cur}, not USD",
                     rows=g["row"],
                     what_probably_happened=f"These invoices are billed in {cur}. A tool that sums the amount column "
                                            f"treats them as dollars.",
                     usd_impact=_usd(impact), impact_note=note,
                     suggested_fix={"action": "convert_currency", "params": params,
                                    "description": f"Convert {cur} to USD at the approved rate (override "
                                                   f"'units_per_usd' if finance uses a different one)."},
                     confidence=conf, confidence_reason=reason)

    # 5 ------------------------------------------------------------ negative amounts
    def check_negative(self):
        """Negative amounts are usually credit notes (returns, rebates). Keeping them in spend gives
        NET spend, which is what most procurement managers mean; so the default fix tags, not deletes."""
        neg = self.df[self.df["amount"] < 0]
        for _, r in neg.iterrows():
            same_sup = self.df[(self.df["supplier_key"] == r["supplier_key"]) & (self.df["row"] != r["row"])]
            match = same_sup[same_sup["amount"].round(2) == round(-r["amount"], 2)]
            rows = [r["row"]]
            if len(match):
                m = match.iloc[0]
                rows.append(m["row"])
                story = (f"Exactly reverses invoice {m['invoice_id']} (row {m['row']}): "
                         f"likely a cancellation or full credit.")
                linked = [i.issue_id for i in self.issues if m["row"] in i.rows]
                if linked:
                    story += (f" That invoice is also flagged in {', '.join(linked)}: this credit may be the supplier "
                              f"cancelling that problem, so don't correct it twice.")
            else:
                story = ("Negative amount with no matching invoice: likely a partial credit note, return or rebate. "
                         "Less likely, a sign error in the export.")
            self.add("NEG", check="negative_amount",
                     title=f"Negative amount on {r['invoice_id']} ({r['supplier']}, {r['amount_raw']} {r['currency']})",
                     rows=rows, what_probably_happened=story,
                     usd_impact=0.0,
                     impact_note=f"Kept as a credit, net spend already includes {_money(r['amount'])}. If you report "
                                 f"gross spend instead, total rises by {_money(-r['amount'])}.",
                     suggested_fix={"action": "tag_credit_note", "params": {"rows": [int(r["row"])]},
                                    "description": "Tag as credit note and keep it in net spend; answers will mention it."},
                     confidence=MEDIUM,
                     confidence_reason="Negative invoices are usually credits, but the file has no document-type column to confirm.")

    # 6 ------------------------------------------------------------ outliers vs supplier's usual invoices
    def check_outliers(self):
        """Compare each invoice with the MEDIAN of the same supplier's OTHER invoices (same currency).
        Median, because one bad value would drag a mean. Leave-one-out, so the outlier doesn't hide itself.
        If dividing by 10/100/1000 lands it inside the supplier's normal range, the likely story is an
        extra zero (or a missing one, for tiny invoices). We never invent a corrected amount otherwise."""
        base = self.df[~self.df["row"].isin(self.exact_dup_extras) & (self.df["amount"] > 0)]
        for (sk, cur), g in base.groupby(["supplier_key", "currency"]):
            if len(g) < OUTLIER_MIN_PEERS + 1:
                continue
            for _, r in g.iterrows():
                peers = g[g["row"] != r["row"]]["amount"]
                med = peers.median()
                ratio = r["amount"] / med
                if OUTLIER_RATIO > ratio > 1 / OUTLIER_RATIO:
                    continue
                lo, hi = peers.min() * (1 - DECIMAL_SHIFT_TOLERANCE), peers.max() * (1 + DECIMAL_SHIFT_TOLERANCE)
                shift = None
                for k in (1, 2, 3):
                    cand = r["amount"] / 10 ** k if ratio > 1 else r["amount"] * 10 ** k
                    if lo <= cand <= hi:
                        shift = (k, cand)
                        break
                direction = "higher" if ratio > 1 else "lower"
                times = ratio if ratio > 1 else 1 / ratio  # "10x lower" reads better than "0.1x lower"
                rng = f"{_money(peers.min())}–{_money(peers.max())}"
                if shift:
                    k, cand = shift
                    zeros = "zero" if k == 1 else "zeros"
                    story = (f"{times:.1f}x {direction} than this supplier's usual invoice (median {_money(med)}, "
                             f"range {rng} across {len(peers)} others). {'Removing' if ratio > 1 else 'Adding'} "
                             f"{k} {zeros} gives {_money(cand)}, which fits the usual range: likely a typing error. "
                             + ("Could also be a genuine one-off (bulk order, annual contract)." if ratio > 1 else
                                "Could also be a genuine small order or a partial invoice."))
                    fix = {"action": "set_amount", "params": {"row": int(r["row"]), "value": round(cand, 2)},
                           "description": f"Correct amount to {cand:,.2f} ONLY after checking the source invoice / PO."}
                    impact = cand - r["amount"]
                    conf = MEDIUM if len(peers) >= 3 else LOW
                    reason = (f"Strong pattern ({k} {zeros} off, fits range) but the true amount needs the source "
                              f"document" + ("" if len(peers) >= 3 else "; only 2 comparison invoices") + ".")
                else:
                    story = (f"{times:.1f}x {direction} than this supplier's usual invoice (median {_money(med)}, "
                             f"range {rng} across {len(peers)} others). No simple typing pattern explains it.")
                    fix = {"action": "set_amount", "params": {"row": int(r["row"]), "value": None},
                           "description": "Check against the PO / goods receipt. If wrong, approve with the correct "
                                          "amount as 'value'; if genuine, reject this fix (no change)."}
                    impact = None
                    conf = LOW if len(peers) < 3 else MEDIUM
                    reason = "Clearly unusual for this supplier, but the file can't tell us whether it is wrong."
                self.add("OUT", check="amount_outlier",
                         title=f"{r['invoice_id']} ({r['supplier']}) is {times:.1f}x {direction} than usual: "
                               f"{r['amount_raw']} {cur}",
                         rows=[r["row"]], what_probably_happened=story, usd_impact=_usd(impact),
                         impact_note=(f"{r['supplier']} total changes by {_money(impact)} if corrected."
                                      if impact is not None else
                                      f"If this should be a typical invoice (~{_money(med)}), total is overstated by "
                                      f"about {_money(r['amount'] - med)}."),
                         suggested_fix=fix, confidence=conf, confidence_reason=reason)

    # 7 ------------------------------------------------------------ dates outside the period
    def check_dates(self):
        """Just outside the period (<= 7 days) is often cut-off timing (invoice vs posting date): Medium.
        Far outside usually means the wrong extract or a typo in the year: High."""
        if self.p_start is None:
            return
        d = self.df[self.df["date"].notna()]
        out = d[(d["date"] < self.p_start) | (d["date"] > self.p_end)]
        if out.empty:
            return
        gap = out["date"].apply(lambda x: (self.p_start - x).days if x < self.p_start else (x - self.p_end).days)
        period_txt = f"{self.p_start.date()} to {self.p_end.date()} ({self.period_source})"
        for near, g in out.groupby(gap <= PERIOD_EDGE_DAYS):
            self.add("DATE", check="date_outside_period",
                     title=f"{len(g)} invoice(s) dated {'just ' if near else ''}outside the period {period_txt}",
                     rows=g["row"],
                     what_probably_happened=("Within a week of the period edge: probably cut-off timing (invoice date vs "
                                             "posting date) rather than an error." if near else
                                             "Well outside the period: wrong extract, or a typo in the year/month."),
                     usd_impact=_usd(-g["amount"].sum()),
                     impact_note=f"Excluding them reduces period spend by {_money(g['amount'].sum())}.",
                     suggested_fix={"action": "exclude_rows", "params": {"rows": g["row"].tolist()},
                                    "description": "Exclude from this period's spend (they stay in the file, flagged)."},
                     confidence=MEDIUM if near else HIGH,
                     confidence_reason=("Close to the boundary; your cut-off rule decides." if near
                                        else "Dates are far from the period being analysed."))

    # 8 ------------------------------------------------------------ missing / invalid values
    def check_missing(self):
        """Missing vs invalid are both reported. Suggested values are only offered when the supplier's
        other invoices make them obvious (e.g. always USD, always one category); otherwise a person types it."""
        df = self.df
        checks = {
            "invoice_id": (df["invoice_id"] == "", None),
            "supplier": (df["supplier"] == "", None),
            "date": (df["date_raw"] == "", df["date"].isna() & (df["date_raw"] != "")),
            "amount": (df["amount_raw"] == "", df["amount"].isna() & (df["amount_raw"] != "")),
            "currency": (df["currency"] == "", ~df["currency"].str.fullmatch(r"[A-Z]{3}") & (df["currency"] != "")),
            "category": (df["category"] == "", None),
            "plant": (df["plant"] == "", None),
        }
        for col, (missing, invalid) in checks.items():
            for kind, mask in (("missing", missing), ("invalid", invalid)):
                if mask is None or not mask.any():
                    continue
                bad = df[mask]
                if kind == "missing" and col in ("category", "plant", "invoice_id") and mask.mean() > MOSTLY_EMPTY_SHARE:
                    self.add("MISS", check="missing_value",
                             title=f"Column '{col}' is empty on {mask.sum()} of {len(df)} rows",
                             rows=bad["row"],
                             what_probably_happened=f"The export probably didn't include {col} for most rows.",
                             usd_impact=0.0, impact_note=f"Totals unaffected; questions split by {col} can't be answered.",
                             suggested_fix={"action": "confirm", "params": {},
                                            "description": f"Re-export with {col}, or accept that {col} splits are unavailable."},
                             confidence=HIGH, confidence_reason="Directly observed.")
                    continue
                for _, r in bad.iterrows():
                    self._missing_row(col, kind, r)

    def _missing_row(self, col, kind, r):
        df = self.df
        raw_val = {"date": r["date_raw"], "amount": r["amount_raw"]}.get(col, r.get(col, ""))
        peers = df[(df["supplier_key"] == r["supplier_key"]) & (df["row"] != r["row"])] if r["supplier"] else df.iloc[0:0]
        fix_value, conf, reason = None, HIGH, "Directly observed in the file."
        action = {"invoice_id": "set_invoice_id", "supplier": "set_supplier", "date": "set_date",
                  "amount": "set_amount", "currency": "set_currency", "category": "set_category",
                  "plant": "set_plant"}[col]
        if col in ("currency", "category", "plant") and len(peers):
            vals = peers[col][peers[col] != ""]
            if vals.nunique() == 1:
                fix_value = vals.iloc[0]
        impact, note = 0.0, "Total unaffected."
        if col == "amount":
            impact, note = None, "Not counted in the naive total, so spend is understated by an unknown amount."
        elif col == "date":
            note = "Row can't be placed in a period or month; period answers will exclude it until fixed."
        elif col == "currency":
            note = ("Naive total already counts it as USD." +
                    (f" All other invoices from this supplier are {fix_value}." if fix_value else ""))
        elif col == "supplier":
            note = f"{_money(r['amount'])} of spend has no supplier; supplier rankings will miss it."
        params = {"row": int(r["row"]), "value": fix_value}
        if col in ("currency", "category", "plant"):
            params = {"rows": [int(r["row"])], "value": fix_value}
        desc = (f"Set {col} to '{fix_value}' (same as this supplier's other invoices)." if fix_value
                else f"Enter the correct {col} from the source document when approving.")
        story = (f"The {col} field is empty." if kind == "missing"
                 else f"The {col} value '{raw_val}' can't be read as a valid {col}.")
        self.add("MISS" if kind == "missing" else "INV", check=f"{kind}_value",
                 title=f"{kind.capitalize()} {col} on row {r['row']} ({r['invoice_id'] or 'no invoice id'})",
                 rows=[r["row"]], what_probably_happened=story, usd_impact=impact, impact_note=note,
                 suggested_fix={"action": action, "params": params, "description": desc},
                 confidence=MEDIUM if fix_value else conf,
                 confidence_reason=("Suggested value inferred from this supplier's other invoices." if fix_value else reason))

    # 9 ------------------------------------------------------------ supplier under several categories
    def check_supplier_categories(self):
        """A supplier under 2+ categories is either a coding error or a genuine multi-category supplier
        (distributors often are). Suggest recoding only if one category clearly dominates."""
        df = self.df[(self.df["category"] != "") & self.df["supplier_key"].notna()]
        for sk, g in df.groupby("supplier_key"):
            cats = g["category"].value_counts()
            if len(cats) < 2:
                continue
            top, share = cats.index[0], cats.iloc[0] / cats.sum()
            minority = g[g["category"] != top]
            name = g["supplier"].mode().iloc[0]
            split = ", ".join(f"{c} ({n})" for c, n in cats.items())
            if share >= CATEGORY_DOMINANT_SHARE and len(g) >= 3:
                fix = {"action": "set_category", "params": {"rows": minority["row"].tolist(), "value": top},
                       "description": f"Recode {minority['row'].tolist()} to '{top}', if these were coding errors."}
                conf, reason = MEDIUM, f"'{top}' covers {share:.0%} of this supplier's invoices."
                story = "Most invoices sit in one category; the others are probably coding errors."
            else:
                fix = {"action": "confirm", "params": {}, "description": "Confirm the supplier really serves several categories."}
                conf, reason = LOW, "No category clearly dominates; may well be genuine."
                story = "Could be a genuine multi-category supplier (e.g. a distributor) or inconsistent coding."
            self.add("CAT", check="supplier_multiple_categories",
                     title=f"{name} appears under {len(cats)} categories: {split}",
                     rows=g["row"], what_probably_happened=story, usd_impact=0.0,
                     impact_note=f"Total unchanged; {_money(minority['amount'].sum())} moves between category totals if recoded.",
                     suggested_fix=fix, confidence=conf, confidence_reason=reason)

    # ------------------------------------------------------------ run
    def run(self) -> list[Issue]:
        self.check_duplicate_ids()     # first: other checks ignore exact duplicate copies
        self.check_duplicate_sda()
        self.check_supplier_names()
        self.check_currency()
        self.check_negative()
        self.check_outliers()
        self.check_dates()
        self.check_missing()
        self.check_supplier_categories()
        # Issues that share rows interact (e.g. a credit note that cancels a double-billed invoice):
        # approving both could correct the same problem twice, so each issue lists its neighbours.
        for i in self.issues:
            i.related_issues = [j.issue_id for j in self.issues if j is not i and set(i.rows) & set(j.rows)]
        # Biggest known $ impact first; unknown impacts are ranked by the money on the rows involved.
        amt = self.df.set_index("row")["amount"].abs()
        def weight(i):
            return abs(i.usd_impact) if i.usd_impact is not None else float(amt.reindex(i.rows).sum(skipna=True))
        self.issues.sort(key=lambda i: (-weight(i), i.issue_id))
        return self.issues


CHECKS_RUN = ["duplicate_invoice_id", "duplicate_supplier_date_amount", "supplier_name_variant",
              "non_usd_currency", "negative_amount", "amount_outlier", "date_outside_period",
              "missing_value", "invalid_value", "supplier_multiple_categories"]


def run_data_check(path, period=None, fx_path=None, fx=None) -> dict:
    df = load_invoices(path)
    agent = DataCheck(df, period=period, fx=fx if fx is not None else load_fx(fx_path))
    issues = agent.run()
    return {
        "dataset": Path(path).stem,
        "raw_file": str(Path(path).name),
        "raw_sha256": file_sha256(path),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generated_by": VERSION,
        "row_count": int(len(df)),
        "period": {"start": str(agent.p_start.date()) if agent.p_start is not None else None,
                   "end": str(agent.p_end.date()) if agent.p_end is not None else None,
                   "source": agent.period_source},
        "naive_total": round(agent.naive_total, 2),
        "impact_definition": "usd_impact = change to the naive total (amount column summed as if all USD) if this fix "
                             "alone is approved. Impacts can overlap; they are not strictly additive.",
        "checks_run": CHECKS_RUN,
        "checks_with_no_findings": sorted(set(CHECKS_RUN) - {i.check for i in issues}),
        "issues": [asdict(i) for i in issues],
    }


def save_review_list(review: dict, out_dir) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jpath = out_dir / "review_list.json"
    jpath.write_text(json.dumps(review, indent=2, default=str))
    cpath = out_dir / "review_list.csv"
    export_review_csv(review, cpath)
    return jpath, cpath


def export_review_csv(review: dict, path):
    rows = []
    for i in review["issues"]:
        rows.append({
            "issue_id": i["issue_id"], "status": i["status"], "check": i["check"], "title": i["title"],
            "rows": ", ".join(map(str, i["rows"])), "invoice_ids": ", ".join(i["invoice_ids"]),
            "what_probably_happened": i["what_probably_happened"],
            "usd_impact_on_naive_total": i["usd_impact"], "impact_note": i["impact_note"],
            "suggested_fix": i["suggested_fix"]["description"], "fix_action": i["suggested_fix"]["action"],
            "fix_params": json.dumps({**i["suggested_fix"]["params"], **i.get("param_overrides", {})}),
            "confidence": i["confidence"], "confidence_reason": i["confidence_reason"],
            "related_issues": ", ".join(i.get("related_issues", [])),
            "decided_by": i["decided_by"], "decided_at": i["decided_at"], "decision_note": i["decision_note"],
        })
    pd.DataFrame(rows).to_csv(path, index=False)


# =====================================================================================
#  ENGINE: review
# =====================================================================================
# Human review of the issue list: approve or reject each suggested fix.
#
# Thinking: this is the only place a decision is made, and it is always a named person.
# Every decision is stamped with who and when (UTC) and appended to a history, so a
# changed mind is visible rather than overwritten. A fix that needs information the
# file can't provide (an FX rate, a corrected amount) cannot be approved without it.
#
# Usage:
#   python -m ays.review list    REVIEW_JSON
#   python -m ays.review approve REVIEW_JSON FX-01 --by "Priya (Finance)" --param units_per_usd=87.9 --note "Sept month-end rate"
#   python -m ays.review reject  REVIEW_JSON OUT-01 --by "Priya" --note "Confirmed bulk order, PO 4471"

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

REQUIRED_PARAMS = {"set_amount": ["value"], "set_supplier": ["value"], "set_date": ["value"],
                   "set_currency": ["value"], "set_category": ["value"], "set_plant": ["value"],
                   "set_invoice_id": ["value"], "convert_currency": ["units_per_usd"]}


class ReviewError(ValueError):
    pass


def _parse_param(s: str):
    k, _, v = s.partition("=")
    if not k or not _:
        raise ReviewError(f"--param must look like key=value, got '{s}'")
    try:
        return k, json.loads(v)
    except json.JSONDecodeError:
        return k, v


def load_review(path) -> dict:
    return json.loads(Path(path).read_text())


def save_review(review: dict, path):
    path = Path(path)
    path.write_text(json.dumps(review, indent=2, default=str))
    export_review_csv(review, path.with_suffix(".csv"))


def decide(review: dict, issue_id: str, decision: str, by: str, params: dict | None = None,
           note: str | None = None, now: str | None = None) -> dict:
    if decision not in ("approved", "rejected"):
        raise ReviewError("decision must be 'approved' or 'rejected'")
    if not by or not by.strip():
        raise ReviewError("A named reviewer (--by) is required for every decision.")
    issue = next((i for i in review["issues"] if i["issue_id"] == issue_id), None)
    if issue is None:
        raise ReviewError(f"No issue {issue_id} in this review list.")
    overrides = {**issue.get("param_overrides", {}), **(params or {})}
    if decision == "approved":
        final = {**issue["suggested_fix"]["params"], **overrides}
        missing = [p for p in REQUIRED_PARAMS.get(issue["suggested_fix"]["action"], []) if final.get(p) in (None, "")]
        if missing:
            raise ReviewError(f"{issue_id} needs a value for {', '.join(missing)} before it can be approved: enter it "
                              f"with the approval. ({issue['suggested_fix']['description']})")
    now = now or datetime.now(timezone.utc).isoformat(timespec="seconds")
    issue.setdefault("history", []).append({"decision": decision, "by": by, "at": now,
                                            "params": overrides, "note": note})
    issue.update(status=decision, decided_by=by, decided_at=now, decision_note=note, param_overrides=overrides)
    return issue




# =====================================================================================
#  ENGINE: cleaning
# =====================================================================================
# Cleaning step: applies ONLY approved fixes. Deterministic code, no AI.
#
# Thinking:
# - Raw data is never modified. We check the raw file's SHA-256 against the one the
#   review list was built from, so approvals can't be applied to a different file,
#   and we archive a read-only copy of the raw file.
# - Nothing is deleted. An excluded row stays in the clean table with
#   include_in_spend = False and a reason, so every answer can be traced.
# - Non-USD rows get amount_usd = blank until a conversion is APPROVED. A blank is
#   honest; silently treating rupees as dollars is the bug we are fixing.
# - Pending issues stay attached to their rows (open_issues), so the question agent
#   can say "this total includes 1 invoice still under review".
# - Every change is logged: row, field, before, after, reason, approver, approval time.
# - Each run writes a new version folder (v001, v002...) with a manifest.

import json
import shutil
import stat
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ACTION_ORDER = ["exclude_rows", "set_invoice_id", "set_supplier", "set_date", "set_category", "set_plant",
                "set_currency", "set_amount", "convert_currency", "tag_credit_note", "confirm"]


class CleaningError(RuntimeError):
    pass


def _rows(params):
    if "rows" in params:
        return [int(r) for r in params["rows"]]
    return [int(params["row"])]


def _base_table(df: pd.DataFrame) -> pd.DataFrame:
    """Standard clean schema. These are definitions, not fixes: USD rows have rate 1,
    everything else has no USD value until a conversion is approved."""
    t = pd.DataFrame({
        "row": df["row"],
        "invoice_id": df["invoice_id"],
        "date": df["date"].dt.strftime("%Y-%m-%d").fillna(""),
        "supplier_raw": df["supplier"],
        "supplier": df["supplier"],
        "category": df["category"],
        "plant": df["plant"],
        "amount_raw": df["amount_raw"],
        "currency_raw": df["currency"],
        "amount": df["amount"],
        "currency": df["currency"],
    })
    t["fx_units_per_usd"] = (t["currency"] == "USD").map({True: 1.0, False: float("nan")})
    t["fx_rate_date"] = ""
    t["fx_rate_source"] = ""
    t["include_in_spend"] = True
    t["exclude_reason"] = ""
    t["ap_follow_up"] = ""
    t["is_credit_note"] = False
    t["applied_fixes"] = ""
    t["open_issues"] = ""
    t = t.astype({"fx_rate_date": object, "fx_rate_source": object, "ap_follow_up": object, "exclude_reason": object, "applied_fixes": object,
                  "open_issues": object, "supplier": object, "category": object, "plant": object,
                  "currency": object, "invoice_id": object, "date": object})
    return t.set_index("row", drop=False)


class Cleaner:
    def __init__(self, table, version):
        self.t = table
        self.version = version
        self.log = []
        self.touched = {}  # (row, field) -> (issue_id, value) for conflict detection

    def set(self, issue, row, field, value, reason):
        if row not in self.t.index:
            raise CleaningError(f"{issue['issue_id']}: row {row} does not exist in the raw file.")
        key = (row, field)
        if key in self.touched and self.touched[key][1] != value:
            raise CleaningError(f"Conflict: {issue['issue_id']} and {self.touched[key][0]} both change row {row} "
                                f"'{field}' to different values. Reject one of them and re-run.")
        self.touched[key] = (issue["issue_id"], value)
        before = self.t.at[row, field]
        if (pd.isna(before) and pd.isna(value)) or before == value:
            return
        self.t.at[row, field] = value
        self.log.append({
            "version": self.version, "issue_id": issue["issue_id"], "row": int(row),
            "invoice_id": self.t.at[row, "invoice_id"], "field": field,
            "before": None if pd.isna(before) else before, "after": value, "reason": reason,
            "approved_by": issue["decided_by"], "approved_at": issue["decided_at"],
            "applied_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })

    def mark_applied(self, row, issue_id):
        cur = self.t.at[row, "applied_fixes"]
        self.t.at[row, "applied_fixes"] = f"{cur};{issue_id}".strip(";")

    def apply(self, issue):
        action = issue["suggested_fix"]["action"]
        p = {**issue["suggested_fix"]["params"], **issue.get("param_overrides", {})}
        missing = [k for k in REQUIRED_PARAMS.get(action, []) if p.get(k) in (None, "")]
        if missing:
            raise CleaningError(f"{issue['issue_id']} is approved but missing {missing}; re-approve with --param.")
        reason = f"{issue['title']} -> {issue['suggested_fix']['description']}"
        if action == "confirm":
            return
        rows = _rows(p) if ("rows" in p or "row" in p) else []
        for r in rows:
            if action == "exclude_rows":
                self.set(issue, r, "include_in_spend", False, reason)
                self.set(issue, r, "exclude_reason", f"{issue['issue_id']}: {issue['check']}", reason)
                if issue["check"].startswith("duplicate"):
                    # excluded from spend, but in real life a duplicate may have been PAID twice
                    self.set(issue, r, "ap_follow_up", "Possible double payment: AP to check and recover", reason)
            elif action == "tag_credit_note":
                self.set(issue, r, "is_credit_note", True, reason)
            elif action == "convert_currency":
                if self.t.at[r, "currency"] != p["currency"]:
                    raise CleaningError(f"{issue['issue_id']}: row {r} is not in {p['currency']}.")
                self.set(issue, r, "fx_units_per_usd", float(p["units_per_usd"]), reason)
                self.set(issue, r, "fx_rate_date", str(p.get("rate_date") or ""), reason)
                self.set(issue, r, "fx_rate_source", str(p.get("rate_source") or ""), reason)
            elif action == "set_amount":
                self.set(issue, r, "amount", float(p["value"]), reason)
            elif action == "set_currency":
                self.set(issue, r, "currency", str(p["value"]).upper(), reason)
                if str(p["value"]).upper() == "USD":
                    self.set(issue, r, "fx_units_per_usd", 1.0, reason)
            elif action == "set_date":
                self.set(issue, r, "date", str(pd.Timestamp(p["value"]).date()), reason)
            else:
                field = {"set_supplier": "supplier", "set_category": "category", "set_plant": "plant",
                         "set_invoice_id": "invoice_id"}[action]
                self.set(issue, r, field, str(p["value"]), reason)
            self.mark_applied(r, issue["issue_id"])

    def finalise_usd(self):
        """amount_usd = amount / rate. Logged for rows whose USD value differs from the raw amount."""
        t = self.t
        t["amount_usd"] = (t["amount"] / t["fx_units_per_usd"]).round(2)
        changed =t[(t["amount_usd"].round(2) != pd.to_numeric(t["amount_raw"].str.replace(",", ""), errors="coerce").round(2))
                    & t["amount_usd"].notna()]
        for r in changed.index:
            fixes = t.at[r, "applied_fixes"]
            self.log.append({
                "version": self.version, "issue_id": fixes, "row": int(r), "invoice_id": t.at[r, "invoice_id"],
                "field": "amount_usd", "before": t.at[r, "amount_raw"] + " " + t.at[r, "currency_raw"],
                "after": float(t.at[r, "amount_usd"]),
                "reason": "Derived: amount / approved fx rate after approved fixes",
                "approved_by": "(derived from approved fixes)", "approved_at": None,
                "applied_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            })


def _next_version(clean_dir: Path) -> tuple[str, str | None]:
    existing = sorted(p.name for p in clean_dir.glob("v[0-9][0-9][0-9]") if p.is_dir())
    prev = existing[-1] if existing else None
    n = int(prev[1:]) + 1 if prev else 1
    return f"v{n:03d}", prev


def archive_raw(raw_path: Path, workspace: Path, sha: str) -> Path:
    raw_dir = workspace / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / f"{sha[:12]}_{raw_path.name}"
    if not dest.exists():
        shutil.copy2(raw_path, dest)
        dest.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)  # read-only
    return dest


def clean(raw_path, review_json, workspace) -> dict:
    raw_path, workspace = Path(raw_path), Path(workspace)
    review = json.loads(Path(review_json).read_text())
    sha = file_sha256(raw_path)
    if sha != review["raw_sha256"]:
        raise CleaningError("The raw file has changed since the review list was built "
                            "(SHA-256 mismatch). Re-run the data check and re-review.")
    archived = archive_raw(raw_path, workspace, sha)
    clean_dir = workspace / "clean"
    clean_dir.mkdir(parents=True, exist_ok=True)
    version, prev = _next_version(clean_dir)

    df = load_invoices(archived)
    cleaner = Cleaner(_base_table(df), version)
    approved = [i for i in review["issues"] if i["status"] == "approved"]
    approved.sort(key=lambda i: (ACTION_ORDER.index(i["suggested_fix"]["action"]), i["issue_id"]))
    for issue in approved:
        cleaner.apply(issue)
    cleaner.finalise_usd()

    t = cleaner.t
    for i in review["issues"]:
        if i["status"] == "pending":
            for r in i["rows"]:
                cur = t.at[r, "open_issues"]
                t.at[r, "open_issues"] = f"{cur};{i['issue_id']}".strip(";")

    out = clean_dir / version
    out.mkdir()
    t.reset_index(drop=True).to_csv(out / "clean.csv", index=False)
    log_cols = ["version", "issue_id", "row", "invoice_id", "field", "before", "after", "reason",
                "approved_by", "approved_at", "applied_at"]
    pd.DataFrame(cleaner.log, columns=log_cols).to_csv(out / "changelog.csv", index=False)
    (out / "review_snapshot.json").write_text(json.dumps(review, indent=2, default=str))

    inc = t[t["include_in_spend"]]
    unconverted = inc[inc["amount_usd"].isna() & inc["amount"].notna()]
    manifest = {
        "version": version, "previous_version": prev,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "raw_file": raw_path.name, "raw_sha256": sha, "raw_archive": str(archived.relative_to(workspace)),
        "review_list_generated_at": review["generated_at"],
        "decisions": {s: sum(1 for i in review["issues"] if i["status"] == s) for s in ("approved", "rejected", "pending")},
        "applied_issue_ids": [i["issue_id"] for i in approved],
        "pending_issue_ids": [i["issue_id"] for i in review["issues"] if i["status"] == "pending"],
        "changes_logged": len(cleaner.log),
        "rows_total": int(len(t)), "rows_in_spend": int(len(inc)),
        "naive_total_raw_amount_column": review["naive_total"],
        "clean_total_usd_converted_rows_only": round(float(inc["amount_usd"].sum()), 2),
        "rows_in_spend_without_usd_value": unconverted["row"].tolist(),
        "warning": ("Some included rows have no approved USD conversion; totals exclude them and must say so."
                    if len(unconverted) else None),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    return manifest


# =====================================================================================
#  ENGINE: dataset
# =====================================================================================
# Load the latest approved clean version of a dataset, with everything the agents need:
# the rows, the manifest (data version), the review decisions (pending issues for
# "if corrected" scenarios), and the change log (for the Excel cleaning sheet).

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd


@dataclass
class Dataset:
    workspace: Path
    version: str
    df: pd.DataFrame
    manifest: dict
    review: dict
    changelog: pd.DataFrame
    clean_path: Path
    period_start: str
    period_end: str
    as_of: date

    @property
    def suppliers(self):
        return sorted(self.df["supplier"].dropna().unique())

    @property
    def supplier_aliases(self):
        """original spelling -> merged name, for spellings that differ"""
        m = self.df[["supplier_raw", "supplier"]].drop_duplicates()
        return {r.supplier_raw: r.supplier for r in m.itertuples() if r.supplier_raw != r.supplier}

    @property
    def categories(self):
        return sorted(v for v in self.df["category"].dropna().unique() if v)

    @property
    def plants(self):
        return sorted(v for v in self.df["plant"].dropna().unique() if v)

    def pending_corrections(self) -> dict:
        """row -> (issue, corrected original-currency amount) for PENDING amount fixes that have a suggested value."""
        out = {}
        for i in self.review["issues"]:
            fx = i["suggested_fix"]
            if i["status"] == "pending" and fx["action"] == "set_amount" and fx["params"].get("value") is not None:
                out[int(fx["params"]["row"])] = (i, float(fx["params"]["value"]))
        return out


def load_dataset(dataset_workspace, version: str | None = None, as_of: date | None = None) -> Dataset:
    ws = Path(dataset_workspace)
    versions = sorted(p.name for p in (ws / "clean").glob("v[0-9][0-9][0-9]"))
    if not versions:
        raise FileNotFoundError(f"No clean versions in {ws}/clean. Run the cleaning step first.")
    v = version or versions[-1]
    d = ws / "clean" / v
    df = pd.read_csv(d / "clean.csv", dtype={"invoice_id": str, "supplier": str, "supplier_raw": str,
                                             "category": str, "plant": str, "currency": str,
                                             "open_issues": str, "applied_fixes": str, "ap_follow_up": str,
                                             "fx_rate_source": str, "fx_rate_date": str, "amount_raw": str,
                                             "currency_raw": str, "date": str, "exclude_reason": str},
                     keep_default_na=False, na_values={"amount": [""], "amount_usd": [""], "fx_units_per_usd": [""]})
    for c in ("include_in_spend", "is_credit_note"):
        df[c] = df[c].astype(str).str.lower().eq("true")
    review = json.loads((d / "review_snapshot.json").read_text())
    manifest = json.loads((d / "manifest.json").read_text())
    log = pd.read_csv(d / "changelog.csv", dtype=str, keep_default_na=False)
    return Dataset(workspace=ws, version=v, df=df, manifest=manifest, review=review, changelog=log,
                   clean_path=d / "clean.csv", period_start=review["period"]["start"],
                   period_end=review["period"]["end"], as_of=as_of or date.today())


# =====================================================================================
#  ENGINE: nlu
# =====================================================================================
# Question understanding -> a structured query PLAN. No numbers are computed here.
#
# Two interpreters produce the same plan format:
#   * RuleInterpreter (this file): deterministic, used when no LLM key is configured.
#   * LLMInterpreter (ays/llm.py): Claude reads the question and returns the plan JSON.
# Either way the plan then goes through the same checks in code:
#   every supplier/category/plant name is fuzzy-matched against the REAL values in the
#   data (a model can't invent a supplier), dates are resolved by code relative to an
#   as-of date, and close calls become a clarifying question instead of a guess.
#
# Plan format (also the LLM's output schema):
# {
#   "intent": total|breakdown|top|trend|compare|share|count|average|anomalies|renegotiate|cannot_answer|clarify,
#   "filters": {"supplier": [...], "category": [...], "plant": [...]},
#   "period": {"start": "YYYY-MM-DD", "end": "YYYY-MM-DD", "label": str, "source": default|relative|explicit},
#   "compare_periods": [period, period] | [],
#   "compare_dimension": supplier|category|plant|null, "compare_values": [...],
#   "group_by": supplier|category|plant|month|null,
#   "top_n": int|null, "order": "desc"|"asc",
#   "missing_data": [str],            # what data would be needed, if the question can't be answered
#   "clarify": {"question": str, "options": [{"label": str, "filters": {...}}]} | null,
#   "notes": [str]                    # how the question was read: typo fixes, synonyms, matches
# }

import calendar
import re
from datetime import date, timedelta
from difflib import SequenceMatcher, get_close_matches
from itertools import product

# ------------------------------------------------------------------ vocabulary
SHORT_FORMS = {
    "pkg": "packaging", "pkging": "packaging", "pkgng": "packaging", "packg": "packaging", "pack": "packaging",
    "mat": "material", "mats": "materials", "matl": "material", "mtl": "material", "matls": "materials",
    "elec": "electrical", "qtr": "quarter", "qtrs": "quarters", "mth": "month", "mths": "months", "mo": "month",
    "mos": "months", "amt": "amount", "inv": "invoice", "invs": "invoices", "supp": "supplier", "supps": "suppliers",
    "vend": "vendor", "abt": "about", "shld": "should", "wht": "what", "wat": "what", "wot": "what", "hw": "how",
    "yr": "year", "yrs": "years", "u": "you", "ur": "your", "pls": "please", "plz": "please", "w": "with",
    "tx": "texas", "avg": "average", "pct": "percent", "num": "number", "renego": "renegotiate", "neg": "negative",
    "dup": "duplicate", "dups": "duplicates", "dupes": "duplicates", "dupe": "duplicate", "thru": "through",
    "spnd": "spend", "whos": "who", "whats": "what", "ytd": "ytd", "mom": "mom",
}
# concept synonyms: token -> alternative form used for matching data values (original form is kept too)
SYNONYMS = {
    "vendor": "supplier", "vendors": "suppliers", "seller": "supplier", "sellers": "suppliers",
    "site": "plant", "sites": "plants", "factory": "plant", "factories": "plants", "facility": "plant",
    "facilities": "plants", "location": "plant", "locations": "plants", "unit": "unit",
    "commodity": "category", "commodities": "categories",
    "shipping": "logistics", "freight": "logistics", "transport": "logistics", "transportation": "logistics",
    "trucking": "logistics", "haulage": "logistics", "courier": "logistics", "logistic": "logistics",
    "maintenance": "mro", "spares": "mro", "repairs": "mro", "packing": "packaging", "cartons": "packaging",
    "boxes": "packaging", "casting": "castings", "materials": "material",
}
DIMENSION_WORDS = {
    "supplier": "supplier", "suppliers": "supplier", "vendor": "supplier", "vendors": "supplier",
    "plant": "plant", "plants": "plant", "site": "plant", "sites": "plant", "factory": "plant", "factories": "plant",
    "facility": "plant", "location": "plant", "locations": "plant",
    "category": "category", "categories": "category", "commodity": "category", "commodities": "category",
    "month": "month", "months": "month", "monthly": "month",
}
MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
MONTHS.update({m.lower(): i for i, m in enumerate(calendar.month_abbr) if m})
MONTHS["sept"] = 9
NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
                "nine": 9, "ten": 10, "twelve": 12}
DOMAIN = set("""spend spent spending spends cost costs paid pay paying total totals amount amounts invoice invoices bill
bills supplier suppliers vendor vendors category categories plant plants month monthly months quarter quarters
trend trends top biggest largest highest most least smallest lowest main major by per each split breakdown break
compare compared comparison versus vs against share percent percentage proportion portion average mean typical
count number many unusual weird odd strange suspicious duplicate duplicates double outlier outliers anomaly
anomalies wrong mistake mistakes error errors fishy renegotiate negotiate renegotiation negotiation savings save
consolidate leverage price prices pricing unit units contract contracts terms quantity quantities delivery quality
budget forecast benchmark overpaying overpay overpaid expensive cheap cheaper week weeks day days year years ytd
data dollars usd difference credit credits note notes negative return returns rebate list ranking rank ranked
over time going up rising falling growth spike payments payment purchase order orders lead mom changed change
logistics material materials raw mro packaging castings electrical texas ohio ranked first excluding exclude
without including include gross net only all supplies supply supplied supplying provides sells increase decrease
increased decreased grow grew drop dropped go went biggest above over below under between greater less
than exceeding exceed least k m thousand million lakh lakhs crore mn bought buy buying purchase purchased purchases
procurement sourcing money invoiced billed charged rupees rupee inr rs dollars usd euro euros eur pounds gbp yen
jpy currency converted local larger bigger smaller fewer value values size sizes largest single""".split())
STOP = set("""a an the and or but if of to in on at for with from by as is are was were be been being do does did
done have has had having i me my we our ours us you your it its this that these those there here what which who
whom whose when where why how much many any all some so just about know should would could can will shall may
might must please show tell give get got want need see look looking let lets me then than too very really
actually overall whole entire also only even still far up down out into within during since between through
across around again further once more less same other another such own not no yes ok okay hey hi guys stuff
thing things quick quickly asap im ive id youre whats who's what's wanna gonna kinda sorta pretty first
last past previous prev current this next ago so far now today yesterday currently recent recently latest
lately end start beginning half lol thx thanks hello kindly basically roughly approx approximately exactly
folks team guys pls""".split())
TIME_WORDS = set(MONTHS) | {"q1", "q2", "q3", "q4", "h1", "h2", "quarter", "year", "month", "months", "ytd",
                            "week", "weeks", "day", "days"} | set(NUMBER_WORDS)

MISSING_DATA_PATTERNS = [
    (r"\b(unit price|per unit|per kg|per ton|per tonne|price per|unit cost|overpay\w*|overpaid|prices?|pricing|"
     r"rate card|expensive|cheaper|quantit(y|ies)|how many units)\b",
     "unit prices and quantities (invoice line items or PO lines)"),
    (r"\b(contracts?|payment terms|terms|renewals?|expiry|expir\w+)\b", "contract terms, payment terms and renewal dates"),
    (r"\b(lead times?|on time|otif|deliver(y|ies)|quality|defects?|rejections?)\b", "delivery and quality records"),
    (r"\b(budgets?|forecasts?|plan(ned)? spend)\b", "budget or forecast figures"),
    (r"\b(po numbers?|purchase orders?|pos)\b", "purchase order data (PO numbers, PO values)"),
    (r"\b(benchmarks?|market (rate|price)s?|competitors?)\b", "market price benchmarks"),
]
INTENT_PATTERNS = [
    ("anomalies", r"\b(unusual|weird|odd|strange|suspicious|anomal\w*|outliers?|duplicates?|double (paid|payment|billed)|"
                  r"wrong|mistakes?|errors?|fishy|red flags?|look(s)? off)\b"),
    ("renegotiate", r"\b(renegotiat\w*|negotiat\w*|savings?|save money|cost reduction|consolidat\w*|leverage|squeeze)\b"),
    ("share", r"(%|\b(percent|percentage|share|proportion|portion)\b|\bhow much of\b)"),
    ("trend", r"\b(trends?|trending|monthly|month by month|month on month|mom|over time|each month|per month|by month|"
              r"going up|rising|falling|spike|up or down|increas\w*|decreas\w*|grow\w*|grew|chang\w*|drop\w*)\b"),
    ("count_distinct", r"\bhow many (different |distinct |unique )?(suppliers|vendors|plants|sites|factories|categories|commodities)\b"),
    ("list", r"\b(list|show)\b.*\binvoices?\b|\b(which|what) invoices\b|\binvoice list\b"),
    ("who_supplies", r"\bwho (supplies|provides|sells|delivers)\b|\bsuppliers? (of|for)\b|\bwho do we buy\b"),
    ("compare", r"\b(vs|versus|compared?|comparison|against|difference between)\b"),
    ("top", r"\b(top|biggest|largest|highest|most|main|major|key|lowest|smallest|least)\b"),
    ("count", r"\b(how many|number of|count)\b"),
    ("average", r"\b(average|mean|typical)\b"),
    ("breakdown", r"\b(by|per|each|split|breakdown|break down|across)\s+(supplier|vendor|plant|site|factory|category|"
                  r"commodity|location|facility)s?\b|\bwhich (plants?|sites?|categor\w+|suppliers?|vendors?)\b"),
]


INTENT_PATTERNS_D = dict(INTENT_PATTERNS)


def _sim(a, b):
    return SequenceMatcher(None, a, b).ratio()


def _value_norm(dim, v):
    return normalise(v) if dim == "supplier" else re.sub(r"[^a-z0-9 ]+", " ", v.lower()).strip()


# ------------------------------------------------------------------ dates
def quarter_of(d: date):
    q = (d.month - 1) // 3 + 1
    return d.year, q


def quarter_range(y, q):
    start = date(y, 3 * q - 2, 1)
    end = date(y, 3 * q, calendar.monthrange(y, 3 * q)[1])
    return start, end


def month_range(y, m):
    return date(y, m, 1), date(y, m, calendar.monthrange(y, m)[1])


def add_months(y, m, k):
    t = y * 12 + (m - 1) + k
    return t // 12, t % 12 + 1


def _period(start, end, label, source):
    return {"start": start.isoformat(), "end": end.isoformat(), "label": label, "source": source}


def parse_periods(text: str, as_of: date) -> list[dict]:
    """Return the periods mentioned, in order. Relative dates are anchored on as_of."""
    found = []  # (position, period)
    cy, cq = quarter_of(as_of)

    def add(pos, p):
        found.append((pos, p))

    for m in re.finditer(r"\b(last|previous|prev|past|this|current)\s+quarter\b", text):
        y, q = (cy, cq) if m.group(1) in ("this", "current") else (add_months(cy, 3 * cq - 2, -3)[0], (cq - 2) % 4 + 1)
        s, e = quarter_range(y, q)
        add(m.start(), _period(s, e, f"Q{q} {y} ({s:%B} to {e:%B %Y}, calendar quarter by invoice date; "
                                     f"'{m.group(0)}' as of {as_of})", "relative"))
    for m in re.finditer(r"\bq([1-4])(?:\s*(?:fy)?\s*'?(20\d\d|\d\d))?\b", text):
        q = int(m.group(1))
        if m.group(2):
            y = int(m.group(2)) if len(m.group(2)) == 4 else 2000 + int(m.group(2))
        else:  # most recent such quarter that has started
            y = cy if q <= cq else cy - 1
        s, e = quarter_range(y, q)
        add(m.start(), _period(s, e, f"Q{q} {y} ({s:%B} to {e:%B %Y}, calendar quarter by invoice date)", "explicit"))
    for m in re.finditer(r"\bh([12])(?:\s*(20\d\d))?\b", text):
        h = int(m.group(1))
        y = int(m.group(2)) if m.group(2) else (cy if (h == 1 or as_of.month > 6) else cy - 1)
        s, e = (date(y, 1, 1), date(y, 6, 30)) if h == 1 else (date(y, 7, 1), date(y, 12, 31))
        add(m.start(), _period(s, e, f"H{h} {y}", "explicit"))
    m = re.search(r"\b(past|last|previous)\s+(\d+|" + "|".join(NUMBER_WORDS) + r")\s+months?\b", text)
    if m:
        n = int(m.group(2)) if m.group(2).isdigit() else NUMBER_WORDS[m.group(2)]
        ey, em = add_months(as_of.year, as_of.month, -1)
        sy, sm = add_months(as_of.year, as_of.month, -n)
        add(m.start(), _period(month_range(sy, sm)[0], month_range(ey, em)[1],
                               f"the last {n} complete months before {as_of:%B %Y}", "relative"))
    elif re.search(r"\b(last|previous|past)\s+month\b", text):
        y, mo = add_months(as_of.year, as_of.month, -1)
        s, e = month_range(y, mo)
        add(text.find("month"), _period(s, e, f"{s:%B %Y} (last month, as of {as_of})", "relative"))
    elif re.search(r"\bthis month\b", text):
        s, e = month_range(as_of.year, as_of.month)
        add(text.find("this month"), _period(s, e, f"{s:%B %Y} (this month)", "relative"))
    m = re.search(r"\b(past|last)\s+(\d+)\s+days?\b", text)
    if m:
        add(m.start(), _period(as_of - timedelta(days=int(m.group(2))), as_of, f"the last {m.group(2)} days", "relative"))
    if re.search(r"\b(ytd|this year|so far this year|year to date)\b", text):
        add(0, _period(date(as_of.year, 1, 1), as_of, f"{as_of.year} year to date", "relative"))
    if re.search(r"\blast year\b", text):
        add(text.find("last year"), _period(date(cy - 1, 1, 1), date(cy - 1, 12, 31), f"calendar {cy - 1}", "relative"))
    # months, possibly as a range: "jul to sep", "jul-sep", "between july and august"
    month_re = r"\b(" + "|".join(sorted(MONTHS, key=len, reverse=True)) + r")\b(?:\s*(20\d\d))?"
    mlist = [(m.start(), MONTHS[m.group(1)], int(m.group(2)) if m.group(2) else None)
             for m in re.finditer(month_re, text)]
    mlist = [x for x in mlist if not re.match(r"may\b", text[x[0]:]) or re.search(r"\bmay\s+(20\d\d|spend|invoices?)", text)]

    def month_year(mo, y):
        return y if y else (as_of.year if mo <= as_of.month else as_of.year - 1)

    if mlist:
        is_range = len(mlist) == 2 and re.search(r"(to|through|till|until|-|and)", text[mlist[0][0]:mlist[1][0]]) \
            and not re.search(r"\b(vs|versus|compared?|against)\b", text[mlist[0][0]:mlist[1][0]])
        if is_range:
            (p1, m1, y1), (_, m2, y2) = mlist
            s = month_range(month_year(m1, y1), m1)[0]
            e = month_range(month_year(m2, y2), m2)[1]
            add(p1, _period(s, e, f"{s:%b}–{e:%b %Y}", "explicit"))
        else:
            for pos, mo, y in mlist:
                s, e = month_range(month_year(mo, y), mo)
                add(pos, _period(s, e, f"{s:%B %Y}", "explicit"))
    for m in re.finditer(r"\b(20\d\d)\b", text):
        if not any(abs(m.start() - p) < 12 for p, _ in found):
            y = int(m.group(1))
            add(m.start(), _period(date(y, 1, 1), date(y, 12, 31), f"calendar {y}", "explicit"))
    found.sort(key=lambda x: x[0])
    out, seen = [], set()
    for _, p in found:
        k = (p["start"], p["end"])
        if k not in seen:
            seen.add(k)
            out.append(p)
    return out


# ------------------------------------------------------------------ amount thresholds and currencies
_MULT = {"k": 1e3, "thousand": 1e3, "m": 1e6, "mn": 1e6, "million": 1e6, "lakh": 1e5, "lakhs": 1e5,
         "cr": 1e7, "crore": 1e7}
_CMP = [(r"at least|minimum of|>=", ">="), (r"above|over|more than|greater than|exceeding|bigger than|>", ">"),
        (r"at most|maximum of|<=", "<="), (r"below|under|less than|smaller than|<", "<")]
_NUM = r"(?:usd|us\$|\$)?\s*(\d[\d,]*(?:\.\d+)?)\s*(k|m|mn|million|thousand|lakhs?|cr|crore)?\b"


def _amount(num, mult):
    v = float(num.replace(",", ""))
    return v * _MULT.get((mult or "").lower(), 1)


def parse_thresholds(question: str) -> list:
    """'above 100k', 'over $50,000', 'between 10k and 50k', 'under 5000' -> [(op, usd_value, text)].
    Thresholds are read as USD (the reporting currency)."""
    q = question.lower()
    out = []
    m = re.search(r"between\s+" + _NUM + r"\s+(?:and|to|-)\s+" + _NUM, q)
    if m:
        out += [(">=", _amount(m.group(1), m.group(2)), m.group(0)), ("<=", _amount(m.group(3), m.group(4)), m.group(0))]
        return out
    for pat, op in _CMP:
        m = re.search(r"(?<![a-z])(?:" + pat + r")\s*" + _NUM, q)
        if m and not any(m.start() >= s and m.start() < e for s, e in [(x[3], x[4]) for x in out]):
            out.append((op, _amount(m.group(1), m.group(2)), m.group(0), m.start(), m.end()))
    return [(o, v, t) for o, v, t, *_ in out]


CURRENCY_WORDS = {"rupee": "INR", "rupees": "INR", "inr": "INR", "rs": "INR", "₹": "INR", "euro": "EUR", "euros": "EUR",
                  "eur": "EUR", "€": "EUR", "pound": "GBP", "pounds": "GBP", "gbp": "GBP", "£": "GBP", "yen": "JPY",
                  "jpy": "JPY", "¥": "JPY", "dollars": "USD", "usd": "USD"}


def parse_display_currency(question: str):
    q = question.lower()
    m = re.search(r"\b(?:in|into|as|to)\s+(rupees?|inr|rs|euros?|eur|pounds?|gbp|yen|jpy|dollars|usd)\b|([₹€£¥])\s*$", q)
    if m:
        return CURRENCY_WORDS[m.group(1) or m.group(2)]
    m = re.search(r"\b(rupees?|euros?|yen)\b", q)  # 'total spend rupees'
    return CURRENCY_WORDS[m.group(1)] if m else None


# ------------------------------------------------------------------ entity matching
class EntityIndex:
    """All supplier (incl. original spellings), category and plant values, for fuzzy matching."""

    def __init__(self, suppliers, categories, plants, aliases=None, rows_of=None):
        self.entities = []  # (dim, canonical value, normalised text, tokens)
        for s in suppliers:
            self.entities.append(("supplier", s, _value_norm("supplier", s)))
        for raw, canon in (aliases or {}).items():
            self.entities.append(("supplier", canon, _value_norm("supplier", raw)))
        for c in categories:
            self.entities.append(("category", c, _value_norm("category", c)))
        for p in plants:
            self.entities.append(("plant", p, _value_norm("plant", p)))
        self.entities = [(d, v, n, n.split()) for d, v, n in self.entities if n]
        counts = {}
        for d, v, n, toks in self.entities:
            for t in set(toks):
                counts.setdefault(t, set()).add((d, v))
        # a token is distinctive if it points at exactly one value and isn't an everyday word
        # A single word may stand for a multi-word name if it is unique to one value ("material" -> Raw material)
        # or is a name-like word rather than an everyday procurement word ("northline", "delta", "steel").
        # If a name-like word fits several values ("northline" -> two spellings), each becomes a candidate
        # and the clarify rule asks which one.
        self.distinctive = {t for t, owners in counts.items()
                            if t not in STOP and len(t) >= 3 and (len(owners) == 1 or t not in DOMAIN)}
        self.rows_of = rows_of or (lambda dim, val: None)
        self.vocab = {t for _, _, _, toks in self.entities for t in toks}

    def match(self, tokens_forms, threshold=0.85):
        """tokens_forms: list of sets of forms per token. Returns candidate matches with spans."""
        cands = []
        n = len(tokens_forms)
        for dim, val, norm, vtoks in self.entities:
            best = None
            L = len(vtoks)
            for i in range(n):
                for length in range(1, min(L + 1, n - i) + 1):
                    span = tokens_forms[i:i + length]
                    for combo in product(*[sorted(f) for f in span]) if length <= 4 else []:
                        text = " ".join(combo)
                        if text in STOP or text in DIMENSION_WORDS:
                            continue
                        s = _sim(text, norm)
                        if s >= threshold and (best is None or s > best[0] or (s == best[0] and length > best[2])):
                            best = (s, i, length, "full")
                # a single distinctive token ("delta", "pune", "steel") is enough for a multi-word name
                if L > 1:
                    for f in tokens_forms[i]:
                        for vt in vtoks:
                            if vt in self.distinctive and len(f) >= 3 and f not in STOP:
                                s = _sim(f, vt)
                                if s >= 0.88 and (best is None or s * 0.92 > best[0]):
                                    best = (round(s * 0.92, 3), i, 1, f"partial ('{vt}')")
            if best:
                cands.append({"dim": dim, "value": val, "score": round(best[0], 3), "start": best[1],
                              "end": best[1] + best[2], "how": best[3]})
        # keep the best match per (dim, value)
        by = {}
        for c in cands:
            k = (c["dim"], c["value"])
            if k not in by or c["score"] > by[k]["score"]:
                by[k] = c
        return list(by.values())


def resolve_entities(cands, rows_of):
    """Turn candidate matches into filters, or a clarifying question.
    Rules: a longer matched phrase beats a shorter one inside it ("pune castings" beats "castings");
    on the same words, if two readings select the same invoices it doesn't matter which we pick
    (prefer category, say so); if they select different invoices, or two values score within 0.05, ask."""
    notes, filters = [], {"supplier": [], "category": [], "plant": []}
    cands = sorted(cands, key=lambda c: (-(c["end"] - c["start"]), -c["score"]))
    kept = []
    for c in cands:
        if any(k["start"] <= c["start"] and c["end"] <= k["end"] and (k["end"] - k["start"]) > (c["end"] - c["start"])
               for k in kept):
            continue
        kept.append(c)
    groups = {}
    for c in kept:
        groups.setdefault((c["start"], c["end"]), []).append(c)
    # overlapping spans of equal length (e.g. two partial matches on one token) are grouped by start
    for span, cs in groups.items():
        cs.sort(key=lambda c: -c["score"])
        top = cs[0]
        rivals = [c for c in cs[1:] if top["score"] - c["score"] < 0.05 or c["dim"] != top["dim"]]
        if rivals:
            sets = {(c["dim"], c["value"]): frozenset(rows_of(c["dim"], c["value"]) or []) for c in [top] + rivals}
            if len(set(sets.values())) == 1:
                pref = {"category": 0, "supplier": 1, "plant": 2}
                chosen = sorted([top] + rivals, key=lambda c: pref[c["dim"]])[0]
                others = [c for c in [top] + rivals if c is not chosen]
                notes.append(f"Read as {chosen['dim']} '{chosen['value']}'; this is the same set of invoices as "
                             + ", ".join(f"{o['dim']} '{o['value']}'" for o in others) + ", so the answer is identical.")
                filters[chosen["dim"]].append(chosen["value"])
                continue
            return None, {"question": "Which one do you mean?",
                          "options": [{"label": f"{c['dim'].capitalize()}: {c['value']}",
                                       "filters": {c["dim"]: [c["value"]]}} for c in [top] + rivals]}, notes
        filters[top["dim"]].append(top["value"])
        if top["how"] != "full" or top["score"] < 1:
            notes.append(f"Matched {top['dim']} '{top['value']}' ({top['how']} match, score {top['score']:.2f}).")
    for k in filters:
        filters[k] = sorted(set(filters[k]))
    return filters, None, notes


# ------------------------------------------------------------------ the rule interpreter
class RuleInterpreter:
    name = "rule-based interpreter (no LLM key configured)"

    def __init__(self, index: EntityIndex, as_of: date, extra_vocab=()):
        self.index = index
        self.as_of = as_of
        self.vocab = DOMAIN | STOP | set(MONTHS) | set(SYNONYMS) | set(SHORT_FORMS.values()) | index.vocab \
            | set(NUMBER_WORDS) | set(DIMENSION_WORDS) | set(extra_vocab)

    def tokenize(self, question):
        notes = []
        q = question.replace("&", " and ").replace("%", " percent ").replace("w/", "with ")
        q = re.sub(r"[’']", "", q)
        has_oh = bool(re.search(r"\bOH\b", question))
        raw_tokens = re.findall(r"[A-Za-z0-9]+|-", q.lower())
        tokens = []
        for t in raw_tokens:
            if t == "-":
                tokens.append("-")
                continue
            orig = t
            if t in SHORT_FORMS:
                t = SHORT_FORMS[t]
            elif t not in self.vocab and len(t) >= 4 and not t.isdigit() and not re.fullmatch(r"q[1-4]|h[12]|20\d\d", t):
                m = get_close_matches(t, self.vocab, n=1, cutoff=0.8)
                if m:
                    t = m[0]
            if t != orig and orig not in ("w",):
                notes.append(f"read '{orig}' as '{t}'")
            if orig == "oh" and has_oh:
                t = "ohio"
            tokens.extend(t.split())
        return tokens, notes

    def interpret(self, question: str, forced_filters: dict | None = None) -> dict:
        """forced_filters: the user's answer to a clarifying question (skips entity matching)."""
        tokens, notes = self.tokenize(question)
        text = " ".join(tokens)
        forms = [{t} | ({SYNONYMS[t]} if t in SYNONYMS else set()) for t in tokens if t != "-"]
        clean_tokens = [t for t in tokens if t != "-"]
        plan = {"intent": None, "filters": {"supplier": [], "category": [], "plant": []}, "period": None,
                "compare_periods": [], "compare_dimension": None, "compare_values": [], "group_by": None,
                "top_n": None, "order": "desc", "missing_data": [], "clarify": None, "notes": notes, "exclude_credit": False, "measure": "spend",
                "interpreter": self.name}

        # entities
        cands = [] if forced_filters is not None else self.index.match(forms)
        if forced_filters is not None:
            filters = {"supplier": [], "category": [], "plant": [], **{k: list(v) for k, v in forced_filters.items()}}
            plan["notes"].append(f"Using your choice: {forced_filters}")
        else:
            filters, clarify, enotes = resolve_entities(cands, self.index.rows_of)
            plan["notes"] += enotes
            if clarify:
                plan.update(intent="clarify", clarify=clarify)
                return plan
        plan["filters"] = filters
        used = set()
        chosen = sum(filters.values(), [])
        for c in cands:
            if c["value"] in chosen:
                used.update(range(c["start"], c["end"]))

        # A one-word match next to a word we don't know is risky: "tata steel" must NOT quietly
        # become "Delta Steel Co". Ask instead.
        def unknown_at(i):
            return 0 <= i < len(clean_tokens) and clean_tokens[i] not in self.vocab \
                and not clean_tokens[i].isdigit() and len(clean_tokens[i]) >= 3
        for c in cands:
            if c["value"] in chosen and c["how"].startswith("partial") and (unknown_at(c["start"] - 1) or unknown_at(c["end"])):
                phrase = " ".join(clean_tokens[max(0, c["start"] - 1):c["end"] + 1])
                plan.update(intent="clarify", clarify={
                    "question": f"I couldn't find '{phrase}' in this data. Did you mean {c['dim']} '{c['value']}'?",
                    "options": [{"label": f"{c['dim'].capitalize()}: {c['value']}", "filters": {c["dim"]: [c["value"]]}},
                                {"label": "No, something else", "filters": None}]})
                return plan

        # time
        periods = parse_periods(text, self.as_of)

        # what's being asked
        intents = [name for name, pat in INTENT_PATTERNS if re.search(pat, text)]
        missing = [need for pat, need in MISSING_DATA_PATTERNS if re.search(pat, text)]
        dims = [DIMENSION_WORDS[t] for t in clean_tokens if t in DIMENSION_WORDS]

        if "renegotiate" in intents:
            plan["intent"] = "renegotiate"
            plan["missing_data"] = missing
        elif missing:
            plan["intent"] = "cannot_answer"
            plan["missing_data"] = missing
        elif "anomalies" in intents:
            plan["intent"] = "anomalies"
        elif "count_distinct" in intents:
            plan["intent"] = "count_distinct"
            plan["group_by"] = DIMENSION_WORDS[re.search(INTENT_PATTERNS_D["count_distinct"], text).group(2)]
        elif "list" in intents:
            plan["intent"] = "list"
        elif "who_supplies" in intents:
            plan["intent"], plan["group_by"] = "breakdown", "supplier"
        elif "compare" in intents and (len(periods) >= 2 or any(len(v) >= 2 for v in filters.values())):
            plan["intent"] = "compare"
        elif "share" in intents:
            plan["intent"] = "share"
        elif "trend" in intents:
            plan["intent"] = "trend"
            plan["group_by"] = "month"
        elif "top" in intents:
            plan["intent"] = "top"
        elif "breakdown" in intents:
            plan["intent"] = "breakdown"
        elif "count" in intents:
            plan["intent"] = "count"
        elif "average" in intents:
            plan["intent"] = "average"
        elif "compare" in intents:
            plan["intent"] = "compare"
        else:
            plan["intent"] = "total"

        if plan["intent"] == "compare":
            if len(periods) >= 2:
                plan["compare_periods"] = periods[:2]
            else:
                dim = next((k for k, v in filters.items() if len(v) >= 2), None)
                if dim:
                    plan["compare_dimension"], plan["compare_values"] = dim, filters[dim]
                    filters[dim] = []
                else:
                    plan["intent"] = "clarify"
                    plan["clarify"] = {"question": "What should I compare? Name two suppliers, plants, categories "
                                                   "or periods (e.g. 'Ohio vs Texas', 'July vs August').",
                                       "options": []}
                    return plan
        if plan["intent"] in ("top", "breakdown"):
            gdims = [d for d in dims if d != "month"] or (["month"] if "month" in dims else [])
            m_by = re.search(r"\b(?:by|per|each|across)\s+(\w+)", text)
            if m_by and m_by.group(1) in DIMENSION_WORDS:       # "Texas spend by category" -> category
                gdims = [DIMENSION_WORDS[m_by.group(1)]]
            plan["group_by"] = gdims[0] if gdims else "supplier"
            if re.search(r"\b(top\s*\w*|biggest|largest|highest|smallest|lowest|single)\s+(\w+\s+)?invoices?\b", text) \
                    and not re.search(r"\b(most|fewest|number of) invoices\b", text):
                plan["group_by"] = "row"                       # rank individual invoices
            if plan["group_by"] == "supplier" and not gdims and plan["intent"] != "top":
                plan["notes"].append("No dimension named; ranking suppliers.")
        if plan["intent"] in ("top", "breakdown") and re.search(
                r"\b(most|fewest|least|number of|count of|how many|by number of|by count of)\s+(of\s+)?invoices\b|\binvoice counts?\b", text):
            plan["measure"] = "count"
            if re.search(r"\b(fewest|least)\b", text):
                plan["order"] = "asc"
        if plan["intent"] == "top":
            m = re.search(r"\btop\s*(\d+|" + "|".join(NUMBER_WORDS) + r")\b", text)
            if m:
                plan["top_n"] = int(m.group(1)) if m.group(1).isdigit() else NUMBER_WORDS[m.group(1)]
            else:
                plural = any(t in ("suppliers", "vendors", "plants", "categories", "sites") for t in tokens)
                plan["top_n"] = 5 if plural else 1
            if re.search(r"\b(lowest|smallest|least)\b", text):
                plan["order"] = "asc"
        if plan["intent"] == "breakdown" and re.search(r"\bwhich\b", text) and \
                re.search(r"\b(most|more|highest|biggest|bigger|larger|least|less|lowest|smaller|fewer)\b", text):
            plan["intent"], plan["top_n"] = "top", 1
            if re.search(r"\b(least|less|lowest|smaller|fewer)\b", text):
                plan["order"] = "asc"
        if plan["intent"] == "trend" and dims and any(d != "month" for d in dims) and \
                re.search(r"\b(by|per|each)\s+(plant|supplier|category)", text):
            plan["notes"].append("Trend shown in total; split by month only.")
        if plan["intent"] != "compare" or not plan["compare_periods"]:
            plan["period"] = periods[0] if periods else None
            if len(periods) > 1 and plan["intent"] != "compare":
                plan["notes"].append(f"Several periods mentioned; used the first ({periods[0]['label']}).")

        th = parse_thresholds(question)
        if th:
            plan["amount_filters"] = [{"op": o, "usd": v} for o, v, _ in th]
            plan["notes"].append("Amount filter: " + ", ".join(f"invoice USD {o} {v:,.0f}" for o, v, _ in th)
                                 + " (thresholds read as USD).")
            if plan["intent"] == "total" and re.search(r"\binvoices?\b", text) and \
                    not re.search(r"\b(how much|total|sum|spend|spent|cost)\b", text):
                plan["intent"] = "list"
        cur = parse_display_currency(question)
        if cur and cur != "USD":
            plan["display_currency"] = cur
        if re.search(r"\b(excluding|without|exclude|ex|gross|not including)\b.{0,20}\bcredit", text) or \
                re.search(r"\bgross\b", text):
            plan["exclude_credit"] = True
            plan["notes"].append("Credit notes excluded, as asked (gross spend).")
        if plan["intent"] == "total" and re.match(r"\s*(is|are|does|do|did|was|were|has|have|can|should)\b", text):
            plan["intent"] = "clarify"
            plan["clarify"] = {"question": "That reads as a yes/no question I can't answer reliably from invoice totals. "
                                           "I can give amounts, rankings, splits by supplier/category/plant/month, "
                                           "comparisons and unusual invoices. Could you rephrase? For example: "
                                           "'suppliers by spend in Raw material'.", "options": []}
            return plan

        # Words we could not place anywhere: never answer as if they weren't there.
        # (e.g. "spend on IT software" must not quietly become total spend.)
        acronyms = set()
        if not question.isupper():
            acronyms = {a.lower() for a in re.findall(r"\b[A-Z]{2,4}\b", question)} - {
                "oh", "tx", "usd", "inr", "eur", "gbp", "jpy", "ap", "q1", "q2", "q3", "q4", "h1", "h2", "ytd", "mom"}
            acronyms -= self.index.vocab
        skip = re.compile(r"q[1-4]|h[12]|20\d\d|\d[\d,.]*(k|m|mn|cr)?")
        unknown = [t for i, t in enumerate(clean_tokens)
                   if i not in used and not skip.fullmatch(t) and
                   ((t not in self.vocab and len(t) >= 3) or t in acronyms)]
        if unknown and forced_filters is None and plan["intent"] not in ("anomalies", "renegotiate", "cannot_answer"):
            shown = " ".join(u.upper() if u in acronyms else u for u in unknown)
            plan["intent"] = "clarify"
            plan["clarify"] = {"question": f"I couldn't find '{shown}' in this data: there is no supplier, category or "
                                           f"plant by that name, and I won't answer as if you hadn't asked for it. "
                                           f"Did you mean one of these?", "options": []}
            plan["unknown_terms"] = unknown
            return plan
        if unknown:
            plan["notes"].append("Ignored words I don't recognise: " + ", ".join(f"'{u}'" for u in unknown))
        return plan


# =====================================================================================
#  ENGINE: question_agent
# =====================================================================================
# Question agent: question -> plan -> pandas code -> numbers -> answer text.
#
# Division of labour (the core trust rule):
#   * The interpreter (LLM or rule-based) only decides WHAT is being asked: a plan.
#   * Code turns the plan into pandas code, shown to the user, and runs it on the
#     cleaned data. Every number comes out of that code.
#   * Each number carries a `where` spec (the filters it was computed from) and its
#     source rows, so the verification agent can recompute it independently.
#   * Answer text is filled in only from those numbers, never typed by a model.
#
# Numbers that touch an invoice with a PENDING typo fix are computed twice: as
# recorded, and as if corrected, until a person confirms the real amount.

import re
from datetime import date, datetime, timezone

import pandas as pd

CUR_SYMBOL = {"USD": "$", "INR": "₹", "EUR": "€", "GBP": "£", "JPY": "¥"}
SAFE_BUILTINS = {"len": len, "list": list, "set": set, "sorted": sorted, "round": round, "dict": dict, "str": str}


def fmt_usd(v):
    if v is None or pd.isna(v):
        return "n/a"
    v = round(float(v))
    return f"-${abs(v):,.0f}" if v < 0 else f"${v:,.0f}"


def fmt_pct(v):
    return f"{100 * v:.1f}%"


def fmt_orig(amount, cur):
    sym = CUR_SYMBOL.get(cur)
    a = float(amount)
    s = f"{abs(a):,.0f}" if a == int(a) else f"{abs(a):,.2f}"
    s = ("-" if a < 0 else "") + (f"{sym}{s}" if sym else f"{s} {cur}")
    return s


def fmt_cur(v, cur):
    """Whole units with the currency symbol, e.g. ₹69,846,500."""
    sym = CUR_SYMBOL.get(cur, "")
    v = round(float(v))
    return ("-" if v < 0 else "") + (f"{sym}{abs(v):,}" if sym else f"{abs(v):,} {cur}")


def fmt_value(n):
    return {"count": lambda v: f"{int(v)}", "ratio": fmt_pct}.get(n["kind"], fmt_usd)(n["value"])


def _month_label(m):
    return pd.Timestamp(m + "-01").strftime("%b %Y")


class QuestionAgent:
    def __init__(self, ds: Dataset, interpreter=None):
        self.ds = ds
        df = ds.df
        self.index = EntityIndex(ds.suppliers, ds.categories, ds.plants, ds.supplier_aliases,
                                 rows_of=lambda dim, v: df.loc[df[dim] == v, "row"].tolist())
        self.interpreter = interpreter or RuleInterpreter(self.index, ds.as_of)
        self.pending = ds.pending_corrections()
        self.df_alt = self._alt_frame()

    # ------------------------------------------------------------ scenario data
    def _alt_frame(self):
        """Same data, with PENDING amount corrections applied (only for 'if corrected' numbers)."""
        alt = self.ds.df.copy()
        for row, (_, val) in self.pending.items():
            i = alt.index[alt["row"] == row]
            alt.loc[i, "amount"] = val
            alt.loc[i, "amount_usd"] = round(val / float(alt.loc[i, "fx_units_per_usd"].iloc[0]), 2)
        return alt

    # ------------------------------------------------------------ entry point
    def ask(self, question: str, forced_filters: dict | None = None) -> dict:
        ans = {"question": question, "asked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "data_version": self.ds.version, "raw_sha256": self.ds.manifest["raw_sha256"],
               "interpreter": getattr(self.interpreter, "name", "interpreter"),
               "numbers": [], "code": "", "assumptions": [], "caveats": [], "table": None,
               "details": [], "cited_rows": [], "primary": [], "cleaning": []}
        plan = self.interpreter.interpret(question, forced_filters=forced_filters)
        plan = self.validate_plan(plan)
        ans["plan"] = plan
        ans["notes"] = plan.get("notes", [])
        if plan["intent"] == "clarify":
            return self._clarify(ans, plan)
        if plan["intent"] == "cannot_answer":
            needed = list(plan["missing_data"])
            for p in (plan.get("compare_periods") or []) + ([plan["period"]] if plan.get("period") else []):
                if p["end"] < self.ds.period_start or p["start"] > self.ds.period_end:
                    needed.append(f"invoices for {p['label']} (this file only covers {self.ds.period_start} to "
                                  f"{self.ds.period_end})")
            return self._cannot(ans, plan, needed)
        # period: default = everything in the file; check coverage
        cov_s, cov_e = self.ds.period_start, self.ds.period_end
        periods = plan["compare_periods"] or [plan["period"]]
        if periods == [None]:
            plan["period"] = {"start": cov_s, "end": cov_e, "source": "default",
                              "label": self._default_label(cov_s, cov_e)}
            periods = [plan["period"]]
        for p in periods:
            if p["end"] < cov_s or p["start"] > cov_e:
                return self._cannot(ans, plan, [f"invoices for {p['label']}"],
                                    reason=f"This file only covers invoices dated {cov_s} to {cov_e}, so it has no data "
                                           f"for {p['label']} ({p['start']} to {p['end']}).")
            if p["start"] < cov_s or p["end"] > cov_e:
                ans["caveats"].append(f"You asked about {p['label']} ({p['start']} to {p['end']}), but this file only "
                                      f"covers {cov_s} to {cov_e}; the answer covers only that overlap.")
                p["start"], p["end"] = max(p["start"], cov_s), min(p["end"], cov_e)
        handler = getattr(self, f"_q_{plan['intent']}")
        handler(ans, plan)
        if plan.get("display_currency") and ans["numbers"]:
            self._convert_display(ans, plan["display_currency"])
        if plan.get("missing_data") and plan["intent"] == "renegotiate":
            ans["caveats"].append("Not in this data, so not used: " + "; ".join(plan["missing_data"]) + ".")
        self._assumptions(ans, plan)
        ans["status"] = "answered"
        ans["interpretation"] = self.describe(plan)
        return ans

    # ------------------------------------------------------------ plan checks (same for LLM and rules)
    def validate_plan(self, plan):
        allowed = {"total", "breakdown", "top", "trend", "compare", "share", "count", "average", "anomalies",
                   "renegotiate", "cannot_answer", "clarify", "count_distinct", "list"}
        if plan.get("intent") not in allowed:
            plan["intent"], plan["clarify"] = "clarify", {"question": "I'm not sure what you're asking. Could you rephrase?",
                                                          "options": []}
            return plan
        valid = {"supplier": set(self.ds.suppliers), "category": set(self.ds.categories), "plant": set(self.ds.plants)}
        for dim, vals in plan.get("filters", {}).items():
            bad = [v for v in vals if v not in valid.get(dim, set())]
            if bad:  # an interpreter (e.g. an LLM) named something that isn't in the data: never pass it through
                plan["intent"] = "clarify"
                plan["clarify"] = {"question": f"I couldn't find {dim} {bad} in this data.", "options": []}
                plan["unknown_terms"] = bad
        for k in ("compare_periods", "compare_values", "missing_data", "notes"):
            plan.setdefault(k, [])
        return plan

    @staticmethod
    def _default_label(s, e):
        """'Q3 2026 (July to September 2026, ...)' when the file is exactly one calendar quarter."""
        a, b = pd.Timestamp(s), pd.Timestamp(e)
        if a.day == 1 and a.month in (1, 4, 7, 10) and b == a + pd.offsets.QuarterEnd(0):
            return (f"Q{(a.month - 1) // 3 + 1} {a.year} ({a:%B} to {b:%B %Y} by invoice date: all data in this file)")
        return f"{s} to {e} (all data in this file, by invoice date)"

    def describe(self, plan):
        bits = {"total": "Total spend", "breakdown": f"Spend by {plan.get('group_by')}",
                "top": f"{'Top' if plan.get('order') == 'desc' else 'Bottom'} {plan.get('top_n')} {plan.get('group_by')}(s) by spend",
                "trend": "Spend by month", "compare": "Comparison of spend", "share": "Share of spend",
                "count": "Number of invoices", "average": "Average invoice value (credit notes excluded)",
                "count_distinct": f"Number of {plan.get('group_by')}s with spend", "list": "List of invoices",
                "anomalies": "Unusual or flagged invoices", "renegotiate": "Renegotiation priority (judgement)"}
        s = bits.get(plan["intent"], plan["intent"])
        f = {k: v for k, v in plan["filters"].items() if v}
        if f:
            s += " for " + "; ".join(f"{k} = {', '.join(v)}" for k, v in f.items())
        if plan.get("compare_dimension"):
            s += f", {plan['compare_dimension']}: {' vs '.join(plan['compare_values'])}"
        if plan.get("compare_periods"):
            s += ", " + " vs ".join(p["label"] for p in plan["compare_periods"])
        elif plan.get("period"):
            s += f", {plan['period']['label']}"
        return s

    # ------------------------------------------------------------ code building
    @staticmethod
    def _where(plan, period=None, **extra):
        p = period or plan.get("period")
        w = {"in_spend": True, "date_from": p["start"] if p else None, "date_to": p["end"] if p else None,
             "supplier": list(plan["filters"].get("supplier", [])), "category": list(plan["filters"].get("category", [])),
             "plant": list(plan["filters"].get("plant", [])), "exclude_credit": bool(plan.get("exclude_credit")),
             "rows": None, "amount_filters": list(plan.get("amount_filters") or [])}
        w.update(extra)
        return w

    @staticmethod
    def _filter_code(w, var="d", src="df"):
        lines = [f'{var} = {src}[{src}["include_in_spend"]]   # duplicate copies are excluded from spend']
        if w.get("rows"):
            lines = [f'{var} = {src}[{src}["row"].isin({w["rows"]})]']
        if w.get("date_from"):
            lines.append(f'{var} = {var}[{var}["date"].between("{w["date_from"]}", "{w["date_to"]}")]   # by invoice date')
        for dim in ("supplier", "category", "plant"):
            if w.get(dim):
                lines.append(f'{var} = {var}[{var}["{dim}"].isin({w[dim]!r})]')
        if w.get("exclude_credit"):
            lines.append(f'{var} = {var}[~{var}["is_credit_note"]]   # credit notes are not invoices')
        for f in w.get("amount_filters") or []:
            lines.append(f'{var} = {var}[{var}["amount_usd"] {f["op"]} {f["usd"]:g}]   # invoice amount in USD')
        return lines

    def _run(self, code, scenario="recorded"):
        ns = {"df": self.ds.df if scenario == "recorded" else self.df_alt, "pd": pd, "__builtins__": SAFE_BUILTINS}
        exec(code, ns)  # code is generated by this module from a validated plan, never free text
        return ns

    def _touches_pending(self, rows):
        return sorted(set(rows) & set(self.pending))

    @staticmethod
    def _num(key, label, kind, value, rows, where, scenario="recorded", **kw):
        return {"key": key, "label": label, "kind": kind, "value": None if pd.isna(value) else float(value),
                "rows": [int(r) for r in rows], "where": where, "scenario": scenario, **kw}

    def _both(self, ans, code, harvest):
        """Run code as recorded; if its rows touch a pending correction, run again 'if corrected'."""
        ns = self._run(code)
        nums = harvest(ns, "recorded")
        rows = sorted({r for n in nums for r in n["rows"]})
        hit = self._touches_pending(rows)
        alt = []
        if hit:
            alt = harvest(self._run(code, "if_corrected"), "if_corrected")
            if [(n["label"], n["value"]) for n in alt] == [(n["label"], n["value"]) for n in nums]:
                alt, hit = [], []   # the pending fix doesn't change anything shown (e.g. invoice counts)
        ans["code"] = code
        ans["numbers"] += nums + alt
        ans["cited_rows"] = sorted(set(ans["cited_rows"]) | set(rows))
        return nums, alt, hit

    def _pending_phrase(self, hit):
        parts = []
        for r in hit:
            issue, val = self.pending[r]
            row = self.ds.df[self.ds.df["row"] == r].iloc[0]
            parts.append(f"{row['invoice_id']} is corrected from {fmt_orig(row['amount'], row['currency'])} to "
                         f"{fmt_orig(val, row['currency'])}")
        return " and ".join(parts)

    # ------------------------------------------------------------ intents
    def _q_total(self, ans, plan):
        w = self._where(plan)
        code = "\n".join(self._filter_code(w) + ['value = d["amount_usd"].sum()', 'rows = d["row"].tolist()'])
        label = ("Spend" if any(plan["filters"].values()) else "Total spend") + self._scope(plan)

        def harvest(ns, sc):
            return [self._num(f"total_{sc}", label, "sum", ns["value"], ns["rows"], w, sc)]
        nums, alt, hit = self._both(ans, code, harvest)
        if not nums[0]["rows"]:
            ans["headline"] = f"No invoices match{self._scope(plan)}, so spend is {fmt_usd(0)}."
            return
        ans["primary"] = [nums[0]["key"]]
        ans["headline"] = f"{label}: {fmt_usd(nums[0]['value'])} across {len(nums[0]['rows'])} invoice(s)."
        if hit:
            ans["headline"] = (f"{label}: {fmt_usd(nums[0]['value'])} as recorded, or {fmt_usd(alt[0]['value'])} if "
                               f"{self._pending_phrase(hit)} (pending check with the supplier).")

    def _q_count(self, ans, plan):
        w = self._where(plan)
        code = "\n".join(self._filter_code(w) + ["value = len(d)", 'rows = d["row"].tolist()'])

        def harvest(ns, sc):
            return [self._num("count", "Invoices" + self._scope(plan), "count", ns["value"], ns["rows"], w, sc)]
        nums, _, _ = self._both(ans, code, harvest)
        n = nums[0]
        ans["primary"] = [n["key"]]
        credits = int(self.ds.df[self.ds.df["row"].isin(n["rows"])]["is_credit_note"].sum())
        ans["headline"] = f"{int(n['value'])} invoice(s){self._scope(plan)}" + \
                          (f", including {credits} credit note(s)." if credits else ".")

    def _q_average(self, ans, plan):
        w = self._where(plan, exclude_credit=True)
        code = "\n".join(self._filter_code(w) + ['value = d["amount_usd"].mean()', 'rows = d["row"].tolist()'])

        def harvest(ns, sc):
            return [self._num(f"avg_{sc}", "Average invoice" + self._scope(plan), "avg", ns["value"], ns["rows"], w, sc)]
        nums, alt, hit = self._both(ans, code, harvest)
        ans["primary"] = [nums[0]["key"]]
        ans["headline"] = f"Average invoice{self._scope(plan)}: {fmt_usd(nums[0]['value'])} over {len(nums[0]['rows'])} invoice(s)"
        ans["headline"] += (f" as recorded, or {fmt_usd(alt[0]['value'])} if {self._pending_phrase(hit)}." if hit else ".")
        ans["assumptions"].append("Credit notes are left out of the average, because they are not purchases.")

    def _group_code(self, w, g, top=None, asc=False, measure="spend"):
        lines = self._filter_code(w)
        col = g
        if g == "month":
            lines.append('d = d.assign(month=d["date"].str[:7])')
        lines.append(f'table = d.groupby("{col}")["row"].count()   # number of invoices' if measure == "count"
                     else f'table = d.groupby("{col}")["amount_usd"].sum()')
        lines.append("table = table.sort_index()" if g == "month" else f"table = table.sort_values(ascending={asc})")
        if top:
            lines.append(f"table = table.head({top})")
        lines.append(f'rows_by = d.groupby("{col}")["row"].apply(list)')
        return "\n".join(lines)

    def _group_numbers(self, ns, sc, plan, g, w):
        out = []
        for k, v in ns["table"].items():
            if g == "row":
                rr = self.ds.df[self.ds.df["row"] == k].iloc[0]
                wk = {**w, "rows": [int(k)]}
                label = f"{rr['invoice_id']} ({rr['supplier']}, {rr['date']})"
            elif g == "month":
                s = max(f"{k}-01", w["date_from"])
                e = min((pd.Timestamp(f"{k}-01") + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d"), w["date_to"])
                wk = {**w, "date_from": s, "date_to": e}
                label = _month_label(k)
            else:
                wk = {**w, g: [k]}
                label = k
            kind = "count" if plan.get("measure") == "count" else "sum"
            out.append(self._num(f"{g}={k}|{sc}", label, kind, v, ns["rows_by"][k], wk, sc, group=str(k)))
        return out

    def _grouped(self, ans, plan, top=None):
        g = plan["group_by"]
        w = self._where(plan)
        code = self._group_code(w, g, top=top, asc=plan.get("order") == "asc", measure=plan.get("measure", "spend"))
        nums, alt, hit = self._both(ans, code, lambda ns, sc: self._group_numbers(ns, sc, plan, g, w))
        altmap = {n["group"]: n for n in alt}
        ans["table"] = [{g: n["label"], ("invoices" if n["kind"] == "count" else "spend_usd"): n["value"],
                         **({} if n["kind"] == "count" else {"invoices": len(n["rows"])}),
                         **({"spend_usd_if_corrected": altmap[n["group"]]["value"]} if hit else {})} for n in nums]
        return nums, alt, hit

    def _q_top(self, ans, plan):
        g, n_top = plan["group_by"], plan["top_n"] or 1
        asc = plan.get("order") == "asc"
        # rank on the full table (verification re-ranks independently to check nothing outranks what we show)
        nums, alt, hit = self._grouped(ans, plan)
        keep = n_top + 1 if n_top == 1 else n_top          # for a single answer, also show the runner-up
        rec = nums[:keep]
        cor = sorted(alt, key=lambda x: x["value"] if asc else -x["value"])[:keep]
        # only show the "if corrected" version if it changes what is shown
        if [(x["label"], round(x["value"], 2)) for x in cor] == [(x["label"], round(x["value"], 2)) for x in rec]:
            cor = []
        for i, x in enumerate(rec + cor):
            x["rank_check"] = {"group_by": g, "top_n": n_top if (x in rec[:n_top] or x in cor[:n_top]) else keep,
                               "order": plan.get("order", "desc")}
        ans["numbers"] = rec + cor
        ans["code"] += f"\ntable = table.head({keep})"
        ans["table"] = ans["table"][:keep]
        ans["cited_rows"] = sorted({r for x in ans["numbers"] for r in x["rows"]})
        hit = hit if cor else []
        word = "Biggest" if not asc else "Smallest"
        g = "invoice" if g == "row" else g
        money = fmt_usd
        if plan.get("measure") == "count":
            word = "Most invoices by" if not asc else "Fewest invoices by"
            money = lambda v: f"{int(v)} invoice(s)"  # noqa: E731  (counts, not dollars)
        if n_top == 1 and len(rec) > 1 and abs(rec[0]["value"] - rec[1]["value"]) < 0.005:
            ties = [x for x in nums if abs(x["value"] - rec[0]["value"]) < 0.005]
            ans["numbers"] = ties + cor
            for x in ties:
                x["rank_check"] = {"group_by": g, "top_n": len(ties), "order": plan.get("order", "desc")}
            ans["cited_rows"] = sorted({r for x in ans["numbers"] for r in x["rows"]})
            ans["primary"] = [x["key"] for x in ties]
            ans["headline"] = (f"{word} {g}{self._scope(plan)}: a tie between " + " and ".join(x["label"] for x in ties)
                               + f", with {money(rec[0]['value'])} each.")
            return
        ans["primary"] = [rec[0]["key"]] if n_top == 1 else [x["key"] for x in rec]
        if n_top == 1:
            ans["headline"] = f"{word} {g}{self._scope(plan)}: {rec[0]['label']} with {money(rec[0]['value'])}"
            if cor:
                same = cor[0]["label"] == rec[0]["label"]
                ans["headline"] += (f" as recorded, or {money(cor[0]['value'])} if {self._pending_phrase(hit)}. "
                                    f"{rec[0]['label']} is the {word.lower()} either way." if same else
                                    f" as recorded. If {self._pending_phrase(hit)}, the {word.lower()} becomes "
                                    f"{cor[0]['label']} with {money(cor[0]['value'])}.")
            else:
                ans["headline"] += "."
            if len(rec) > 1:
                ans["details"].append(f"Next: {rec[1]['label']} with {money(rec[1]['value'])}"
                                      + (" (as recorded)." if cor else "."))
        else:
            ans["headline"] = f"{word} {n_top} {g}s{self._scope(plan)}: " + "; ".join(
                f"{i + 1}. {x['label']} {money(x['value'])}" for i, x in enumerate(rec)) + "."
            if cor:
                ans["details"].append(f"If {self._pending_phrase(hit)}: " + "; ".join(
                    f"{i + 1}. {x['label']} {money(x['value'])}" for i, x in enumerate(cor)) + ".")
        self._shown_hit = hit

    def _q_breakdown(self, ans, plan):
        nums, alt, hit = self._grouped(ans, plan)
        g = plan["group_by"]
        what = "Invoices" if plan.get("measure") == "count" else "Spend"
        ans["headline"] = f"{what} by {g}{self._scope(plan)}: " + "; ".join(
            f"{n['label']} {fmt_value(n)}" for n in nums) + "."
        if hit:
            ans["details"].append(f"If {self._pending_phrase(hit)}: " + "; ".join(
                f"{n['label']} {fmt_usd(n['value'])}" for n in alt) + ".")
        missing = sorted(set(getattr(self.ds, f"{g}s", [])) - {n["label"] for n in nums}) if g in ("plant", "category") else []
        if missing:
            ans["details"].append(f"No matching spend for: {', '.join(missing)}.")

    def _q_trend(self, ans, plan):
        nums, alt, hit = self._grouped(ans, plan)
        ans["headline"] = "Spend by month" + self._scope(plan) + ": " + "; ".join(
            f"{n['label']} {fmt_usd(n['value'])}" for n in nums) + "."
        if hit:
            ans["details"].append(f"If {self._pending_phrase(hit)}: " + "; ".join(
                f"{n['label']} {fmt_usd(n['value'])}" for n in alt) + ".")
        if len(nums) >= 2:
            ans["details"].append("Only " + str(len(nums)) + " months of data, so treat this as a direction, not a trend line.")

    def _q_compare(self, ans, plan):
        if plan["compare_periods"]:
            ws = [self._where(plan, period=p) for p in plan["compare_periods"]]
            labels = [p["label"] for p in plan["compare_periods"]]
        else:
            dim = plan["compare_dimension"]
            ws = [self._where(plan, **{dim: [v]}) for v in plan["compare_values"]]
            labels = plan["compare_values"]
        lines = []
        for i, w in enumerate(ws):
            lines += self._filter_code(w, var=f"d{i}")
            lines += [f'value{i} = d{i}["amount_usd"].sum()', f'rows{i} = d{i}["row"].tolist()']
        lines.append("difference = value0 - value1")
        code = "\n".join(lines)

        def harvest(ns, sc):
            a = self._num(f"cmp0|{sc}", labels[0], "sum", ns["value0"], ns["rows0"], ws[0], sc)
            b = self._num(f"cmp1|{sc}", labels[1], "sum", ns["value1"], ns["rows1"], ws[1], sc)
            dif = self._num(f"diff|{sc}", f"{labels[0]} minus {labels[1]}", "difference", ns["difference"],
                            a["rows"] + b["rows"], None, sc, components=[a["key"], b["key"]])
            return [a, b, dif]
        nums, alt, hit = self._both(ans, code, harvest)
        a, b, dif = nums
        ans["primary"] = [a["key"], b["key"]]

        def sentence(a, b, dif):
            if abs(dif["value"]) < 0.5:
                return f"{a['label']} {fmt_usd(a['value'])} and {b['label']} {fmt_usd(b['value'])} are equal"
            hi, lo = (a, b) if dif["value"] > 0 else (b, a)
            return (f"{a['label']} {fmt_usd(a['value'])} vs {b['label']} {fmt_usd(b['value'])}: {hi['label']} is higher "
                    f"by {fmt_usd(abs(dif['value']))}")
        ans["headline"] = sentence(a, b, dif) + self._scope(plan, skip_period=bool(plan["compare_periods"])) + \
            (" (as recorded)." if hit else ".")
        if hit:
            ans["details"].append(f"If {self._pending_phrase(hit)}: " + sentence(*alt) + ".")
            if (dif["value"] > 0) != (alt[2]["value"] > 0):
                ans["details"].append("The ranking flips depending on that one invoice, so confirm it before acting.")
        ans["table"] = [{"item": n["label"], "spend_usd": n["value"], "invoices": len(n["rows"])} for n in (a, b)]

    def _q_share(self, ans, plan):
        num_w = self._where(plan)
        den_filters = {k: list(v) for k, v in plan["filters"].items()}
        for dim in ("supplier", "plant", "category"):
            if den_filters.get(dim):
                den_filters[dim] = []
                dropped = dim
                break
        else:
            dropped = None
        den_w = {**num_w, **den_filters}
        code = "\n".join(self._filter_code(num_w, var="part") + self._filter_code(den_w, var="base") +
                         ['part_value = part["amount_usd"].sum()', 'base_value = base["amount_usd"].sum()',
                          "share = part_value / base_value", 'part_rows = part["row"].tolist()',
                          'base_rows = base["row"].tolist()'])
        part_label = ", ".join(sum(plan["filters"].values(), [])) or "selection"
        base_label = "total spend" + (f" in {', '.join(sum(den_filters.values(), []))}" if any(den_filters.values()) else "")

        def harvest(ns, sc):
            p = self._num(f"part|{sc}", f"{part_label} spend", "sum", ns["part_value"], ns["part_rows"], num_w, sc)
            b = self._num(f"base|{sc}", base_label, "sum", ns["base_value"], ns["base_rows"], den_w, sc)
            s = self._num(f"share|{sc}", f"{part_label} share of {base_label}", "ratio", ns["share"], ns["base_rows"],
                          None, sc, components=[p["key"], b["key"]])
            return [p, b, s]
        nums, alt, hit = self._both(ans, code, harvest)
        p, b, s = nums
        ans["primary"] = [s["key"]]
        per = plan["period"]["label"].split(" (")[0]
        ans["headline"] = (f"{part_label} is {fmt_pct(s['value'])} of {base_label} ({fmt_usd(p['value'])} of "
                           f"{fmt_usd(b['value'])}, {per})" + (" as recorded." if hit else "."))
        if hit:
            pa, ba, sa = alt
            ans["details"].append(f"If {self._pending_phrase(hit)}: {fmt_pct(sa['value'])} ({fmt_usd(pa['value'])} of "
                                  f"{fmt_usd(ba['value'])}).")
        if dropped is None:
            ans["details"].append("No supplier, plant or category named, so this is 100% by definition.")

    def _q_count_distinct(self, ans, plan):
        g = plan["group_by"]
        w = self._where(plan)
        code = "\n".join(self._filter_code(w) + [f'value = d["{g}"].nunique()', 'rows = d["row"].tolist()',
                                                  f'table = d.groupby("{g}")["amount_usd"].sum().sort_values(ascending=False)'])
        ns = self._run(code)
        ans["code"] = code
        n = self._num("distinct", f"Number of {g}s", "distinct", ns["value"], ns["rows"], w, group_by=g)
        ans["numbers"].append(n)
        ans["primary"] = [n["key"]]
        ans["cited_rows"] = sorted(n["rows"])
        ans["headline"] = f"{int(n['value'])} {g}(s) with spend{self._scope(plan)}: " + ", ".join(ns["table"].index) + "."
        ans["details"].append("Ask 'spend by " + g + "' to see the amount for each.")

    def _q_list(self, ans, plan):
        w = self._where(plan)
        code = "\n".join(self._filter_code(w) + ['d = d.sort_values("date")', 'value = d["amount_usd"].sum()',
                                                  'rows = d["row"].tolist()'])

        def harvest(ns, sc):
            out = [self._num(f"total|{sc}", "Total" + self._scope(plan), "sum", ns["value"], ns["rows"], w, sc)]
            src = self.ds.df if sc == "recorded" else self.df_alt
            for r in ns["rows"]:
                rr = src[src["row"] == r].iloc[0]
                out.append(self._num(f"row{r}|{sc}", f"{rr['invoice_id']}", "sum", rr["amount_usd"], [r],
                                     {**w, "rows": [r]}, sc))
            return out
        nums, alt, hit = self._both(ans, code, harvest)
        df = self.ds.df.set_index("row")
        tot = nums[0]
        ans["primary"] = [tot["key"]]
        alt_txt = ""
        if hit:
            alt_txt = (f" as recorded; if {self._pending_phrase(hit)}, no invoice matches." if not alt[0]["rows"] else
                       f" as recorded ({len(alt[0]['rows'])} invoice(s), {fmt_usd(alt[0]['value'])}, if "
                       f"{self._pending_phrase(hit)}).")
        ans["headline"] = (f"{len(tot['rows'])} invoice(s){self._scope(plan)}, totalling {fmt_usd(tot['value'])}" +
                           (alt_txt or "."))
        for n in nums[1:]:
            r = df.loc[n["rows"][0]]
            extra = f" (original {fmt_orig(r['amount'], r['currency_raw'])})" if r["currency_raw"] != "USD" else ""
            flag = " [credit note]" if r["is_credit_note"] else (" [pending check]" if r["open_issues"] else "")
            ans["details"].append(f"{r['invoice_id']} · {r['date']} · {r['supplier']} · {r['plant']} · "
                                  f"{fmt_usd(n['value'])}{extra}{flag}")

    def _q_anomalies(self, ans, plan):
        df = self.ds.df
        code = "\n".join([
            'duplicates = df[df["ap_follow_up"] != ""]          # excluded copies: possible double payment',
            'pending = df[df["open_issues"] != ""]              # flagged, waiting for a person to check',
            'credits = df[df["include_in_spend"] & df["is_credit_note"]]',
            'converted = df[df["include_in_spend"] & (df["currency_raw"] != "USD")]',
            'merged = df[df["supplier_raw"] != df["supplier"]]',
        ])
        ns = self._run(code)
        ans["code"] = code
        items = []

        def row_num(r, key, sc="recorded", in_spend=True):
            src = self.ds.df if sc == "recorded" else self.df_alt
            rr = src[src["row"] == r].iloc[0]
            n = self._num(f"{key}|{sc}", f"{rr['invoice_id']} (row {r})", "sum", rr["amount_usd"], [r],
                          {"in_spend": in_spend, "rows": [r], "date_from": None, "date_to": None, "supplier": [],
                           "category": [], "plant": [], "exclude_credit": False}, sc)
            ans["numbers"].append(n)
            ans["cited_rows"] = sorted(set(ans["cited_rows"]) | {r})
            return n
        for _, r in ns["duplicates"].iterrows():
            n = row_num(r["row"], f"dup{r['row']}", in_spend=False)
            items.append(f"Duplicate: {r['invoice_id']} ({r['supplier']}, {r['date']}) appears twice. The extra copy "
                         f"({fmt_usd(n['value'])}, row {r['row']}) is excluded from spend; accounts payable should check "
                         f"whether it was paid twice and recover it.")
        for _, r in ns["pending"].iterrows():
            n = row_num(r["row"], f"pend{r['row']}")
            ids = r["open_issues"].split(";")
            issue = next(i for i in self.ds.review["issues"] if i["issue_id"] == ids[0])
            msg = (f"Unconfirmed: {r['invoice_id']} ({r['supplier']}) is {fmt_usd(n['value'])} as recorded, far out of line "
                   f"with this supplier's other invoices (data check {issue['issue_id']}: {issue['title'].split(': ')[0]}).")
            if r["row"] in self.pending:
                c = row_num(r["row"], f"pend{r['row']}", sc="if_corrected")
                msg += f" If corrected it would be {fmt_usd(c['value'])}. Still pending: check with the supplier."
            items.append(msg)
        for _, r in ns["credits"].iterrows():
            n = row_num(r["row"], f"cr{r['row']}")
            items.append(f"Credit note: {r['invoice_id']} ({r['supplier']}) for {fmt_usd(n['value'])}, treated as reducing "
                         f"spend (assumption). Worth confirming what it was for.")
        for _, r in ns["converted"].iterrows():
            n = row_num(r["row"], f"fx{r['row']}")
            items.append(f"Foreign currency: {r['invoice_id']} ({r['supplier']}) is {fmt_orig(r['amount'], r['currency_raw'])}, "
                         f"counted as {fmt_usd(n['value'])} at {r['fx_units_per_usd']:g} {r['currency_raw']}/USD (assumed rate).")
        for raw, canon in ns["merged"][["supplier_raw", "supplier"]].drop_duplicates().itertuples(index=False):
            items.append(f"Name variant: '{raw}' was merged into '{canon}'.")
        ans["headline"] = f"{len(items)} thing(s) worth knowing in this data:" if items else "Nothing unusual flagged."
        ans["details"] = items

    def _q_renegotiate(self, ans, plan):
        w = self._where(plan)
        code = "\n".join(self._filter_code(w) + [
            'by_supplier = d.groupby("supplier").agg(spend=("amount_usd", "sum"), invoices=("row", "size"),',
            '                                       categories=("category", lambda s: sorted(set(s))),',
            '                                       plants=("plant", lambda s: sorted(set(s))),',
            '                                       months=("date", lambda s: s.str[:7].nunique()))',
            'by_supplier = by_supplier.sort_values("spend", ascending=False)',
            'total = d["amount_usd"].sum()',
            'by_supplier["share"] = by_supplier["spend"] / total',
            'suppliers_per_category = d.groupby("category")["supplier"].nunique()',
            'rows_by = d.groupby("supplier")["row"].apply(list)',
            'all_rows = d["row"].tolist()',
        ])

        def harvest(ns, sc):
            out = [self._num(f"total|{sc}", "Total spend", "sum", ns["total"], ns["all_rows"], w, sc)]
            for s_, r in ns["by_supplier"].head(3).iterrows():
                sw = {**w, "supplier": [s_]}
                sp = self._num(f"spend:{s_}|{sc}", f"{s_} spend", "sum", r["spend"], ns["rows_by"][s_], sw, sc)
                sh = self._num(f"share:{s_}|{sc}", f"{s_} share", "ratio", r["share"], ns["all_rows"], None, sc,
                               components=[sp["key"], f"total|{sc}"])
                out += [sp, sh]
            return out
        nums, alt, hit = self._both(ans, code, harvest)
        ns = self._run(code)
        bs, spc = ns["by_supplier"], ns["suppliers_per_category"]
        rec = {n["key"]: n for n in nums}
        altk = {n["key"].replace("|if_corrected", ""): n for n in alt}
        top = list(bs.index[:2])
        lines = []
        for rank, s_ in enumerate(top, 1):
            r = bs.loc[s_]
            sole = [c for c in r["categories"] if spc[c] == 1]
            reasons = [f"{fmt_usd(rec[f'spend:{s_}|recorded']['value'])} of spend, "
                       f"{fmt_pct(rec[f'share:{s_}|recorded']['value'])} of the total"
                       + (f" as recorded ({fmt_usd(altk[f'spend:{s_}']['value'])}, "
                          f"{fmt_pct(altk[f'share:{s_}']['value'])} if {self._pending_phrase(hit)})"
                          if hit and f"spend:{s_}" in altk else "")]
            reasons.append(f"{int(r['invoices'])} invoices across {int(r['months'])} month(s): steady, repeat volume to negotiate with")
            if len(r["plants"]) > 1:
                reasons.append(f"supplies {len(r['plants'])} plants ({', '.join(r['plants'])}): volume can be pooled into one deal")
            if sole:
                reasons.append(f"the only supplier for {', '.join(sole)} in this data: you depend on them, so line up an "
                               f"alternative quote before pushing hard")
            lines.append(f"{rank}. {s_}: " + "; ".join(reasons) + ".")
        ans["headline"] = f"Suggestion: start with {top[0]}, then {top[1]}. This is a suggestion; you decide." \
            if len(top) > 1 else f"Suggestion: start with {top[0]}. This is a suggestion; you decide."
        ans["details"] = lines
        if hit:
            same = list(ans_rank(alt)) [:1] == top[:1] if alt else True
            ans["details"].append(f"{top[0]} stays first even if {self._pending_phrase(hit)}." if same else
                                  "The order changes if the pending invoice is corrected; confirm it first.")
        ans["assumptions"] += [
            "Spend size is used as the measure of savings potential: the same % saving is worth most on the biggest spend.",
            "Assumes alternative suppliers exist for these categories (not in this data).",
            "Based on one quarter of invoices; one quarter may not represent the full year.",
        ]

    # ------------------------------------------------------------ non-answers
    def _clarify(self, ans, plan):
        c = plan["clarify"]
        if not c.get("options") and plan.get("unknown_terms"):
            from difflib import get_close_matches
            term = " ".join(plan["unknown_terms"])
            pool = {**{s: "supplier" for s in self.ds.suppliers}, **{c_: "category" for c_ in self.ds.categories},
                    **{p: "plant" for p in self.ds.plants}}
            close = get_close_matches(term, list(pool), n=3, cutoff=0.5) or (self.ds.categories + self.ds.suppliers)[:6]
            c["options"] = [{"label": f"{pool[v].capitalize()}: {v}", "filters": {pool[v]: [v]}} for v in close]
        ans.update(status="clarify", headline=c["question"], clarify=c,
                   interpretation="Needs clarification before answering")
        return ans

    def _cannot(self, ans, plan, needed, reason=None):
        have = (f"This data has invoice id, date, supplier, category, plant, amount and currency for "
                f"{self.ds.period_start} to {self.ds.period_end}.")
        ans.update(status="cannot_answer",
                   headline=(reason or "I can't answer that from this data.") + " I won't guess.",
                   details=[have, "To answer it I would need: " + "; ".join(needed) + "."],
                   interpretation=self.describe(plan) if plan.get("intent") != "cannot_answer" else "Not answerable from this data")
        if plan.get("filters") and any(plan["filters"].values()):
            prep = {"supplier": "with", "category": "on", "plant": "at"}
            k, v = next((k, v) for k, v in plan["filters"].items() if v)
            ans["details"].append(f"What I can answer from this file: e.g. 'spend {prep[k]} {v[0]} in "
                                  f"{pd.Timestamp(self.ds.period_start):%B}–{pd.Timestamp(self.ds.period_end):%B %Y}'.")
        return ans


    def approved_rate(self, cur):
        """The approved 'units per USD' for a currency, from the review decisions (None if none approved)."""
        for i in self.ds.review["issues"]:
            if i["status"] == "approved" and i["suggested_fix"]["action"] == "convert_currency":
                p = {**i["suggested_fix"]["params"], **i.get("param_overrides", {})}
                if p.get("currency") == cur and p.get("units_per_usd"):
                    return float(p["units_per_usd"]), i
        return None, None

    def _convert_display(self, ans, cur):
        """'... in rupees': USD stays the reporting currency; each money figure is ALSO shown in the asked currency
        at the approved rate (verified as USD x rate, and a live formula in Excel)."""
        rate, issue = self.approved_rate(cur)
        if not rate:
            ans["caveats"].append(f"You asked for {cur}, but no {cur} rate has been approved, so amounts are shown in USD "
                                  f"only. Approve a rate in the approval queue to see {cur}.")
            return
        conv = []
        for n in ans["numbers"]:
            if n["kind"] in ("sum", "avg", "difference"):
                conv.append(self._num(n["key"] + f"|{cur}", f"{n['label']} in {cur}", "converted", n["value"] * rate,
                                      n["rows"], None, n["scenario"], components=[n["key"]], rate=rate, currency=cur))
        ans["numbers"] += conv
        primary_c = [c["key"] for c in conv if c["components"][0] in ans.get("primary", [])]
        ans["primary"] = ans.get("primary", []) + primary_c
        shown = [c for c in conv if c["scenario"] == "recorded"][:6]
        alt_of = {c["components"][0].replace("if_corrected", "recorded"): c for c in conv if c["scenario"] == "if_corrected"}

        def one(c):
            t = alt_of.get(c["components"][0])
            extra = f" ({fmt_cur(t['value'], cur)} if corrected)" if t and abs(t["value"] - c["value"]) > 0.5 else ""
            return f"{c['label'].replace(' in ' + cur, '')} {fmt_cur(c['value'], cur)}{extra}"
        ans["details"].append(f"In {cur} at {rate:g} {cur}/USD (the approved rate, an assumption): " +
                              "; ".join(one(c) for c in shown) + ".")
        ans["code"] += f"\n# shown in {cur}: each USD figure x {rate:g} ({cur} per USD, approved in {issue['issue_id']})"
        ans["assumptions"].append(f"USD is the reporting currency; {cur} figures use {rate:g} {cur}/USD, approved by "
                                  f"{issue.get('decided_by')} ({issue['issue_id']}). Invoices originally in {cur} would "
                                  f"show their original amount in the citations.")

    def _cleaning(self, ans):
        """Approved fixes that affected this answer, in plain words (rows behind the numbers, plus excluded
        rows that would otherwise have been counted)."""
        df = self.ds.df
        cited = set(ans["cited_rows"])
        excl = set()
        for n in ans["numbers"]:
            w = n.get("where")
            if not w or not w.get("in_spend"):
                continue
            sub = df[~df["include_in_spend"]]
            if w.get("date_from"):
                sub = sub[sub["date"].between(w["date_from"], w["date_to"])]
            for dim in ("supplier", "category", "plant"):
                if w.get(dim):
                    sub = sub[sub[dim].isin(w[dim])]
            excl |= set(sub["row"])
        byrow = df.set_index("row")
        notes = []
        for i in self.ds.review["issues"]:
            if i["status"] != "approved":
                continue
            p = {**i["suggested_fix"]["params"], **i.get("param_overrides", {})}
            fix_rows = set(int(r) for r in (p.get("rows") or ([p["row"]] if "row" in p else i["rows"])))
            chk, act = i["check"], i["suggested_fix"]["action"]
            if act == "convert_currency":
                hit = sorted(fix_rows & cited)
                if hit:
                    parts = [f"{byrow.at[r, 'invoice_id']} {fmt_orig(byrow.at[r, 'amount'], byrow.at[r, 'currency_raw'])} "
                             f"= {fmt_usd(byrow.at[r, 'amount_usd'])}" for r in hit]
                    notes.append(f"{len(hit)} invoice(s) converted from {p['currency']} at {float(p['units_per_usd']):g} "
                                 f"{p['currency']}/USD ({'; '.join(parts)}). The rate is an assumption, editable in the "
                                 f"approval queue; {_approver(i)}.")
            elif act == "exclude_rows":
                hit = sorted(fix_rows & excl)
                if hit:
                    ids = ", ".join(f"{byrow.at[r, 'invoice_id']} (row {r})" for r in hit)
                    why = ("duplicate copy excluded, possible double payment for accounts payable to recover"
                           if chk.startswith("duplicate") else f"excluded ({i['title']})")
                    notes.append(f"{len(hit)} {why}: {ids}; {_approver(i)}.")
            elif act == "set_supplier":
                hit = sorted(fix_rows & cited)
                if hit:
                    raws = sorted({byrow.at[r, "supplier_raw"] for r in hit})
                    notes.append(f"{len(hit)} invoice(s) recorded as {', '.join(repr(x) for x in raws)} counted under "
                                 f"'{p['value']}'; {_approver(i)}.")
            elif act == "tag_credit_note":
                for r in sorted(fix_rows & cited):
                    notes.append(f"{byrow.at[r, 'invoice_id']} ({fmt_usd(byrow.at[r, 'amount_usd'])}) treated as a credit "
                                 f"note that reduces spend (assumption); {_approver(i)}.")
            elif act != "confirm":
                hit = sorted(fix_rows & (cited | excl))
                if hit:
                    notes.append(f"{i['issue_id']}: {i['suggested_fix']['description']} Rows {hit}; {_approver(i)}.")
        ans["cleaning"] = notes

    # ------------------------------------------------------------ helpers
    def _scope(self, plan, skip_period=False):
        prep = {"supplier": "with", "category": "on", "plant": "at"}
        s = "".join(f" {prep[k]} {' / '.join(v)}" for k, v in plan["filters"].items() if v)
        words = {">": "over", ">=": "of at least", "<": "under", "<=": "of at most"}
        for f in plan.get("amount_filters") or []:
            s += f" (invoices {words[f['op']]} {fmt_usd(f['usd'])})"
        if plan.get("period") and not skip_period:
            s += f", {plan['period']['label'].split(' (')[0]}"
        return s

    def _assumptions(self, ans, plan):
        df = self.ds.df
        rows = df[df["row"].isin(ans["cited_rows"])]
        p = plan.get("period")
        if p and plan["intent"] != "anomalies":
            ans["assumptions"].insert(0, f"Period: {p['label']}.")
        for cp in plan.get("compare_periods") or []:
            ans["assumptions"].append(f"Period: {cp['label']} ({cp['start']} to {cp['end']}, by invoice date).")
        if plan.get("exclude_credit"):
            ans["assumptions"].append("Credit notes are excluded (gross spend), as you asked.")
        for f in plan.get("amount_filters") or []:
            ans["assumptions"].append(f"Amount filter: invoice value {f['op']} {fmt_usd(f['usd'])}, read as USD and applied "
                                      f"after currency conversion (so rupee invoices are compared in USD).")
        self._cleaning(ans)
        shown_alt = any(n["scenario"] == "if_corrected" for n in ans["numbers"])
        for r in (self._touches_pending(ans["cited_rows"]) if shown_alt else []):
            issue, val = self.pending[r]
            ans["caveats"].append(f"{issue['issue_id']} is still pending: {self._pending_phrase([r])} only if the supplier "
                                  f"confirms. Numbers are shown both ways until then.")


def _approver(i):
    return f"approved by {i.get('decided_by') or 'reviewer'}"


def ans_rank(alt):
    """Supplier order in the 'if corrected' scenario, from the harvested spend numbers."""
    spend = [n for n in alt if n["key"].startswith("spend:")]
    return [n["label"].replace(" spend", "") for n in sorted(spend, key=lambda n: -n["value"])]



# =====================================================================================
#  ENGINE: verify
# =====================================================================================
# Verification agent: every number is recomputed a second, independent way before it is shown.
#
# Independence is deliberate:
#   * Primary path  = pandas code from the question agent, using the cleaned `amount_usd` column.
#   * Second path   = this file: re-reads clean.csv with Python's csv module (no pandas), re-reads the
#     review snapshot from disk, applies each number's filters row by row, recomputes USD as
#     amount / fx rate from the raw-converted amount, and adds up with math.fsum.
# For each number it checks:
#   1. the SET of cited rows equals the set the independent filter finds (nothing missing, nothing extra);
#   2. the value matches (to the cent; counts exactly; ratios/differences from verified parts);
#   3. for "top N" answers, an independent ranking puts the same names in the top N.
# Then the answer text is scanned: every $ amount and % in it must be one of the verified numbers
# (or a row amount straight from the data). If anything fails, the answer is withheld and the
# failure is logged.

import csv
import json
import math
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

TOL = 0.01


def _load_rows(clean_path):
    with open(clean_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["row"] = int(r["row"])
        r["_in"] = r["include_in_spend"].strip().lower() == "true"
        r["_credit"] = r["is_credit_note"].strip().lower() == "true"
    return rows


def _pending_from_disk(snapshot_path):
    review = json.loads(Path(snapshot_path).read_text())
    out = {}
    for i in review["issues"]:
        p = i["suggested_fix"]["params"]
        if i["status"] == "pending" and i["suggested_fix"]["action"] == "set_amount" and p.get("value") is not None:
            out[int(p["row"])] = float(p["value"])
    return out


def _vusd(r, scenario, pending):
    try:
        amount = float(r["amount"])
        fx = float(r["fx_units_per_usd"])
    except (TypeError, ValueError):
        return None
    if scenario == "if_corrected" and r["row"] in pending:
        amount = pending[r["row"]]
    return round(amount / fx, 2)


_OPS = {">": lambda a, b: a > b, ">=": lambda a, b: a >= b, "<": lambda a, b: a < b, "<=": lambda a, b: a <= b}


def _matches(r, w, usd=None):
    if w.get("in_spend") and not r["_in"]:
        return False
    if w.get("rows") and r["row"] not in w["rows"]:
        return False
    if w.get("date_from") and not (w["date_from"] <= r["date"] <= w["date_to"]):
        return False
    for dim in ("supplier", "category", "plant"):
        if w.get(dim) and r[dim] not in w[dim]:
            return False
    if w.get("exclude_credit") and r["_credit"]:
        return False
    for f in w.get("amount_filters") or []:
        if usd is None or not _OPS[f["op"]](usd, f["usd"]):
            return False
    return True


def verify_answer(ans: dict, ds, log_dir=None) -> dict:
    rows = _load_rows(ds.clean_path)
    pending = _pending_from_disk(Path(ds.clean_path).parent / "review_snapshot.json")
    results, ok_values = [], {}
    for n in ans["numbers"]:
        res = {"key": n["key"], "label": n["label"], "scenario": n["scenario"], "kind": n["kind"],
               "app_value": n["value"], "checks": []}
        if n["kind"] == "distinct":
            sel = [r for r in rows if _matches(r, n["where"], _vusd(r, n["scenario"], pending))]
            same_rows = sorted(r["row"] for r in sel) == sorted(n["rows"])
            indep = float(len({r[n["group_by"]] for r in sel}))
            res["independent_value"] = indep
            res["checks"] += [{"check": "cited rows = rows found independently", "ok": same_rows, "detail": ""},
                              {"check": "distinct count recomputed independently", "ok": indep == n["value"],
                               "detail": f"app {n['value']} vs independent {indep}"}]
        elif n["kind"] in ("sum", "count", "avg"):
            sel = [r for r in rows if _matches(r, n["where"], _vusd(r, n["scenario"], pending))]
            ids = sorted(r["row"] for r in sel)
            same_rows = ids == sorted(n["rows"])
            res["checks"].append({"check": "cited rows = rows found independently", "ok": same_rows,
                                  "detail": "" if same_rows else f"app {sorted(n['rows'])} vs independent {ids}"})
            vals = [_vusd(r, n["scenario"], pending) for r in sel]
            if any(v is None for v in vals):
                res["checks"].append({"check": "every row has a USD value", "ok": False,
                                      "detail": "some rows have no approved USD conversion"})
                indep = None
            elif n["kind"] == "sum":
                indep = math.fsum(vals)
            elif n["kind"] == "count":
                indep = float(len(vals))
            else:
                indep = math.fsum(vals) / len(vals) if vals else None
            res["independent_value"] = indep
            good = indep is not None and n["value"] is not None and abs(indep - n["value"]) <= TOL
            res["checks"].append({"check": "value recomputed independently (csv + fsum)", "ok": good,
                                  "detail": f"app {n['value']} vs independent {indep}"})
        elif n["kind"] == "converted":
            a = ok_values.get(n["components"][0])
            indep = None if a is None else a * n["rate"]
            res["independent_value"] = indep
            good = indep is not None and abs(indep - n["value"]) <= 0.5
            res["checks"].append({"check": f"USD figure (independently verified) x approved rate {n['rate']:g}",
                                  "ok": good, "detail": f"app {n['value']} vs independent {indep}"})
        elif n["kind"] in ("ratio", "difference"):
            a, b = (ok_values.get(k) for k in n["components"])
            if a is None or b is None:
                indep = None
            else:
                indep = (a / b if b else None) if n["kind"] == "ratio" else a - b
            res["independent_value"] = indep
            tol = 1e-9 if n["kind"] == "ratio" else TOL
            good = indep is not None and abs(indep - n["value"]) <= tol
            res["checks"].append({"check": f"{n['kind']} recomputed from independently verified parts", "ok": good,
                                  "detail": f"app {n['value']} vs independent {indep}"})
        if n.get("rank_check") and n["rank_check"]["group_by"] != "month":
            rc = n["rank_check"]
            base = {**n["where"], rc["group_by"]: []}
            if rc["group_by"] == "row":
                base = {**n["where"], "rows": None}
            totals = defaultdict(float)
            for r in rows:
                if _matches(r, base, _vusd(r, n["scenario"], pending)):
                    if n["kind"] == "count":
                        totals[r[rc["group_by"]]] += 1
                    else:
                        v = _vusd(r, n["scenario"], pending)
                        totals[r[rc["group_by"]]] += v if v is not None else float("nan")
            order = sorted(totals.items(), key=lambda kv: -kv[1] if rc["order"] == "desc" else kv[1])
            cutoff = order[min(rc["top_n"], len(order)) - 1][1]
            in_top = (n["value"] >= cutoff - TOL) if rc["order"] == "desc" else (n["value"] <= cutoff + TOL)
            res["checks"].append({"check": f"independent ranking puts it in the top {rc['top_n']}", "ok": in_top,
                                  "detail": ", ".join(f"{k} {v:,.2f}" for k, v in order[:rc['top_n'] + 1])})
        res["ok"] = all(c["ok"] for c in res["checks"]) and bool(res["checks"])
        if res["ok"]:
            ok_values[n["key"]] = res.get("independent_value")
        results.append(res)

    # every $ or % in the text must be a verified number or a value straight from a cited row
    allowed = set()
    for n, res in zip(ans["numbers"], results):
        if res["ok"] and n["value"] is not None:
            if n["kind"] == "ratio":
                allowed.add(fmt_pct(n["value"]))
            elif n["kind"] in ("sum", "avg", "difference"):
                allowed |= {fmt_usd(n["value"]), fmt_usd(abs(n["value"]))}
            elif n["kind"] == "converted":
                allowed |= {fmt_cur(n["value"], n["currency"]), fmt_cur(abs(n["value"]), n["currency"])}
    for f in (ans.get("plan") or {}).get("amount_filters") or []:
        allowed.add(fmt_usd(f["usd"]))   # thresholds the user typed
            # counts are not $ or %: a count shown with a $ sign is caught as unverified
    by_row = {r["row"]: r for r in rows}
    for rid in ans["cited_rows"]:
        r = by_row[rid]
        u = _vusd(r, "recorded", pending)
        if u is not None:
            allowed |= {fmt_usd(u), fmt_usd(abs(u))}
        try:
            allowed.add(fmt_orig(float(r["amount"]), r["currency_raw"]))
        except ValueError:
            pass  # missing amount: nothing to allow
        if rid in pending:
            allowed |= {fmt_orig(pending[rid], r["currency_raw"]), fmt_usd(_vusd(r, "if_corrected", pending))}
    text = " ".join([ans.get("headline", "")] + ans.get("details", []) + ans.get("assumptions", []) +
                    ans.get("caveats", []) + ans.get("cleaning", []))
    found = re.findall(r"-?[$₹€£¥]\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?%", text)
    ungrounded = sorted({t for t in found if t not in allowed})
    text_check = {"check": "every $ / % in the answer text is a verified number", "ok": not ungrounded,
                  "detail": f"{len(found)} figures checked" + (f"; not verified: {ungrounded}" if ungrounded else "")}

    verified = all(r["ok"] for r in results) and text_check["ok"]
    if ans.get("status") != "answered":
        verified = None  # nothing numeric to verify (clarify / cannot answer)
    out = {"status": "verified" if verified else ("not_applicable" if verified is None else "couldnt_verify"),
           "numbers": results, "text_check": text_check,
           "method": "independent re-read of clean.csv with csv module; USD = amount / fx; math.fsum; row-set match",
           "verified_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if log_dir:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        with open(Path(log_dir) / "verification_log.jsonl", "a") as f:
            f.write(json.dumps({"at": out["verified_at"], "question": ans["question"], "status": out["status"],
                                "data_version": ans.get("data_version"),
                                "failures": [{"label": r["label"], "scenario": r["scenario"],
                                              "checks": [c for c in r["checks"] if not c["ok"]]}
                                             for r in results if not r["ok"]] +
                                            ([text_check] if not text_check["ok"] else [])}) + "\n")
    return out


def finalise(ans: dict, ds, log_dir=None) -> dict:
    """Attach verification; withhold the answer if anything fails."""
    v = verify_answer(ans, ds, log_dir)
    ans["verification"] = v
    if v["status"] == "couldnt_verify":
        ans["withheld_headline"] = ans.get("headline")
        ans["withheld_table"] = ans.get("table")
        ans["table"] = None          # never show an unverified number, in text or in a table
        ans["status"] = "couldnt_verify"
        no_usd = sorted({r for n in ans["numbers"] for r in n["rows"]
                         if r in set(ds.df.loc[ds.df["amount_usd"].isna(), "row"])})
        if no_usd:
            curs = sorted({c or "missing currency" for c in ds.df.loc[ds.df["row"].isin(no_usd), "currency_raw"]})
            ans["headline"] = (f"Couldn't verify this answer: {len(no_usd)} invoice(s) in it (rows {no_usd}, "
                               f"{', '.join(curs)}) have no approved USD value yet, so any total would be wrong. "
                               f"Approve a conversion rate (or the missing amount) in the Approval queue first.")
        else:
            ans["headline"] = ("Couldn't verify this answer: the second, independent calculation did not match, so "
                               "I'm not showing a number. This has been logged for review.")
        ans["details"] = []
    return ans


# ------------------------------------------------------------------ data check numbers (approval queue / findings)
def _raw_rows_independent(raw_path):
    """Re-read the RAW upload without pandas: csv module (or openpyxl for Excel). Row numbers follow the same rule
    as the loader (blank lines are skipped, first data row = 2)."""
    p = Path(raw_path)
    if p.suffix.lower() in (".xlsx", ".xlsm"):
        from openpyxl import load_workbook
        ws = load_workbook(p, read_only=True, data_only=True).active
        table = [["" if c is None else str(c) for c in r] for r in ws.iter_rows(values_only=True)]
    else:
        with open(p, newline="", encoding="utf-8-sig") as f:
            table = list(csv.reader(f))
    head, body = table[0], [r for r in table[1:] if any(str(c).strip() for c in r)]
    mp = map_columns(head)
    idx = {std: head.index(col) for col, std in mp.items()}
    out = {}
    for i, r in enumerate(body, start=2):
        t = str(r[idx["amount"]]).strip()
        neg = t.startswith("(") and t.endswith(")")
        try:
            a = float(t.strip("()").replace(",", ""))
            a = -a if neg else a
        except ValueError:
            a = None
        out[i] = {"amount": a, "currency": str(r[idx["currency"]]).strip().upper()}
    return out


def verify_issue_impact(issue: dict, raw_path) -> dict:
    """Second, independent calculation of a data-check issue's '$ change to the naive total'."""
    rows = _raw_rows_independent(raw_path)
    fix, p = issue["suggested_fix"]["action"], issue["suggested_fix"]["params"]
    try:
        if fix == "exclude_rows":
            indep = -math.fsum(rows[int(r)]["amount"] for r in p["rows"])
        elif fix == "convert_currency":
            amts = [rows[int(r)]["amount"] for r in p["rows"]]
            indep = None if not p.get("units_per_usd") else math.fsum(a / float(p["units_per_usd"]) for a in amts) - math.fsum(amts)
        elif fix == "set_amount":
            old = rows[int(p["row"])]["amount"]
            indep = None if p.get("value") is None or old is None else float(p["value"]) - old
        else:
            indep = None if issue["usd_impact"] is None else 0.0
    except (TypeError, KeyError):
        indep = None
    app = issue["usd_impact"]
    ok = (app is None and indep is None) or (app is not None and indep is not None and abs(app - indep) <= TOL)
    return {"ok": ok, "app": app, "independent": None if indep is None else round(indep, 2)}


# =====================================================================================
#  ENGINE: excel_export
# =====================================================================================
# 'See citations & calculation' workbook for one answer.
#
# Sheets
#   Summary      question, answer, filters, assumptions, data version, time, verification
#   Citations    every source row; original amount, currency, FX rate (editable input),
#                USD amount as a live formula (=ROUND(amount / rate, 2))
#   Calculation  each number as a live SUMIFS / COUNTIFS / AVERAGEIFS formula on the
#                Citations sheet, next to the app's value and a MATCH check
#   Cleaning     approved fixes that touched these rows, plus pending issues on them
#
# Change an FX rate on the Citations sheet and every USD amount and total recalculates.

import json
import re
from datetime import datetime
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

BOLD = Font(bold=True)
HEAD = PatternFill("solid", fgColor="DDDDDD")
INPUT = PatternFill("solid", fgColor="FFF2CC")
USD_FMT = '#,##0.00;[Red]-#,##0.00'
WRAP = Alignment(wrap_text=True, vertical="top")

CIT_COLS = ["Row in file", "Invoice ID", "Invoice date", "Month", "Supplier", "Supplier as recorded", "Category",
            "Plant", "In spend", "Original amount", "Currency", "FX rate (units per USD)", "USD amount",
            "Credit note", "Pending correction (original currency, NOT applied)", "USD if corrected",
            "Open issues", "Approved fixes applied", "AP follow-up"]
COL = {name: get_column_letter(i + 1) for i, name in enumerate(CIT_COLS)}


def _slug(s, n=40):
    s = re.sub(r"[^A-Za-z0-9 ._-]+", "", s).strip().replace(" ", "_")
    return s[:n] or "answer"


def _rng(name, last):
    c = COL[name]
    return f"Citations!${c}$2:${c}${last}"


def _criteria(where, last, value_col="USD amount"):
    """SUMIFS criteria pairs for a number's filters, applied to the Citations sheet."""
    crit, multi = [], []
    if where.get("in_spend"):
        crit.append((_rng("In spend", last), "TRUE"))
    if where.get("date_from"):
        y, m, d = where["date_from"].split("-")
        crit.append((_rng("Invoice date", last), f'">="&DATE({int(y)},{int(m)},{int(d)})'))
        y, m, d = where["date_to"].split("-")
        crit.append((_rng("Invoice date", last), f'"<="&DATE({int(y)},{int(m)},{int(d)})'))
    for dim, col in (("supplier", "Supplier"), ("category", "Category"), ("plant", "Plant")):
        vals = where.get(dim) or []
        if len(vals) == 1:
            crit.append((_rng(col, last), json.dumps(vals[0])))
        elif len(vals) > 1:
            multi.append((_rng(col, last), "{" + ",".join(json.dumps(v) for v in vals) + "}"))
    if where.get("rows"):
        rows = where["rows"]
        if len(rows) == 1:
            crit.append((_rng("Row in file", last), str(rows[0])))
        else:
            multi.append((_rng("Row in file", last), "{" + ",".join(map(str, rows)) + "}"))
    if where.get("exclude_credit"):
        crit.append((_rng("Credit note", last), "FALSE"))
    for f in where.get("amount_filters") or []:
        crit.append((_rng(value_col, last), f'"{f["op"]}{f["usd"]:g}"'))
    return crit, multi


def _formula(fn, value_rng, crit, multi):
    args = [value_rng] if fn != "COUNTIFS" else []
    parts = crit + multi
    if not parts:  # no filters at all
        return {"SUMIFS": f"=SUM({value_rng})", "COUNTIFS": f"=COUNTA({value_rng})",
                "AVERAGEIFS": f"=AVERAGE({value_rng})"}[fn]
    body = ",".join(args + [f"{r},{c}" for r, c in parts])
    if len(multi) > 1:
        raise ValueError("more than one multi-value filter; not expressible as one SUMIFS")
    return f"=SUM({fn}({body}))" if multi else f"={fn}({body})"


def subset_for(ans: dict, key: str) -> dict:
    """The answer reduced to one number (plus its 'if corrected' twin and the parts it is built from)."""
    by = {n["key"]: n for n in ans["numbers"]}
    want, stack = set(), [key, key.replace("recorded", "if_corrected")]
    while stack:
        k = stack.pop()
        if k in by and k not in want:
            want.add(k)
            stack += by[k].get("components") or []
    nums = [n for n in ans["numbers"] if n["key"] in want]
    return {**ans, "numbers": nums, "cited_rows": sorted({r for n in nums for r in n["rows"]})}


def workbook_bytes(ans: dict, ds, key: str | None = None) -> bytes:
    import io
    buf = io.BytesIO()
    build_workbook(subset_for(ans, key) if key else ans, ds, None, stream=buf)
    return buf.getvalue()


def build_workbook(ans: dict, ds, out_dir, stream=None):
    df = ds.df.set_index("row")
    pending = ds.pending_corrections()
    wb = Workbook()

    # ---------------- Citations
    cit = wb.active
    cit.title = "Citations"
    cit.append(CIT_COLS)
    rows = sorted(ans["cited_rows"])
    for i, rid in enumerate(rows, start=2):
        r = df.loc[rid]
        corr = pending.get(rid, (None, None))[1]
        cit.append([
            rid, r["invoice_id"], datetime.strptime(r["date"], "%Y-%m-%d").date() if r["date"] else None,
            r["date"][:7], r["supplier"], r["supplier_raw"], r["category"], r["plant"], bool(r["include_in_spend"]),
            float(r["amount"]), r["currency_raw"], float(r["fx_units_per_usd"]),
            f"=ROUND({COL['Original amount']}{i}/{COL['FX rate (units per USD)']}{i},2)",
            bool(r["is_credit_note"]), corr,
            f'=IF({COL["Pending correction (original currency, NOT applied)"]}{i}="",{COL["USD amount"]}{i},'
            f'ROUND({COL["Pending correction (original currency, NOT applied)"]}{i}/{COL["FX rate (units per USD)"]}{i},2))',
            r["open_issues"], r["applied_fixes"], r["ap_follow_up"],
        ])
        cit[f"{COL['FX rate (units per USD)']}{i}"].fill = INPUT
        cit[f"{COL['Invoice date']}{i}"].number_format = "yyyy-mm-dd"
        for c in ("Original amount", "USD amount", "USD if corrected", "Pending correction (original currency, NOT applied)"):
            cit[f"{COL[c]}{i}"].number_format = USD_FMT
    last = max(2, len(rows) + 1)
    note_row = last + 2
    cit.cell(note_row, 1, "Yellow cells (FX rate) are inputs: change a rate and every USD amount and total recalculates.").font = Font(italic=True)

    # ---------------- Calculation
    calc = wb.create_sheet("Calculation")
    calc.append(["Number", "Scenario", "App value", "Excel (live formula on Citations)", "Formula", "Check"])
    pos = {}
    for n in ans["numbers"]:
        pos[n["key"]] = calc.max_row + 1
        r = pos[n["key"]]
        col = "USD if corrected" if n["scenario"] == "if_corrected" else "USD amount"
        if n["kind"] in ("sum", "count", "avg"):
            crit, multi = _criteria(n["where"], last, col)
            fn = {"sum": "SUMIFS", "count": "COUNTIFS", "avg": "AVERAGEIFS"}[n["kind"]]
            f = _formula(fn, _rng(col, last), crit, multi)
        elif n["kind"] == "distinct":
            dimcol = {"supplier": "Supplier", "category": "Category", "plant": "Plant"}[n["group_by"]]
            rng = _rng(dimcol, last).replace("Citations!", "Citations!")
            f = f"=SUMPRODUCT(1/COUNTIF({rng},{rng}))"
        elif n["kind"] == "converted":
            f = f"=D{pos[n['components'][0]]}*{n['rate']:g}"
        elif n["kind"] == "ratio":
            f = f"=D{pos[n['components'][0]]}/D{pos[n['components'][1]]}"
        else:  # difference
            f = f"=D{pos[n['components'][0]]}-D{pos[n['components'][1]]}"
        tol = "0.000001" if n["kind"] == "ratio" else ("0.5" if n["kind"] == "converted" else "0.01")
        calc.append([n["label"], n["scenario"].replace("_", " "), n["value"], f, f.lstrip("="),
                     f'=IF(ABS(C{r}-D{r})<={tol},"MATCH","MISMATCH")'])
        fmt = "0.0%" if n["kind"] == "ratio" else ("0" if n["kind"] in ("count", "distinct") else
                                                   ('#,##0' if n["kind"] == "converted" else USD_FMT))
        calc[f"C{r}"].number_format = calc[f"D{r}"].number_format = fmt
    calc.cell(calc.max_row + 2, 1, "Column D is computed by Excel from the Citations sheet; column F checks it equals the "
                                    "app's value.").font = Font(italic=True)

    # ---------------- Summary (first sheet)
    summ = wb.create_sheet("Summary", 0)
    plan = ans["plan"]
    v = ans.get("verification", {})
    filters = {k: v_ for k, v_ in plan["filters"].items() if v_}
    period = plan.get("period") or {}
    lines = [
        ("Question (as typed)", ans["question"]),
        ("How it was read", ans.get("interpretation", "")),
        ("Answer", ans["headline"]),
        ("Details", "\n".join(ans.get("details", []))),
        ("Filters used", json.dumps(filters) if filters else "none"),
        ("Period", f"{period.get('label', '')} [{period.get('start', '')} to {period.get('end', '')}]"
         if period else " vs ".join(f"{p['label']} [{p['start']} to {p['end']}]" for p in plan.get("compare_periods", []))),
        ("Assumptions", "\n".join(f"• {a}" for a in ans.get("assumptions", [])) or "none"),
        ("Cleaning that affected this answer", "\n".join(f"• {c}" for c in ans.get("cleaning", [])) or "none"),
        ("Caveats", "\n".join(f"• {c}" for c in ans.get("caveats", [])) or "none"),
        ("Data version", f"{ans['data_version']} (raw file SHA-256 {ans['raw_sha256'][:12]}…, {ds.manifest['raw_file']})"),
        ("Answered at (UTC)", ans["asked_at"]),
        ("Question understood by", ans.get("interpreter", "")),
        ("Verification", f"{v.get('status', '')}: {v.get('method', '')}"),
        ("pandas code that produced the numbers", ans.get("code", "")),
        ("Source rows", ", ".join(map(str, rows))),
    ]
    summ.column_dimensions["A"].width = 30
    summ.column_dimensions["B"].width = 110
    for k, val in lines:
        summ.append([k, val])
        summ.cell(summ.max_row, 1).font = BOLD
        summ.cell(summ.max_row, 2).alignment = WRAP

    # ---------------- Cleaning
    cl = wb.create_sheet("Cleaning")
    cl.append(["Approved fixes that touched these rows (from the change log of " + ans["data_version"] + ")"])
    cl.cell(1, 1).font = BOLD
    hdr = ["issue_id", "row", "invoice_id", "field", "before", "after", "reason", "approved_by", "approved_at"]
    cl.append(hdr)
    log = ds.changelog
    hits = log[log["row"].astype(int).isin(rows)] if len(log) else log
    for _, e in hits.iterrows():
        cl.append([e[h] for h in hdr])
    if hits.empty:
        cl.append(["(no fixes touched these rows)"])
    cl.append([])
    cl.append(["Pending issues on these rows (NOT applied; shown both ways in the answer)"])
    cl.cell(cl.max_row, 1).font = BOLD
    cl.append(["issue_id", "rows", "title", "suggested fix", "confidence"])
    pend = [i for i in ds.review["issues"] if i["status"] == "pending" and set(i["rows"]) & set(rows)]
    for i in pend:
        cl.append([i["issue_id"], ", ".join(map(str, i["rows"])), i["title"], i["suggested_fix"]["description"],
                   i["confidence"]])
    if not pend:
        cl.append(["(none)"])

    for ws in (cit, calc, cl):
        for c in ws[1 if ws is not cl else 2]:
            c.font, c.fill = BOLD, HEAD
        for i, col in enumerate(ws.columns, 1):
            width = max(len(str(c.value)) if c.value is not None and not str(c.value).startswith("=") else 12 for c in col)
            ws.column_dimensions[get_column_letter(i)].width = min(max(10, width + 2), 60)
    calc.column_dimensions["E"].width = 80
    wb.calculation.fullCalcOnLoad = True
    if stream is not None:
        wb.save(stream)
        return stream

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = ans["asked_at"].replace(":", "").replace("-", "")[:15]
    path = out_dir / f"{stamp}_{_slug(ans['question'])}.xlsx"
    k = 1
    while path.exists():
        path = out_dir / f"{stamp}_{_slug(ans['question'])}_{k}.xlsx"
        k += 1
    wb.save(path)
    return path


def issue_workbook_bytes(issue: dict, check: dict, raw_rows: dict) -> bytes:
    """Workbook for one data-check finding: the rows, and its '$ change to the naive total' as a live formula."""
    import io
    wb = Workbook()
    sm = wb.active
    sm.title = "Summary"
    for k, v in [("Issue", f"{issue['issue_id']}: {issue['title']}"), ("Status", issue["status"]),
                 ("What probably happened", issue["what_probably_happened"]), ("Suggested fix", issue["suggested_fix"]["description"]),
                 ("Impact", issue["impact_note"]), ("Confidence", f"{issue['confidence']}: {issue['confidence_reason']}"),
                 ("Independent check", f"{'MATCH' if check['ok'] else 'MISMATCH'} (app {check['app']}, independent {check['independent']})"),
                 ("Decided by", f"{issue.get('decided_by') or '-'} {issue.get('decided_at') or ''}")]:
        sm.append([k, v])
        sm.cell(sm.max_row, 1).font = BOLD
        sm.cell(sm.max_row, 2).alignment = WRAP
    sm.column_dimensions["A"].width, sm.column_dimensions["B"].width = 24, 100
    ws = wb.create_sheet("Rows")
    ws.append(["Row in file", "Invoice ID", "Date", "Supplier", "Category", "Plant", "Amount (as in file)", "Currency"])
    for e in issue["evidence"]:
        a = raw_rows.get(int(e["row"]), {}).get("amount")
        ws.append([int(e["row"]), e["invoice_id"], e["date"], e["supplier"], e["category"], e["plant"], a, e["currency"]])
    last = ws.max_row
    calc = wb.create_sheet("Calculation")
    calc.append(["Number", "App value", "Excel (live formula)", "Check", "Input"])
    p = issue["suggested_fix"]["params"]
    act = issue["suggested_fix"]["action"]
    G, A = f"Rows!$G$2:$G${last}", f"Rows!$A$2:$A${last}"
    rowset = lambda rs: "{" + ",".join(str(int(r)) for r in rs) + "}"  # noqa: E731
    if act == "exclude_rows":
        f = f"=-SUM(SUMIFS({G},{A},{rowset(p['rows'])}))"
    elif act == "convert_currency" and p.get("units_per_usd"):
        calc["E2"] = float(p["units_per_usd"])
        calc["E2"].fill = INPUT
        f = f"=SUM(SUMIFS({G},{A},{rowset(p['rows'])}))/E2-SUM(SUMIFS({G},{A},{rowset(p['rows'])}))"
    elif act == "set_amount" and p.get("value") is not None:
        calc["E2"] = float(p["value"])
        calc["E2"].fill = INPUT
        f = f"=E2-SUMIFS({G},{A},{int(p['row'])})"
    else:
        f = "=0" if issue["usd_impact"] is not None else '=""'
    calc["A2"] = "Change to the naive total if this fix is approved"
    calc["B2"] = issue["usd_impact"]
    calc["C2"] = f
    calc["D2"] = '=IF(AND(ISNUMBER(B2),ISNUMBER(C2)),IF(ABS(B2-C2)<=0.01,"MATCH","MISMATCH"),"n/a")'
    for c in ("B2", "C2"):
        calc[c].number_format = USD_FMT
    for w_ in (ws, calc):
        for c in w_[1]:
            c.font, c.fill = BOLD, HEAD
    calc.column_dimensions["A"].width, calc.column_dimensions["C"].width = 50, 22
    wb.calculation.fullCalcOnLoad = True
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


# =====================================================================================
#  ENGINE: llm
# =====================================================================================
# LLM interpreter: Claude reads the question and returns ONLY a query plan (JSON).
#
# It never sees amounts and never computes anything. The plan it returns is then:
#   * re-resolved in code: every supplier/category/plant name is fuzzy-matched against the real
#     values (anything that doesn't match becomes a clarifying question);
#   * date phrases are re-parsed by code relative to the as-of date, so "last quarter" can't drift;
#   * validated against the allowed intents by QuestionAgent.validate_plan.
#
# Enabled automatically when ANTHROPIC_API_KEY or OPENAI_API_KEY is set. Model via AYS_MODEL.
# If the model call fails for any reason, the question falls back to the rule-based interpreter
# (and the answer says so), so the app keeps working offline.
# NOTE: not exercised in the prototype run (no key in that environment); the rule-based
# interpreter produced the plans there.

import json
import os
import urllib.request

SYSTEM = """You translate a procurement manager's question about invoice spend into a JSON query plan.
You never calculate or state numbers. Output ONLY one JSON object, no prose.

Data columns: invoice_id, date (invoice date), supplier, category, plant, amount_usd, currency, is_credit_note.
There are NO prices, quantities, contracts, payment terms, POs, budgets, delivery or quality fields.

Schema:
{"intent": "total|breakdown|top|trend|compare|share|count|average|anomalies|renegotiate|cannot_answer|clarify",
 "entities": [{"text": "<words from the question>", "dimension": "supplier|category|plant"}],
 "time_phrases": ["<date phrases exactly as typed, e.g. 'last qtr', 'in augst', 'q2'>"],
 "group_by": "supplier|category|plant|month|null", "top_n": <int or null>, "order": "desc|asc",
 "compare": "periods|values|null",
 "missing_data": ["<data that would be needed, if the question needs fields that don't exist>"],
 "clarify_question": "<only if genuinely ambiguous>"}
Synonyms: vendor=supplier; site/factory/facility/location=plant; shipping/freight/transport=logistics category.
Judgement questions (who to renegotiate with, where to save) -> intent "renegotiate" and list missing data.
"""


class LLMInterpreter:
    def __init__(self, ds, index, model=None, provider=None):
        self.ds = ds
        self.index = index
        self.provider = provider or ("anthropic" if os.environ.get("ANTHROPIC_API_KEY") else "openai")
        default = "claude-sonnet-5-5" if self.provider == "anthropic" else "gpt-4o-mini"
        self.model = model or os.environ.get("AYS_MODEL", default)
        self.rules = RuleInterpreter(index, ds.as_of)  # fallback, and typo-normalised date parsing
        self.name = f"LLM ({self.provider}: {self.model}) + code checks; keyword matching if the model is unavailable"

    def _call(self, question):
        values = {"suppliers": self.ds.suppliers, "categories": self.ds.categories, "plants": self.ds.plants}
        user = f"Known values: {json.dumps(values)}\nQuestion: {question}"
        if self.provider == "anthropic":
            body = {"model": self.model, "max_tokens": 800, "temperature": 0, "system": SYSTEM,
                    "messages": [{"role": "user", "content": user}]}
            req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=json.dumps(body).encode(),
                                         headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"],
                                                  "anthropic-version": "2023-06-01", "content-type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                text = json.loads(r.read())["content"][0]["text"]
        else:
            body = {"model": self.model, "temperature": 0, "response_format": {"type": "json_object"},
                    "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]}
            req = urllib.request.Request("https://api.openai.com/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
                                                  "content-type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                text = json.loads(r.read())["choices"][0]["message"]["content"]
        return json.loads(text[text.find("{"): text.rfind("}") + 1])

    def interpret(self, question, forced_filters=None):
        try:
            raw = self._call(question)
        except Exception as e:  # network down, bad key, bad JSON...: keep working offline
            plan = self.rules.interpret(question, forced_filters=forced_filters)
            plan["notes"].insert(0, f"Model unavailable ({type(e).__name__}); used keyword + fuzzy matching instead.")
            plan["interpreter"] = self.rules.name
            return plan
        plan = {"intent": raw.get("intent"), "filters": {"supplier": [], "category": [], "plant": []},
                "period": None, "compare_periods": [], "compare_dimension": None, "compare_values": [],
                "group_by": raw.get("group_by"), "top_n": raw.get("top_n"), "order": raw.get("order") or "desc",
                "missing_data": raw.get("missing_data") or [], "clarify": None, "notes": [f"LLM plan: {raw}"],
                "interpreter": self.name}
        if raw.get("intent") == "clarify":
            plan["clarify"] = {"question": raw.get("clarify_question") or "Could you clarify?", "options": []}
            return plan
        # entity names -> real values, in code
        if forced_filters is not None:
            plan["filters"].update(forced_filters)
        else:
            cands = []
            for e in raw.get("entities", []):
                toks, _ = self.rules.tokenize(e["text"])
                cands += [{**c, "start": c["start"] + 100 * len(cands), "end": c["end"] + 100 * len(cands)}
                          for c in self.index.match([{t} for t in toks]) if c["dim"] == e.get("dimension", c["dim"])]
                if not cands:
                    plan["intent"] = "clarify"
                    plan["clarify"] = {"question": f"I couldn't find '{e['text']}' in this data.", "options": []}
                    plan["unknown_terms"] = [e["text"]]
                    return plan
            filters, clarify, notes = resolve_entities(cands, self.index.rows_of)
            if clarify:
                plan.update(intent="clarify", clarify=clarify)
                return plan
            plan["filters"], plan["notes"] = filters, plan["notes"] + notes
        # dates -> code
        periods = []
        for phrase in raw.get("time_phrases", []):
            toks, _ = self.rules.tokenize(phrase)
            periods += parse_periods(" ".join(toks), self.ds.as_of)
        if raw.get("compare") == "periods" and len(periods) >= 2:
            plan["compare_periods"] = periods[:2]
        else:
            plan["period"] = periods[0] if periods else None
        if raw.get("compare") == "values":
            dim = next((k for k, v in plan["filters"].items() if len(v) >= 2), None)
            if dim:
                plan["compare_dimension"], plan["compare_values"] = dim, plan["filters"][dim]
                plan["filters"][dim] = []
        return plan


# =====================================================================================
#  ENGINE: pipeline
# =====================================================================================
# One call: question -> answer -> verification -> Excel (only if verified).

import os
import shutil
import subprocess
import tempfile
from datetime import date
from pathlib import Path

from openpyxl import load_workbook


class AskYourSpend:
    def __init__(self, dataset_workspace, as_of: date | None = None, interpreter=None, write_excel=True):
        self.write_excel = write_excel
        self.ds = load_dataset(dataset_workspace, as_of=as_of)
        if interpreter is None and (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("OPENAI_API_KEY")):
            interpreter = LLMInterpreter(self.ds, self._index())
        self.agent = QuestionAgent(self.ds, interpreter=interpreter)
        self.log_dir = Path(dataset_workspace) / "logs"
        self.answer_dir = Path(dataset_workspace) / "answers"

    def _index(self):
        df = self.ds.df
        return EntityIndex(self.ds.suppliers, self.ds.categories, self.ds.plants, self.ds.supplier_aliases,
                           rows_of=lambda d, v: df.loc[df[d] == v, "row"].tolist())

    def ask(self, question, forced_filters=None):
        ans = self.agent.ask(question, forced_filters=forced_filters)
        ans = finalise(ans, self.ds, self.log_dir)
        if self.write_excel and ans["status"] == "answered" and ans["verification"]["status"] == "verified" and ans["numbers"]:
            ans["excel"] = str(build_workbook(ans, self.ds, self.answer_dir))
        return ans


def excel_recalc_check(xlsx_path) -> dict:
    """Open the workbook in LibreOffice (headless), let it recalculate every formula, and confirm each
    Excel result equals the app's value. A third, fully separate check of the numbers."""
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice:
        return {"ok": None, "detail": "LibreOffice not installed; skipped"}
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([soffice, "--headless", "--calc", "--convert-to", "xlsx", "--outdir", tmp, str(xlsx_path)],
                       check=True, capture_output=True, timeout=120)
        wb = load_workbook(Path(tmp) / Path(xlsx_path).name, data_only=True)
        calc = wb["Calculation"]
        rows = []
        for r in calc.iter_rows(min_row=2, values_only=True):
            if r[0] is None or r[2] is None:
                continue
            rows.append({"number": r[0], "scenario": r[1], "app": r[2], "excel": r[3], "check": r[5]})
    ok = bool(rows) and all(x["check"] == "MATCH" for x in rows)
    return {"ok": ok, "rows": rows}


# =====================================================================================
#  STREAMLIT APP
# =====================================================================================
import streamlit as st  # noqa: E402

APP_DIR = Path(__file__).resolve().parent
BASE = Path(os.environ.get("AYS_WORKSPACE", APP_DIR / "ays_workspace"))
REVIEWER_DEFAULT = os.environ.get("AYS_REVIEWER", "Sukriti Agrawal (PM)")
SAMPLE_NAME = "Scorpio_Q3_spend_sample.csv"
SAMPLE_PERIOD = ("2026-07-01", "2026-09-30")
SAMPLE_CSV = """invoice_id,date,supplier,category,plant,amount,currency
INV-1001,2026-07-03,Acme Packaging,Packaging,Texas,12400,USD
INV-1002,2026-07-08,Delta Steel Co,Raw material,Ohio,48200,USD
INV-1003,2026-07-15,ACME Packaging Inc.,Packaging,Ohio,9800,USD
INV-1004,2026-07-21,Swift Freight,Logistics,Texas,7600,USD
INV-1005,2026-07-29,Delta Steel Co,Raw material,Texas,51900,USD
INV-1006,2026-08-04,Pune Castings Pvt Ltd,Castings,Ohio,1850000,INR
INV-1007,2026-08-11,Swift Freight,Logistics,Ohio,8100,USD
INV-1007,2026-08-11,Swift Freight,Logistics,Ohio,8100,USD
INV-1008,2026-08-19,Acme Packaging,Packaging,Texas,13100,USD
INV-1009,2026-08-26,Delta Steel Co,Raw material,Ohio,496000,USD
INV-1010,2026-09-02,Northline Electricals,MRO,Texas,3200,USD
INV-1011,2026-09-09,Acme Packaging,Packaging,Ohio,12900,USD
INV-1012,2026-09-16,Swift Freight,Logistics,Texas,-1500,USD
INV-1013,2026-09-23,Delta Steel Co,Raw material,Texas,50400,USD
INV-1014,2026-09-30,Northline Electricals,MRO,Ohio,2900,USD
"""
# Starting FX rates for the data check's suggestions. Every rate is an ASSUMPTION until a person approves it,
# and stays editable in the Approval queue.
DEFAULT_FX = {
    "INR": {"units_per_usd": 95.1, "rate_date": "invoice date",
            "source": "ASSUMPTION: approx. INR/USD on the invoice date, set by the PM; editable in the approval queue"},
    "EUR": {"units_per_usd": 0.86, "rate_date": "placeholder", "source": "ASSUMPTION: placeholder rate; confirm with finance"},
    "GBP": {"units_per_usd": 0.75, "rate_date": "placeholder", "source": "ASSUMPTION: placeholder rate; confirm with finance"},
}
EXAMPLES = ["What did we spend on packaging last quarter?", "Who is our biggest supplier?",
            "Freight spend by site", "Ohio vs Texas raw material spend in Q3",
            "Any duplicate or unusual invoices?", "Which supplier should I renegotiate with first?"]
NAV = ["Ask", "Data (Excel)", "Calculations", "Findings", "Approval queue", "Audit log", "Report", "Evaluation",
       "Blueprint"]
FILL = {"open issue": "#fff3bf", "fixed (approved)": "#d3f9d8", "excluded from spend": "#e9ecef"}


# ------------------------------------------------------------------ workspace helpers
def now_utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def audit(d: Path, entry: dict):
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "audit_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"at": now_utc(), **entry}, default=str) + "\n")


def read_audit(d: Path):
    p = d / "audit_log.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def raw_path(d: Path) -> Path:
    return next((d / "upload").iterdir())


def review_path(d: Path) -> Path:
    return d / "review" / "review_list.json"


def reports(d: Path) -> list:
    p = d / "reports.json"
    return json.loads(p.read_text()) if p.exists() else []


def save_reports(d: Path, items):
    (d / "reports.json").write_text(json.dumps(items, indent=2, default=str))


def recleaned(d: Path, why: str, by: str):
    m = clean(raw_path(d), review_path(d), d)
    audit(d, {"type": "cleaning", "by": by, "data_version": m["version"], "summary": why,
              "applied": m["applied_issue_ids"], "pending": m["pending_issue_ids"]})
    return m


def apply_pm_decisions(d: Path, by: str):
    """The decisions the PM gave for the sample: remove exact duplicates (keep them listed for AP), merge
    name variants, convert INR at 95.1 (assumption), negatives are credit notes (assumption), typos stay pending."""
    rv = load_review(review_path(d))
    for i in rv["issues"]:
        chk, conf = i["check"], i["confidence"]
        note, params = None, {}
        if chk == "duplicate_invoice_id" and conf == "High":
            note = "Remove from spend but keep listed: possible double payment for AP to recover."
        elif chk == "supplier_name_variant" and conf == "High":
            note = "Merge under one name; the original name stays on each row."
        elif chk == "non_usd_currency" and i["suggested_fix"]["params"].get("units_per_usd"):
            note = "ASSUMPTION: rate roughly as on the invoice date; keep editable and always show the original amount."
        elif chk == "negative_amount":
            note = "ASSUMPTION: negative amounts are credit notes that reduce spend."
        if note:
            decide(rv, i["issue_id"], "approved", by=by, params=params, note=note)
            audit(d, {"type": "approval", "by": by, "issue_id": i["issue_id"], "decision": "approved", "note": note,
                      "summary": f"{i['issue_id']} approved: {i['title']}"})
    save_review(rv, review_path(d))


def create_dataset(name: str, data: bytes, filename: str, by: str, pm_decisions: bool, period=None) -> Path:
    d = BASE / name
    if d.exists():
        shutil.rmtree(d)
    (d / "upload").mkdir(parents=True)
    raw = d / "upload" / filename
    raw.write_bytes(data)
    review = run_data_check(raw, period=period, fx=DEFAULT_FX)
    save_review_list(review, d / "review")
    audit(d, {"type": "upload", "by": by, "summary": f"Uploaded {filename}: {review['row_count']} rows, "
                                                      f"{len(review['issues'])} issues flagged (all pending)",
              "raw_sha256": review["raw_sha256"]})
    if pm_decisions:
        apply_pm_decisions(d, by)
    recleaned(d, "Initial cleaning (applies approved fixes only)", by)
    return d


def decide_and_reclean(d: Path, issue_id, decision, by, params=None, note=None):
    rv = load_review(review_path(d))
    issue = decide(rv, issue_id, decision, by=by, params=params or {}, note=note)
    save_review(rv, review_path(d))
    audit(d, {"type": "approval", "by": by, "issue_id": issue_id, "decision": decision, "note": note,
              "params": params or {}, "summary": f"{issue_id} {decision}: {issue['title']}"})
    return recleaned(d, f"After {issue_id} {decision}", by)


def version_of(d: Path):
    vs = sorted(p.name for p in (d / "clean").glob("v[0-9][0-9][0-9]"))
    return vs[-1] if vs else None


def interpreter_label():
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "Anthropic model (falls back to keyword + fuzzy matching if unavailable)"
    if os.environ.get("OPENAI_API_KEY"):
        return "OpenAI model (falls back to keyword + fuzzy matching if unavailable)"
    return "Keyword + fuzzy matching (offline; set ANTHROPIC_API_KEY or OPENAI_API_KEY to use a model)"


# ------------------------------------------------------------------ session
st.set_page_config(page_title="Ask Your Spend", page_icon="💬", layout="wide")
st.markdown("""<style>
.ays-sentence{font-size:1.15rem;line-height:1.5;margin:.2rem 0 .6rem}
.ays-ok{color:#0a7a3d;font-weight:600}.ays-bad{color:#b42318;font-weight:600}
div[data-testid="stMetricValue"]{font-size:2.1rem}
</style>""", unsafe_allow_html=True)
ss = st.session_state
ss.setdefault("history", [])
ss.setdefault("dataset", "scorpio_q3_sample")
ss.setdefault("nav_last", "Ask")
ss.setdefault("cache", {})

with st.sidebar:
    st.header("Ask Your Spend")
    reviewer = st.text_input("Your name (recorded on approvals)", value=REVIEWER_DEFAULT)
    as_of = st.date_input("Today's date (for 'last quarter' etc.)", value=date.today())
    st.caption(f"Question understanding: {interpreter_label()}")
    st.divider()
    existing = sorted(p.name for p in BASE.glob("*") if (p / "clean").exists()) if BASE.exists() else []
    if len(existing) > 1:
        pick = st.selectbox("Dataset", existing, index=existing.index(ss.dataset) if ss.dataset in existing else 0)
        if pick != ss.dataset:
            ss.dataset, ss.history, ss.cache = pick, [], {}
            st.rerun()
    up = st.file_uploader("Upload invoices (CSV or Excel)", type=["csv", "xlsx"])
    if up is not None and st.button("Use this file", type="primary"):
        data = up.getvalue()
        sha = hashlib.sha256(data).hexdigest()
        name = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(up.name).stem)[:40] or "upload"
        prior = BASE / name
        if prior.exists() and (prior / "upload").exists() and file_sha256(raw_path(prior)) == sha:
            pass   # same file again: keep its review decisions, just switch to it
        else:
            if prior.exists():
                name = f"{name}_{sha[:6]}"   # same name, different content: never overwrite earlier approvals
            create_dataset(name, data, up.name, reviewer or "unknown", pm_decisions=False)
        ss.dataset, ss.history, ss.cache = name, [], {}
        st.rerun()
    with st.expander("Reset the sample"):
        pm = st.checkbox("Start with the PM's decisions applied", value=True)
        if st.button("Reset sample workspace"):
            create_dataset("scorpio_q3_sample", SAMPLE_CSV.encode(), SAMPLE_NAME, reviewer or "unknown", pm, SAMPLE_PERIOD)
            ss.dataset, ss.history, ss.cache = "scorpio_q3_sample", [], {}
            st.rerun()

D = BASE / ss.dataset
if not (D / "clean").exists():
    create_dataset("scorpio_q3_sample", SAMPLE_CSV.encode(), SAMPLE_NAME, REVIEWER_DEFAULT, True, SAMPLE_PERIOD)
    D = BASE / "scorpio_q3_sample"
VERSION = version_of(D)


def engine():
    man = D / "clean" / VERSION / "manifest.json"   # mtime: a reset can re-create the same version name
    key = (str(D), VERSION, man.stat().st_mtime_ns, str(as_of), interpreter_label())
    if ss.get("engine_key") != key:
        ss.engine = AskYourSpend(D, as_of=as_of, write_excel=False)
        ss.engine_key = key
        ss.cache = {}
    return ss.engine


ENG = engine()
DS = ENG.ds


def log_question(ans, kind="question"):
    v = ans.get("verification", {})
    audit(D, {"type": kind, "by": reviewer if kind == "question" else "system", "question": ans["question"],
              "status": ans["status"],
              "understood_as": ans.get("interpretation"), "interpreter": ans.get("interpreter"),
              "plan": {k: ans["plan"].get(k) for k in ("intent", "filters", "period", "compare_periods", "group_by",
                                                       "top_n", "measure", "exclude_credit")},
              "code": ans.get("code"), "verification": v.get("status"),
              "numbers": [{"label": n["label"], "scenario": n["scenario"], "app": n["app_value"],
                           "independent": n.get("independent_value"), "ok": n["ok"]} for n in v.get("numbers", [])],
              "data_version": ans.get("data_version"), "summary": ans.get("headline", "")[:200]})


def ask(q, forced=None):
    ans = ENG.ask(q, forced_filters=forced)
    ss.history.append({"question": q, "forced": forced, "ans": ans, "xlsx": {}})
    log_question(ans)


def rerun_history():
    """After any approval: every answer is recomputed on the new data version (and its Excel rebuilt)."""
    global ENG, DS, VERSION
    VERSION = version_of(D)
    ENG = engine()
    DS = ENG.ds
    for h in ss.history:
        h["ans"] = ENG.ask(h["question"], forced_filters=h["forced"])
        h["xlsx"] = {}
        log_question(h["ans"], kind="re-run after approval")


def cached_ask(q):
    k = ("ask", q, ss.engine_key)
    if k not in ss.cache:
        ss.cache[k] = ENG.ask(q)
    return ss.cache[k]


def pending_counts():
    rv = DS.review
    issues = [i for i in rv["issues"] if i["status"] == "pending"]
    reps = [r for r in reports(D) if r["status"] == "pending"]
    return issues, reps


# ------------------------------------------------------------------ formatting
def fmt_num(n, v=None):
    v = n["value"] if v is None else v
    if v is None:
        return "n/a"
    if n["kind"] == "ratio":
        return fmt_pct(v)
    if n["kind"] == "converted":
        return fmt_cur(v, n["currency"])
    if n["kind"] in ("count", "distinct"):
        return f"{int(v):,}"
    return fmt_usd(v)


def twin(ans, n):
    k = n["key"].replace("recorded", "if_corrected")
    return next((x for x in ans["numbers"] if x["key"] == k and x is not n), None)


def xlsx_for(h, key):
    if key not in h["xlsx"]:
        h["xlsx"][key] = workbook_bytes(h["ans"], DS, key)
    return h["xlsx"][key]


XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def answer_xlsx_button(a, key, label="See citations & calculation"):
    """Workbook for a whole answer (all its numbers, both scenarios), cached per data version."""
    k = ("xlsx", a["question"], a.get("data_version"), ss.engine_key)
    if k not in ss.cache:
        ss.cache[k] = workbook_bytes(a, DS)
    st.download_button(label, ss.cache[k], f"citations_{re.sub(r'[^A-Za-z0-9]+', '_', a['question'])[:40]}.xlsx",
                       mime=XLSX_MIME, key=f"{key}-{VERSION}")


def issue_check(i):
    k = ("issuecheck", i["issue_id"], ss.engine_key)
    if k not in ss.cache:
        c = verify_issue_impact(i, raw_path(D))
        ss.cache[k] = (c, issue_workbook_bytes(i, c, _raw_rows_independent(raw_path(D))))
    return ss.cache[k]


def issue_impact_line(i, key):
    c, xb = issue_check(i)
    c1, c2 = st.columns([3, 2], vertical_alignment="center")
    amt = "unknown" if i["usd_impact"] is None else fmt_usd(i["usd_impact"])
    c1.markdown(f"**{amt}** · change to the naive total if approved " +
                ('<span class="ays-ok">✓ checked independently</span>' if c["ok"] else
                 '<span class="ays-bad">✗ check failed</span>'), unsafe_allow_html=True)
    c2.download_button("See rows & calculation", xb, f"{i['issue_id']}_calculation.xlsx", mime=XLSX_MIME,
                       key=f"{key}-{i['issue_id']}-{VERSION}")


def rows_table(rows):
    df = DS.df[DS.df["row"].isin(rows)]
    return df[["row", "invoice_id", "date", "supplier", "supplier_raw", "category", "plant", "amount", "currency_raw",
               "fx_units_per_usd", "amount_usd", "include_in_spend", "is_credit_note", "open_issues"]].rename(
        columns={"row": "row in file", "supplier_raw": "supplier as recorded", "amount": "original amount",
                 "currency_raw": "currency", "fx_units_per_usd": "FX rate", "amount_usd": "USD"})


def number_row(h, n, big, idx):
    if big:   # big number, button right under it
        st.metric(n["label"], fmt_num(n))
        c2 = st.container()
    else:
        c1, c2 = st.columns([3, 2], vertical_alignment="center")
        c1.markdown(f"**{fmt_num(n)}** · {n['label']}")
    with c2:
        st.download_button("See citations & calculation", data=xlsx_for(h, n["key"]),
                           file_name=f"citations_{re.sub(r'[^A-Za-z0-9]+', '_', n['label'])[:40]}.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           key=f"dl-{idx}-{n['key']}-{VERSION}")


def report_wrong(h, idx):
    with st.popover("This looks wrong"):
        note = st.text_area("What looks wrong?", key=f"wrongnote-{idx}")
        if st.button("Send to approval queue", key=f"wrongsend-{idx}"):
            items = reports(D)
            rid = f"USR-{len(items) + 1:02d}"
            a = h["ans"]
            items.append({"id": rid, "question": a["question"], "answer": a.get("headline"), "status": "pending",
                          "note": note, "reported_by": reviewer or "unknown", "reported_at": now_utc(),
                          "data_version": a.get("data_version"), "cited_rows": a.get("cited_rows", [])})
            save_reports(D, items)
            audit(D, {"type": "wrong-answer report", "by": reviewer, "issue_id": rid, "question": a["question"],
                      "note": note, "data_version": a.get("data_version"), "summary": f"{rid}: {a['question']}"})
            ss.flash = f"Sent as {rid}. It's waiting in the approval queue."
            st.rerun()


def render_answer(h, idx):
    a = h["ans"]
    with st.chat_message("user"):
        st.write(a["question"])
    with st.chat_message("assistant"):
        status, v = a["status"], a.get("verification", {}).get("status")
        if status == "clarify":
            st.info(a["headline"])
            opts = [o for o in a.get("clarify", {}).get("options", []) if o.get("filters")]
            cols = st.columns(max(1, len(opts))) if opts else []
            for j, o in enumerate(opts):
                if cols[j].button(o["label"], key=f"opt-{idx}-{j}-{VERSION}"):
                    ask(a["question"], o["filters"])
                    st.rerun()
            return
        if status == "cannot_answer":
            st.info(a["headline"])
            for d in a.get("details", []):
                st.markdown(f"- {d}")
            report_wrong(h, idx)
            return
        if status == "couldnt_verify":
            st.error(a["headline"])
            report_wrong(h, idx)
            return
        st.markdown(f'<span class="ays-ok">✓ Verified</span> <span style="color:#888">· both calculations match · data '
                    f'{a["data_version"]}</span>', unsafe_allow_html=True)
        st.markdown(f'<div class="ays-sentence">{html.escape(a["headline"])}</div>', unsafe_allow_html=True)
        for d in a.get("details", []):
            st.markdown(f"- {d}")
        rec = [n for n in a["numbers"] if n["scenario"] == "recorded"]
        prim = [n for n in rec if n["key"] in a.get("primary", [])]
        rest = [n for n in rec if n not in prim]
        if prim:
            cols = st.columns(len(prim)) if len(prim) <= 3 else [st.container() for _ in prim]
            for c, n in zip(cols, prim):
                with c:
                    number_row(h, n, True, idx)
        for n in rest:
            number_row(h, n, False, idx)
        pairs = [(n, twin(a, n)) for n in rec]
        pairs = [(n, t) for n, t in pairs if t and abs((t["value"] or 0) - (n["value"] or 0)) > 0.005]
        if pairs:
            lines = "\n".join(f"- {n['label']}: **{fmt_num(n)}** as recorded → **{fmt_num(t)}** if corrected"
                              for n, t in pairs)
            st.warning("A pending item changes this answer. " + " ".join(a.get("caveats", [])) + "\n\n" + lines)
            answer_xlsx_button(a, f"both-{idx}", "See citations & calculation (both numbers)")
        rows = a.get("cited_rows", [])
        with st.expander(f"Based on {len(rows)} invoice(s)"):
            st.dataframe(rows_table(rows), hide_index=True, width="stretch")
        if a.get("cleaning"):
            st.markdown("**Cleaning that affected this answer**")
            for c in a["cleaning"]:
                st.caption(f"• {c}")
        if a.get("assumptions"):
            st.markdown("**What it assumed**")
            for x in a["assumptions"]:
                st.caption(f"• {x}")
        with st.expander("How this was calculated"):
            st.write(a.get("interpretation", ""))
            for note in a.get("notes", []):
                st.caption(note)
            st.code(a.get("code", ""), language="python")
            st.dataframe(pd.DataFrame([{"number": n["label"], "scenario": n["scenario"], "pandas": n["app_value"],
                                        "independent re-check": n.get("independent_value"),
                                        "match": "✓" if n["ok"] else "✗"} for n in a["verification"]["numbers"]]),
                         hide_index=True, width="stretch")
            st.caption(f"{'✓' if a['verification']['text_check']['ok'] else '✗'} "
                       f"{a['verification']['text_check']['check']} ({a['verification']['text_check']['detail']})")
        report_wrong(h, idx)


# ------------------------------------------------------------------ pages
def page_ask():
    st.title("Ask about your spend")
    st.caption(f"{DS.manifest['raw_file']} · invoices dated {DS.period_start} to {DS.period_end} · data {VERSION}")
    if ss.get("flash"):
        st.success(ss.pop("flash"))
    issues, reps = pending_counts()
    if issues or reps:
        st.caption(f"{len(issues) + len(reps)} item(s) are waiting in the approval queue; answers they affect say so.")
    if not ss.history:
        st.write("Type a question below, or try one of these:")
    cols = st.columns(3)
    for i, q in enumerate(EXAMPLES if not ss.history else []):
        if cols[i % 3].button(q, key=f"ex-{i}", width="stretch"):
            ask(q)
            st.rerun()
    for idx, h in enumerate(ss.history):
        render_answer(h, idx)
    q = st.chat_input("e.g. what did we spend on packaging last quarter?")
    if q:
        ask(q)
        st.rerun()


def flag_status():
    status = {}
    for i in DS.review["issues"]:
        for r in i["rows"]:
            if i["status"] == "pending":
                status[r] = "open issue"
            elif i["status"] == "approved" and r not in status:
                status[r] = "fixed (approved)"
    for r in DS.df.loc[~DS.df["include_in_spend"], "row"]:
        status[int(r)] = "excluded from spend"
    return status


def styled(df, status):
    def color(row):
        c = FILL.get(status.get(int(row["row"]), ""), "")
        return [f"background-color: {c}; color: #111" if c else "" for _ in row]
    return df.style.apply(color, axis=1)


def excel_with_fills(df, status, sheet, usd_formula=False):
    import io
    from openpyxl.styles import PatternFill as _PF
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        df.to_excel(xw, sheet_name=sheet, index=False)
        ws = xw.sheets[sheet]
        for i, r in enumerate(df["row"], start=2):
            c = FILL.get(status.get(int(r), ""))
            if c:
                for cell in ws[i]:
                    cell.fill = _PF("solid", fgColor=c.lstrip("#"))
        if usd_formula:   # USD = ROUND(amount / FX rate, 2), live, so a changed rate recalculates
            from openpyxl.utils import get_column_letter as _gcl
            cols = list(df.columns)
            ca, cf, cu = (_gcl(cols.index(c) + 1) for c in ("amount", "fx_units_per_usd", "amount_usd"))
            for i in range(2, len(df) + 2):
                if ws[f"{ca}{i}"].value is not None and ws[f"{cf}{i}"].value is not None:
                    ws[f"{cu}{i}"] = f"=ROUND({ca}{i}/{cf}{i},2)"
        pd.DataFrame([{"colour": k, "meaning": k} for k in FILL]).to_excel(xw, sheet_name="Legend", index=False)
        for i, k in enumerate(FILL, start=2):
            xw.sheets["Legend"].cell(i, 1).fill = _PF("solid", fgColor=FILL[k].lstrip("#"))
    return buf.getvalue()


def page_data():
    st.title("Data")
    status = flag_status()
    st.caption("Highlight: " + " · ".join(f"{k}" for k in FILL) + ". The raw file is never changed; the cleaned "
               "version applies approved fixes only.")
    raw = read_raw(raw_path(D))
    raw.insert(0, "row", [int(i) + 2 for i in raw.index])
    cleaned = DS.df[["row", "invoice_id", "date", "supplier", "supplier_raw", "category", "plant", "amount",
                     "currency_raw", "fx_units_per_usd", "amount_usd", "include_in_spend", "is_credit_note",
                     "open_issues", "applied_fixes", "ap_follow_up"]]
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Raw (as uploaded)")
        st.dataframe(styled(raw, status), hide_index=True, width="stretch")
        st.download_button("Download raw as Excel", excel_with_fills(raw, status, "Raw"), "raw_data.xlsx",
                           key="dl-raw")
    with c2:
        st.subheader(f"Cleaned ({VERSION})")
        st.dataframe(styled(cleaned, status), hide_index=True, width="stretch")
        st.download_button("Download cleaned as Excel", excel_with_fills(cleaned, status, f"Cleaned {VERSION}", True),
                           f"cleaned_data_{VERSION}.xlsx", key="dl-clean")
    st.caption(f"Versions: {', '.join(sorted(p.name for p in (D / 'clean').glob('v[0-9][0-9][0-9]')))} · raw file "
               f"SHA-256 {DS.manifest['raw_sha256'][:12]}…")


def page_calculations():
    st.title("Calculations")
    if not ss.history:
        st.info("Ask a question first; every calculation behind every answer appears here.")
    for idx, h in reversed(list(enumerate(ss.history))):
        a = h["ans"]
        v = a.get("verification", {}).get("status", "")
        with st.expander(f"{a['question']}  ·  {a['status']}{' · ' + v if v else ''}  ·  {a['data_version']}"):
            st.write(a.get("interpretation", ""))
            if a.get("code"):
                st.code(a["code"], language="python")
            if a.get("verification", {}).get("numbers"):
                st.dataframe(pd.DataFrame([{"number": n["label"], "scenario": n["scenario"], "pandas": n["app_value"],
                                            "independent": n.get("independent_value"),
                                            "checks": "; ".join(("✓ " if c["ok"] else "✗ ") + c["check"]
                                                                for c in n["checks"])}
                                           for n in a["verification"]["numbers"]]), hide_index=True,
                             width="stretch")
            if a.get("cited_rows"):
                st.dataframe(rows_table(a["cited_rows"]), hide_index=True, width="stretch")
            if a["status"] == "answered" and a.get("numbers"):
                st.download_button("See citations & calculation (whole answer)", workbook_bytes(a, DS),
                                   f"calculation_{idx + 1}.xlsx", key=f"calc-{idx}-{VERSION}")


def insights():
    """Business insights, each built from verified agent answers (so every number has citations)."""
    k = ("insights", ss.engine_key)
    if k in ss.cache:
        return ss.cache[k]
    out = []
    df = DS.df[DS.df["include_in_spend"]]
    top = cached_ask("top 3 suppliers")
    if top["status"] == "answered":
        lead = top["table"][0]["supplier"]
        share = cached_ask(f"what % of total spend is {lead}")
        text = share["headline"] + " " + " ".join(share.get("details", [])) + " " + top["headline"]
        out.append(("Spend is concentrated", text, [top, share]))
    per_cat = df.groupby("category")["supplier"].nunique()
    singles = list(per_cat[per_cat == 1].index)
    if singles:
        asks = [cached_ask(f"spend on {c}") for c in singles]
        asks = sorted([x for x in asks if x["status"] == "answered"], key=lambda x: -x["numbers"][0]["value"])
        parts = [f"{x['plan']['filters']['category'][0]}: only {df[df['category'] == x['plan']['filters']['category'][0]]['supplier'].iloc[0]} "
                 f"({fmt_usd(x['numbers'][0]['value'])})" for x in asks]
        out.append((f"{len(singles)} of {len(per_cat)} categories rely on a single supplier",
                    "; ".join(parts) + ". No second source in this data: get alternative quotes before negotiating "
                                       "hard, and check supply risk.", asks))
    plant = cached_ask("spend by plant")
    if plant["status"] == "answered":
        out.append(("Plant split", plant["headline"] + " " + " ".join(plant.get("details", [])) +
                    " Suppliers that serve both plants are candidates for one pooled contract.", [plant]))
    anom = cached_ask("any duplicate or unusual invoices")
    if anom["status"] == "answered":
        keep = [d for d in anom["details"] if d.startswith(("Duplicate", "Unconfirmed"))]
        if keep:
            out.append(("Money at stake in open items", " ".join(keep), [anom]))
    ss.cache[k] = out
    return out


def page_findings():
    st.title("Findings")
    st.subheader("Business insights")
    for j, (title, text, asks) in enumerate(insights()):
        ok = all(a.get("verification", {}).get("status") == "verified" for a in asks)
        st.markdown(f"**{title}** " + ('<span class="ays-ok">✓ Verified</span>' if ok
                                        else '<span class="ays-bad">not verified</span>'), unsafe_allow_html=True)
        st.write(text)
        cols = st.columns(min(4, len(asks)))
        for k, a in enumerate(asks):
            with cols[k % len(cols)]:
                if a["status"] == "answered":
                    answer_xlsx_button(a, f"ins-{j}-{k}", f"See citations & calculation" +
                                       (f" ({k + 1})" if len(asks) > 1 else ""))
    st.subheader("What the data check flagged")
    rv = DS.review
    st.dataframe(pd.DataFrame([{"id": i["issue_id"], "status": i["status"], "confidence": i["confidence"],
                                "issue": i["title"],
                                "change to naive total": "unknown" if i["usd_impact"] is None else fmt_usd(i["usd_impact"]),
                                "independent check": "✓" if issue_check(i)[0]["ok"] else "✗",
                                "suggested fix": i["suggested_fix"]["description"],
                                "decided by": i.get("decided_by") or ""} for i in rv["issues"]]),
                 hide_index=True, width="stretch")
    for i in rv["issues"]:
        with st.expander(f"{i['issue_id']} · {i['title']}"):
            issue_impact_line(i, "fi")
            st.write(i["what_probably_happened"])
            st.caption(f"Impact: {i['impact_note']}  ·  Confidence: {i['confidence']} ({i['confidence_reason']})")
            st.dataframe(pd.DataFrame(i["evidence"]), hide_index=True, width="stretch")
    if rv.get("checks_with_no_findings"):
        st.caption("No findings for: " + ", ".join(rv["checks_with_no_findings"]))


def page_queue():
    st.title("Approval queue")
    st.caption("Nothing changes until a named person approves it. Every decision creates a new data version, and all "
               "answers and Excel files are recalculated straight away.")
    if not reviewer:
        st.warning("Enter your name in the sidebar to approve or reject.")
    issues, reps = pending_counts()
    if not issues and not reps:
        st.success("Nothing waiting.")
    for i in issues:
        with st.container(border=True):
            st.markdown(f"**{i['issue_id']} · {i['title']}**  \nConfidence: {i['confidence']}")
            issue_impact_line(i, "q")
            st.write(i["what_probably_happened"])
            st.caption(f"Suggested fix: {i['suggested_fix']['description']}  ·  {i['impact_note']}")
            with st.expander("Rows"):
                st.dataframe(pd.DataFrame(i["evidence"]), hide_index=True, width="stretch")
            params = {}
            p = i["suggested_fix"]["params"]
            if i["suggested_fix"]["action"] == "convert_currency":
                params["units_per_usd"] = st.number_input(f"{p['currency']} per USD (editable)",
                                                          value=float(p.get("units_per_usd") or 0) or None,
                                                          min_value=0.0, format="%.4f", key=f"fx-{i['issue_id']}")
            if i["suggested_fix"]["action"] in REQUIRED_PARAMS and "value" in REQUIRED_PARAMS[i["suggested_fix"]["action"]] \
                    and p.get("value") is None:
                params["value"] = st.text_input("Value to set (required to approve)", key=f"val-{i['issue_id']}")
            note = st.text_input("Note", key=f"note-{i['issue_id']}")
            c1, c2 = st.columns(2)
            if c1.button("Approve", key=f"ap-{i['issue_id']}", type="primary", disabled=not reviewer):
                clean_params = {k: (float(v) if k in ("units_per_usd",) and v else v) for k, v in params.items() if v}
                if i["suggested_fix"]["action"] == "set_amount" and "value" in clean_params:
                    clean_params["value"] = float(clean_params["value"])
                try:
                    decide_and_reclean(D, i["issue_id"], "approved", reviewer, clean_params, note or None)
                    rerun_history()
                    st.rerun()
                except (ReviewError, CleaningError, ValueError) as e:
                    st.error(str(e))
            if c2.button("Reject", key=f"rj-{i['issue_id']}", disabled=not reviewer):
                decide_and_reclean(D, i["issue_id"], "rejected", reviewer, {}, note or None)
                rerun_history()
                st.rerun()
    for r in reps:
        with st.container(border=True):
            st.markdown(f"**{r['id']} · 'This looks wrong' on:** {r['question']}")
            st.caption(f"Answer at the time ({r['data_version']}): {r['answer']}")
            st.write(f"Reported by {r['reported_by']} at {r['reported_at']}: {r['note'] or '(no note)'}")
            note = st.text_input("Note", key=f"rnote-{r['id']}")
            c1, c2 = st.columns(2)
            for col, label, status in ((c1, "Confirm problem", "confirmed"), (c2, "Dismiss", "dismissed")):
                if col.button(label, key=f"{status}-{r['id']}", disabled=not reviewer):
                    items = reports(D)
                    for x in items:
                        if x["id"] == r["id"]:
                            x.update(status=status, decided_by=reviewer, decided_at=now_utc(), decision_note=note)
                    save_reports(D, items)
                    audit(D, {"type": "approval", "by": reviewer, "issue_id": r["id"], "decision": status,
                              "note": note, "summary": f"{r['id']} {status}: {r['question']}"})
                    st.rerun()
    st.subheader("Decided")
    decided = [i for i in DS.review["issues"] if i["status"] != "pending"]
    for i in decided:
        with st.expander(f"{i['issue_id']} · {i['status']} by {i['decided_by']} · {i['title']}"):
            st.caption(f"{i['decided_at']} · note: {i.get('decision_note') or '-'}")
            if i["status"] == "approved" and i["suggested_fix"]["action"] == "convert_currency":
                cur = {**i["suggested_fix"]["params"], **i.get("param_overrides", {})}
                newr = st.number_input(f"Change the {cur['currency']} per USD rate", value=float(cur["units_per_usd"]),
                                       min_value=0.0001, format="%.4f", key=f"fxedit-{i['issue_id']}")
                if st.button("Update rate", key=f"fxbtn-{i['issue_id']}", disabled=not reviewer):
                    decide_and_reclean(D, i["issue_id"], "approved", reviewer, {"units_per_usd": float(newr)},
                                       f"Rate changed to {newr:g}")
                    rerun_history()
                    st.rerun()
            if st.button("Undo (back to pending)", key=f"undo-{i['issue_id']}", disabled=not reviewer):
                rv = load_review(review_path(D))
                for x in rv["issues"]:
                    if x["issue_id"] == i["issue_id"]:
                        x.setdefault("history", []).append({"decision": "reopened", "by": reviewer, "at": now_utc()})
                        x.update(status="pending", decided_by=None, decided_at=None)
                save_review(rv, review_path(D))
                audit(D, {"type": "approval", "by": reviewer, "issue_id": i["issue_id"], "decision": "reopened",
                          "summary": f"{i['issue_id']} reopened"})
                recleaned(D, f"After {i['issue_id']} reopened", reviewer)
                rerun_history()
                st.rerun()
    done = [r for r in reports(D) if r["status"] != "pending"]
    if done:
        st.dataframe(pd.DataFrame(done)[["id", "question", "status", "decided_by", "decision_note"]],
                     hide_index=True, width="stretch")


def page_audit():
    st.title("Audit log")
    log = read_audit(D)
    if not log:
        st.info("Nothing logged yet.")
        return
    df = pd.DataFrame([{"time (UTC)": e["at"], "type": e["type"], "by": e.get("by", ""),
                        "item": e.get("question") or e.get("issue_id") or "", "decision / result":
                        e.get("decision") or e.get("verification") or e.get("status") or "",
                        "data version": e.get("data_version", ""), "summary": e.get("summary", "")}
                       for e in reversed(log)])
    kinds = st.multiselect("Show", sorted(df["type"].unique()), default=sorted(df["type"].unique()))
    st.dataframe(df[df["type"].isin(kinds)], hide_index=True, width="stretch")
    st.download_button("Download audit log (CSV)", df.to_csv(index=False).encode(), "audit_log.csv", key="dl-audit")
    st.subheader("Details")
    for e in list(reversed(log))[:30]:
        with st.expander(f"{e['at']} · {e['type']} · {e.get('question') or e.get('summary', '')}"[:150]):
            if e.get("code"):
                st.code(e["code"], language="python")
            st.json({k: v for k, v in e.items() if k != "code"}, expanded=False)


def page_report():
    st.title("Spend summary")
    total = cached_ask("total spend")
    asks = [total, cached_ask("top 3 suppliers"), cached_ask("spend by category"), cached_ask("spend by plant"),
            cached_ask("spend by month")]
    ok = all(a.get("verification", {}).get("status") == "verified" for a in asks)
    issues, reps = pending_counts()
    lines = [f"# Spend summary: {DS.period_start} to {DS.period_end}", "",
             f"Source: {DS.manifest['raw_file']}, data version {VERSION}, prepared {date.today():%d %b %Y}. "
             + ("Every figure was recomputed independently and matched." if ok else
                "Some figures could not be verified and are marked."), ""]
    for a in asks:
        if a["status"] == "answered":
            lines.append(f"- {a['headline']}")
            lines += [f"  - {d}" for d in a.get("details", []) if not d.startswith("Only ")]
        else:
            lines.append(f"- ({a['question']}): {a['headline']}")
    lines += ["", "## What it means"]
    for title, text, _ in insights():
        lines.append(f"- **{title}.** {text}")
    cleaning = sorted({c for a in asks for c in a.get("cleaning", [])})
    if cleaning:
        lines += ["", "## Data fixes applied (approved)"] + [f"- {c}" for c in cleaning]
    lines += ["", "## Open issues"]
    if not issues and not reps:
        lines.append("- None.")
    for i in issues:
        lines.append(f"- {i['issue_id']} (pending): {i['title']}. {i['impact_note']}")
    for r in [x for x in reports(D) if x["status"] in ("pending", "confirmed")]:
        lines.append(f"- {r['id']} ({r['status']}): reported answer to '{r['question']}' looks wrong. {r['note']}")
    md = "\n".join(lines)
    st.markdown("\n".join(lines[:3]))
    for j, a in enumerate(asks):
        c1, c2 = st.columns([4, 1], vertical_alignment="top")
        if a["status"] == "answered":
            c1.markdown(f"- {a['headline']}" + "".join(f"\n  - {d}" for d in a.get("details", []) if not d.startswith("Only ")))
            with c2:
                answer_xlsx_button(a, f"rep-{j}", "Citations & calculation")
        else:
            c1.markdown(f"- ({a['question']}): {a['headline']}")
    rest = lines[lines.index("## What it means"):]
    st.markdown("\n".join(rest[:1]))
    for j, (title, text, ia) in enumerate(insights()):
        c1, c2 = st.columns([4, 1], vertical_alignment="top")
        c1.markdown(f"- **{title}.** {text}")
        with c2:
            if ia and ia[0]["status"] == "answered":
                answer_xlsx_button(ia[0], f"repi-{j}", "Citations & calculation")
    st.markdown("\n".join(rest[1 + len(insights()):]))
    st.download_button("Download summary (.md)", md.encode(), f"spend_summary_{VERSION}.md", key="dl-report")


def evaluation_workbook(raw, items):
    """Raw rows + every naive number as a live SUMIFS on them, next to the agent's verified value."""
    from openpyxl import Workbook as _WB
    wb = _WB()
    ws = wb.active
    ws.title = "Raw rows"
    ws.append(["Row in file", "Invoice ID", "Date", "Month", "Supplier (as typed)", "Category", "Plant",
               "Amount (as typed, any currency)", "Currency"])
    for _, r in raw.iterrows():
        ws.append([int(r["row"]), r["invoice_id"], r["date_raw"], r["date"].strftime("%Y-%m") if pd.notna(r["date"]) else "",
                   r["supplier"], r["category"], r["plant"], None if pd.isna(r["amount"]) else float(r["amount"]),
                   r["currency"]])
    last = ws.max_row
    col = {"supplier": "E", "plant": "G", "month": "D"}
    cmp_ = wb.create_sheet("Comparison")
    cmp_.append(["Question", "Item", "Naive (app)", "Naive (live formula on raw rows)", "Agent (verified)",
                 "Independent check", "Agent = check", "Raw = agent", "What went wrong in the raw version"])
    for i, it in enumerate(items, start=2):
        crit = it["naive_crit"]
        f = (f"=SUM('Raw rows'!$H$2:$H${last})" if not crit else
             f"=SUMIFS('Raw rows'!$H$2:$H${last},'Raw rows'!${col[crit[0]]}$2:${col[crit[0]]}${last},{json.dumps(crit[1])})")
        cmp_.append([it["question"], it["item"], it["naive_value"], f, it["agent_value"], it["independent_value"],
                     it["agent = check"], f'=IF(ABS(D{i}-E{i})<0.5,"✓","✗")', it["why"]])
        for c in ("C", "D", "E", "F"):
            cmp_[f"{c}{i}"].number_format = "#,##0"
    for w in (ws, cmp_):
        for c in w[1]:
            c.font = Font(bold=True)
    wb.calculation.fullCalcOnLoad = True
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def page_evaluation():
    st.title("Evaluation: naive answer vs agent vs independent check")
    st.caption("Naive = a one-line pandas query on the raw file (what an 'upload a CSV and ask' tool does). Agent = "
               "the question agent on the cleaned data. Independent = the verification agent's second calculation.")
    raw = load_invoices(raw_path(D))
    issues = DS.review["issues"]
    canon = next((i["suggested_fix"]["params"]["value"] for i in issues if i["check"] == "supplier_name_variant"),
                 raw.groupby("supplier")["amount"].sum().idxmax())
    items, asked = [], []

    def why(rows, naive, agent, supplier_level=False):
        if agent is None or (naive is not None and abs(naive - agent) < 0.5):
            return "Nothing: same answer."
        rs = set(rows)
        reasons, notes = [], []
        for i in issues:
            if not rs & set(i["rows"]):
                continue
            c = i["check"]
            if c == "non_usd_currency":
                reasons.append(f"counted {i['suggested_fix']['params']['currency']} amounts as dollars ({i['issue_id']})")
            elif c.startswith("duplicate"):
                reasons.append(f"counted a duplicate invoice twice ({i['issue_id']})")
            elif c == "supplier_name_variant":
                if supplier_level:
                    reasons.append(f"missed invoices under another spelling of the name ({i['issue_id']})")
            elif c == "amount_outlier" and i["status"] == "pending":
                notes.append(f"note: {i['invoice_ids'][0]} is still unconfirmed, both answers include it as recorded "
                             f"({i['issue_id']})")
            elif c not in ("negative_amount",) and i["status"] == "approved":
                reasons.append(f"{i['title']} ({i['issue_id']})")
        return "; ".join(reasons + notes) or "Differs; see the flagged rows."

    def add(question, item, naive, naive_rows, ans, key_match, crit=None, supplier_level=False):
        if ans not in asked:
            asked.append(ans)
        n = next((x for x in ans.get("numbers", []) if x["scenario"] == "recorded" and key_match(x)), None)
        vnum = next((x for x in ans.get("verification", {}).get("numbers", []) if n and x["key"] == n["key"]), None)
        t = twin(ans, n) if n else None
        items.append({
            "question": question, "item": item, "naive_value": naive, "naive_crit": crit,
            "agent_value": n["value"] if n else None, "independent_value": vnum.get("independent_value") if vnum else None,
            "naive (raw file)": fmt_usd(naive),
            "agent": (fmt_num(n) + (f" ({fmt_num(t)} if corrected)" if t and abs(t["value"] - n["value"]) > .005 else ""))
            if n else ans.get("headline", "")[:80],
            "independent check": fmt_num(n, vnum.get("independent_value")) if vnum else "",
            "agent = check": "✓" if vnum and vnum["ok"] else "✗",
            "raw = agent": "✓" if n and abs(naive - n["value"]) < .5 else "✗",
            "why": why(list(naive_rows) + (n["rows"] if n else []), naive, n["value"] if n else None, supplier_level)})

    a = cached_ask("total spend")
    add("What was our total spend?", "Total", float(raw["amount"].sum()), raw["row"], a, lambda x: True)
    g = raw.groupby("supplier")["amount"].sum()
    a = cached_ask("who is our biggest supplier")
    n0 = next((x for x in a.get("numbers", []) if x["scenario"] == "recorded"), None)
    add("Who is our biggest supplier?", f"raw says {g.idxmax()}, agent says {n0['label'] if n0 else '?'}",
        float(g.max()), raw.loc[raw["supplier"] == g.idxmax(), "row"].tolist() + (n0["rows"] if n0 else []),
        a, lambda x: x is n0, ("supplier", g.idxmax()), True)
    a = cached_ask(f"how much did we spend with {canon}")
    add(f"How much did we spend with {canon}?", canon, float(raw.loc[raw["supplier"] == canon, "amount"].sum()),
        raw.loc[raw["supplier"] == canon, "row"], a, lambda x: True, ("supplier", canon), True)
    a = cached_ask("spend by plant")
    for plant, val in raw.groupby("plant")["amount"].sum().items():
        add("What's our spend by plant?", plant, float(val), raw.loc[raw["plant"] == plant, "row"], a,
            lambda x, p=plant: x.get("group") == p, ("plant", plant))
    a = cached_ask("spend by month")
    for m, val in raw.groupby(raw["date"].dt.strftime("%Y-%m"))["amount"].sum().items():
        add("How did spend trend month by month?", m, float(val),
            raw.loc[raw["date"].dt.strftime("%Y-%m") == m, "row"], a, lambda x, m=m: x.get("group") == m, ("month", m))
    df = pd.DataFrame(items)[["question", "item", "naive (raw file)", "agent", "independent check", "agent = check",
                              "raw = agent", "why"]].rename(columns={"why": "what went wrong in the raw version"})
    st.dataframe(df, hide_index=True, width="stretch")
    st.caption(f"Agent matched its independent check on {int((df['agent = check'] == '✓').sum())} of {len(df)} items; "
               f"the naive raw answer matched the agent on {int((df['raw = agent'] == '✓').sum())} of {len(df)}.")
    st.download_button("Download evaluation (Excel, naive numbers as live formulas on the raw rows)",
                       evaluation_workbook(raw, items), f"evaluation_{VERSION}.xlsx", mime=XLSX_MIME,
                       key=f"dl-eval-{VERSION}")
    st.markdown("**Agent calculations behind each question**")
    cols = st.columns(len(asked))
    for j, a in enumerate(asked):
        with cols[j]:
            st.caption(a["question"])
            if a["status"] == "answered":
                answer_xlsx_button(a, f"ev-{j}", "Citations & calculation")


def page_blueprint():
    st.title("Blueprint")


# ------------------------------------------------------------------ navigation
issues_p, reps_p = pending_counts()
badge = len(issues_p) + len(reps_p)
nav = st.segmented_control("Navigation", NAV, default=ss.nav_last, key="nav", label_visibility="collapsed",
                           format_func=lambda x: f"{x} ({badge})" if x == "Approval queue" and badge else x)
ss.nav_last = nav or ss.nav_last
{"Ask": page_ask, "Data (Excel)": page_data, "Calculations": page_calculations, "Findings": page_findings,
 "Approval queue": page_queue, "Audit log": page_audit, "Report": page_report, "Evaluation": page_evaluation,
 "Blueprint": page_blueprint}[ss.nav_last]()
