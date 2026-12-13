"""Structured matching and YOLO verification used by app2.py (revision 2).

Same logic as experiments/07_structured_matcher.py and the S5 pathway of
experiments/08_pathways_eval.py, so that what is evaluated is what runs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from kbparse import BRAND_ALIASES, SUGAR_CRITICAL, find_brand, lev1, norm_text, parse, parse_volume_ml, variant_tokens

# brand of every YOLO class (for verification of YOLO detections by Gemini)
YOLO_CLASS_BRAND = {
    "C1000": "you c1000", "Coca Cola": "coca-cola", "Milo": "milo",
    "Nipis Madu": "nipis madu", "Pocari Sweat": "ion water", "Ion Water": "ion water",
    "Teh Kotak": "teh kotak", "Teh Pucuk": "teh pucuk harum",
    "Teh Pucuk Lass Sugar": "teh pucuk harum", "Ultra Milk FC": "ultra milk",
}


def resolve_brand(merek, varian, nama):
    """Gemini kadang menulis merek induk (mis. 'Pocari Sweat') padahal produknya lini
    tersendiri di basis data (mis. 'Ion Water'). Kalau varian/nama memuat merek lain
    yang ada di basis data, merek itu yang dipakai."""
    merek, varian, nama = (x if isinstance(x, str) else "" for x in (merek, varian, nama))
    rest = " ".join(x for x in (varian, nama) if x)
    b_m = find_brand(merek)
    if b_m:
        t = " " + norm_text(rest) + " "
        for al in BRAND_ALIASES.get(b_m, []):
            t = t.replace(f" {al} ", " ")
        b_sub = find_brand(t)
        return b_sub if (b_sub and b_sub != b_m) else b_m
    return find_brand(rest)


def _cat(g: float) -> str:
    return "A" if g <= 1 else "B" if g <= 5 else "C" if g <= 10 else "D"


def _fuzzy_jaccard(q: frozenset, r: frozenset) -> float:
    if not q and not r:
        return 1.0
    hit = sum(any(a == b or (min(len(a), len(b)) >= 4 and lev1(a, b)) for b in r) for a in q)
    return hit / max(1, len(q) + len(r) - hit)


class StructuredMatcher:
    """kb: DataFrame with name, netto, gula_per_100ml (as loaded by app2.py).
    sim_fn(query) -> np.ndarray of similarities aligned with kb rows
    (app2.py passes the all-MiniLM-L6-v2 cosine it already computes)."""

    def __init__(self, kb: pd.DataFrame, sim_fn, margin: float = 0.10, vol_tol: float = 0.03):
        self.kb = kb.reset_index(drop=True).copy()
        self.sim_fn = sim_fn
        self.margin, self.vol_tol = margin, vol_tol
        P = [parse(n, v) for n, v in zip(self.kb["name"], self.kb["netto"])]
        self.kb["_brand"] = [p["brand"] for p in P]
        self.kb["_variant"] = [p["variant"] for p in P]
        self.kb["_critical"] = [p["critical"] for p in P]
        self.kb["_cat"] = self.kb["gula_per_100ml"].astype(float).apply(_cat)

    def match(self, merek, varian, netto_ml, nama) -> dict:
        merek, varian, nama = (x if isinstance(x, str) else "" for x in (merek, varian, nama))
        text = " ".join(x for x in (merek, varian, nama) if x)
        brand = resolve_brand(merek, varian, nama)
        if brand is None:
            return {"status": "rejected", "reason": "Merek tidak ada di basis data", "candidates": []}
        vtext = " ".join(x for x in (varian, nama) if x)
        b_parent = find_brand(merek)
        if b_parent and b_parent != brand:  # buang juga nama merek induk dari teks varian
            vtext = " " + norm_text(vtext) + " "
            for al in BRAND_ALIASES.get(b_parent, []):
                vtext = vtext.replace(f" {al} ", " ")
        qvar = variant_tokens(vtext, brand)
        qcrit = frozenset(qvar & SUGAR_CRITICAL)
        try:
            netto_ml = float(netto_ml) if netto_ml not in (None, "") else None
        except (TypeError, ValueError):
            netto_ml = None
        if netto_ml is None or netto_ml != netto_ml:
            netto_ml = parse_volume_ml(nama)
        cand = self.kb[(self.kb._brand == brand)]
        cand = cand[cand._critical == qcrit]
        if cand.empty:
            return {"status": "rejected", "reason": "Varian (mis. less sugar/zero) tidak ada di basis data",
                    "candidates": []}
        if netto_ml:
            sized = cand[(cand.netto.astype(float) - netto_ml).abs() <= self.vol_tol * netto_ml]
            if sized.empty:
                return {"status": "ambiguous", "reason": f"Ukuran {netto_ml:g} ml tidak ada di basis data",
                        "candidates": cand["name"].tolist()[:5]}
            cand = sized
        qv = qvar - SUGAR_CRITICAL
        jac = np.array([_fuzzy_jaccard(qv, v - SUGAR_CRITICAL) for v in cand._variant])
        sem = np.asarray(self.sim_fn(text))[cand.index.to_numpy()]
        score = 0.6 * jac + 0.4 * sem
        order = np.argsort(-score)
        cand, score, jac = cand.iloc[order], score[order], jac[order]
        if qv and jac[0] == 0:
            return {"status": "ambiguous", "reason": "Varian tidak cocok dengan record mana pun",
                    "candidates": cand["name"].tolist()[:5]}
        contenders = cand[score >= score[0] - self.margin]
        top = cand.iloc[0]
        if len(contenders) == 1 or contenders._cat.nunique() == 1:
            return {"status": "accepted", "record": top["name"], "reason": "",
                    "candidates": cand["name"].tolist()[:5]}
        return {"status": "ambiguous", "reason": "Beberapa record cocok dengan kategori gula berbeda",
                "candidates": contenders["name"].tolist()[:5]}


def verify_yolo_class(yolo_class: str, gemini: dict) -> str:
    """'agree' | 'disagree' | 'unknown' -- does Gemini confirm the YOLO class?"""
    if not gemini or gemini.get("nama_produk") == "error":
        return "unknown"
    if gemini.get("produk_dikenali") is False or gemini.get("nama_produk") == "tidak dikenali":
        return "unknown" if not gemini.get("merek") else "disagree"
    text = " ".join(str(gemini.get(k) or "") for k in ("merek", "varian", "nama_produk"))
    brand = resolve_brand(gemini.get("merek"), gemini.get("varian"), gemini.get("nama_produk"))
    if brand is None or brand != YOLO_CLASS_BRAND.get(yolo_class):
        return "disagree"
    crit_g = set(variant_tokens(text, brand) & SUGAR_CRITICAL)
    crit_y = {"less"} if ("Lass Sugar" in yolo_class or "Less Sugar" in yolo_class) else set()
    return "agree" if crit_g == crit_y else "disagree"
