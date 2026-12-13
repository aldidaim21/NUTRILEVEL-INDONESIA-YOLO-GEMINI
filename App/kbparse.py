"""Parse beverage names into (brand, variant tokens, volume in ml).

Used by the KB audit (06) and the structured matcher (07). The brand list is
built from the NutriScan knowledge base; extend BRAND_ALIASES when products
are added.
"""
from __future__ import annotations

import re



def norm_text(s: str) -> str:
    s = (s or "").lower().replace("-", " ")
    s = re.sub(r"[^a-z0-9\. ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()

# canonical brand -> aliases (normalised text). Longest alias wins.
BRAND_ALIASES: dict[str, list[str]] = {
    "pocari sweat": ["pocari sweat", "pocari"],
    "activ water": ["activ water"],
    "adem sari": ["adem sari ching ku", "adem sari", "ching ku"],
    "aqua": ["aqua"],
    "asia panda": ["asia panda"],
    "bear brand": ["bear brand"],
    "big": ["big soft drink", "big cola"],
    "bintang": ["bintang radler", "bintang"],
    "coca-cola": ["coca cola", "cocacola", "coke"],
    "coolant": ["coolant"],
    "fanta": ["fanta"],
    "fibe mini": ["fibe mini"],
    "floridina": ["floridina"],
    "frestea": ["frestea", "fres tea"],
    "frisian flag": ["frisian flag"],
    "fruitamin": ["fruitamin"],
    "golda": ["golda"],
    "good day": ["good day"],
    "good mood": ["good mood"],
    "hydro coco": ["hydro coco"],
    "ichi ocha": ["ichi ocha"],
    "ichitan": ["ichitan"],
    "indomaret": ["indomaret"],
    "indomilk": ["indomilk"],
    "ion water": ["ion water"],
    "isoplus": ["isoplus"],
    "javana": ["javana"],
    "kapal api": ["kapal api"],
    "kin": ["kin sterilized", "kin"],
    "kiranti": ["kiranti"],
    "kopi kenangan": ["kopi kenangan"],
    "kopiko": ["kopiko"],
    "kratingdaeng": ["kratingdaeng", "krating daeng"],
    "le minerale": ["le minerale"],
    "lotte milkis": ["milkis", "lotte"],
    "luwak white koffie": ["luwak white koffie", "luwak"],
    "madu nusantara": ["madu nusantara"],
    "milkido": ["milkido"],
    "milku": ["milku"],
    "milo": ["milo"],
    "minute maid": ["minute maid"],
    "mizone": ["mizone"],
    "mogu-mogu": ["mogu mogu"],
    "morinaga chil go": ["morinaga", "chil go"],
    "mujigae": ["mujigae"],
    "my tea": ["my tea"],
    "naraya": ["naraya"],
    "nescafe": ["nescafe"],
    "nu": ["nu"],
    "nutriboost": ["nutriboost"],
    "nutrive benecol": ["nutrive benecol", "nutrive", "benecol"],
    "oronamin c": ["oronamin c", "oronamin"],
    "pokka": ["pokka"],
    "teh pucuk harum": ["teh pucuk harum", "pucuk harum", "teh pucuk"],
    "s-tee": ["s tee", "stee"],
    "sosro fruit tea": ["sosro fruit tea", "fruit tea"],
    "sosro teh botol": ["sosro teh botol", "teh botol sosro", "teh botol"],
    "sprite": ["sprite"],
    "starbucks": ["starbucks"],
    "tango": ["tango"],
    "taste nirvana": ["taste nirvana"],
    "tebs": ["tebs"],
    "teh gelas": ["teh gelas"],
    "tora cafe": ["tora cafe"],
    "v-soy": ["v soy", "vsoy"],
    "yeo's": ["yeo s", "yeos"],
    "you c1000": ["you c1000", "you c 1000", "c1000", "c 1000"],
    "ultra milk": ["ultra milk", "ultramilk"],
    "teh kotak": ["ultra teh kotak", "teh kotak"],
    "nipis madu": ["nipis madu", "adem sari nipis madu"],
    "teh botol tawar": [],  # handled through sosro teh botol + variant 'tawar'
}

_ALIAS_LIST = sorted(((al, b) for b, als in BRAND_ALIASES.items() for al in als),
                     key=lambda x: -len(x[0]))

# words that describe the product type, not the variant
STOP = set("""minuman drink soft botol kaleng kotak pet susu cair uht steril sterilized
healthy health isotonik isotonic ion supply kemasan juice pulp coffee teh tea milk ml l
dan the with rasa bervitamin vitamin""".split()) - {"milk"}

# variant tokens that change sugar content -> must agree between query and record
SUGAR_CRITICAL = {"less", "zero", "tawar", "nosugar", "light", "lite", "diet", "plain", "tanpa"}

SYN = {"jasmine": "melati", "apple": "apel", "strawberry": "stroberi", "chocolate": "cokelat",
       "coklat": "cokelat", "choco": "cokelat", "original": "", "orginal": "", "reguler": "",
       "regular": "", "classic": "", "aroma": "", "lychhe": "lychee", "full": "fullcream",
       "cream": "", "fc": "fullcream"}


def lev1(a: str, b: str) -> bool:
    """True if a and b are within edit distance 1."""
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) > len(b):
        a, b = b, a
    i = j = diff = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            i += 1
            j += 1
            continue
        diff += 1
        if diff > 1:
            return False
        if len(a) == len(b):
            i += 1
        j += 1
    return diff + (len(b) - j) + (len(a) - i) <= 1


def fix_critical(w: str) -> str:
    """Map near-misses of sugar-critical words (OCR/typo) to the canonical word."""
    if len(w) >= 3:
        for c in SUGAR_CRITICAL:
            if len(c) >= 4 and lev1(w, c):
                return c
    return w


def parse_volume_ml(text: str) -> float | None:
    t = (text or "").lower().replace(",", ".")
    m = re.search(r"(\d+(?:\.\d+)?)\s*(ml|l|liter|litre)\b", t)
    if not m:
        return None
    v = float(m.group(1))
    return v * 1000 if m.group(2) in ("l", "liter", "litre") else v


def find_brand(text: str) -> str | None:
    t = " " + norm_text(text) + " "
    for al, b in _ALIAS_LIST:
        if f" {al} " in t:
            return b
    return None


def variant_tokens(text: str, brand: str | None) -> frozenset[str]:
    t = norm_text(re.sub(r"\d+(?:[\.,]\d+)?\s*(ml|l)\b", " ", text or "", flags=re.I))
    if brand:
        for al in BRAND_ALIASES.get(brand, []) + [norm_text(brand)]:
            t = (" " + t + " ").replace(f" {al} ", " ")
    toks = []
    for w in t.split():
        w = SYN.get(w, w)
        w = fix_critical(w) if w else w
        if not w or w in STOP or w.replace(".", "").isdigit():
            continue
        toks.append(w)
    s = set(toks)
    if {"less", "sugar"} <= s:
        s -= {"sugar"}
    if {"no", "sugar"} <= s or {"tanpa", "gula"} <= s:
        s -= {"no", "sugar", "gula", "tanpa"}
        s.add("nosugar")
    return frozenset(s)


def parse(name: str, netto: float | None = None) -> dict:
    b = find_brand(name)
    vol = parse_volume_ml(name)
    if vol is None and netto is not None and netto == netto:
        vol = float(netto)
    v = variant_tokens(name, b)
    return {"brand": b, "variant": v, "volume_ml": vol, "critical": frozenset(v & SUGAR_CRITICAL)}
