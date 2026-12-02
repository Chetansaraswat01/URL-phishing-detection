"""
Feature extraction for Phishing / Malicious URL Detection.

Every feature here is derived purely from the URL string itself (lexical +
structural), so the exact same function can be used at training time and at
live inference time with zero network round-trips (WHOIS, DNS, etc.) and
therefore near-instant response for the web app.

Feature groups:
  - Lexical:   length, character ratios, entropy, special characters
  - Structural: subdomains, path depth, query params, TLD, port
  - Heuristic/behavioral: IP-as-host, URL shorteners, suspicious keywords,
                           brand-impersonation hints, punycode/homoglyph hints
"""

import re
import math
from urllib.parse import urlparse
from collections import Counter

SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly",
    "adf.ly", "bit.do", "cutt.ly", "rb.gy", "shorturl.at", "tiny.cc",
    "rebrand.ly", "v.gd",
}

SUSPICIOUS_WORDS = [
    "login", "signin", "verify", "account", "update", "secure", "bank",
    "confirm", "password", "ebayisapi", "webscr", "paypal", "wallet",
    "security", "billing", "suspend", "unlock", "support", "alert",
    "invoice", "gift", "free", "bonus", "claim", "reset",
]

BRAND_NAMES = [
    "paypal", "google", "facebook", "amazon", "apple", "microsoft",
    "netflix", "instagram", "whatsapp", "bankofamerica", "chase",
    "wellsfargo", "hsbc", "icloud", "outlook", "linkedin", "ebay",
]

IP_PATTERN = re.compile(
    r"^(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)$"
)


def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    length = len(s)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _safe_urlparse(url: str):
    u = url.strip()
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", u):
        u = "http://" + u
    return urlparse(u)


def extract_features(raw_url: str) -> dict:
    """Return a flat dict of numeric features for a single URL."""
    url = (raw_url or "").strip()
    try:
        parsed = _safe_urlparse(url)
    except ValueError:
        parsed = urlparse("http://invalid.invalid")
    host = parsed.netloc.split("@")[-1].split(":")[0].lower()
    path = parsed.path or ""
    query = parsed.query or ""
    full = url.lower()

    labels_in_host = host.split(".") if host else []
    subdomain_count = max(len(labels_in_host) - 2, 0)

    digits = sum(c.isdigit() for c in url)
    letters = sum(c.isalpha() for c in url)
    special_chars = sum(1 for c in url if c in "!@#$%^&*()_+-=[]{}|;:'\",.<>?/~`")

    feats = {
        # --- lexical / length ---
        "url_length": len(url),
        "host_length": len(host),
        "path_length": len(path),
        "query_length": len(query),
        "num_dots": url.count("."),
        "num_hyphens": url.count("-"),
        "num_underscores": url.count("_"),
        "num_slashes": url.count("/"),
        "num_digits": digits,
        "num_letters": letters,
        "digit_ratio": digits / len(url) if url else 0.0,
        "special_char_count": special_chars,
        "num_at": url.count("@"),
        "num_equal": url.count("="),
        "num_question": url.count("?"),
        "num_ampersand": url.count("&"),
        "num_percent": url.count("%"),
        "has_double_slash_redirect": 1 if "//" in path else 0,
        "entropy": round(_shannon_entropy(url), 4),

        # --- structural ---
        "subdomain_count": subdomain_count,
        "path_depth": len([p for p in path.split("/") if p]),
        "num_query_params": len(query.split("&")) if query else 0,
        "tld_length": len(host.split(".")[-1]) if "." in host else 0,

        # --- heuristic / behavioral ---
        "uses_https": 1 if parsed.scheme == "https" else 0,
        "has_ip_host": 1 if IP_PATTERN.match(host) else 0,
        "is_shortener": 1 if host in SHORTENERS else 0,
        "has_port": 1 if (":" in parsed.netloc.split("@")[-1]) else 0,
        "suspicious_word_count": sum(1 for w in SUSPICIOUS_WORDS if w in full),
        "brand_in_subdomain_or_path": 1 if any(
            b in (".".join(labels_in_host[:-2]) + path).lower() for b in BRAND_NAMES
        ) else 0,
        "has_punycode": 1 if "xn--" in host else 0,
        "hyphen_in_host": host.count("-"),
    }
    return feats


FEATURE_NAMES = list(extract_features("http://example.com/test?a=1").keys())


def extract_features_batch(urls):
    """Vectorized-ish helper for building a training DataFrame."""
    import pandas as pd
    rows = [extract_features(u) for u in urls]
    return pd.DataFrame(rows, columns=FEATURE_NAMES)


if __name__ == "__main__":
    samples = [
        "https://www.google.com/search?q=test",
        "http://192.168.1.1/login.php",
        "http://paypal-secure-login.verify-account.tk/signin",
        "bit.ly/3xYzA1",
    ]
    for s in samples:
        print(s, "->", extract_features(s))
