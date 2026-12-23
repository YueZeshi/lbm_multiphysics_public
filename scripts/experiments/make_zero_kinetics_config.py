"""Derive a zero-kinetics copy of an ax config: same case, no reaction heat.

Setting every reaction A = 0 keeps the species machinery (so the compare driver
and the mass bookkeeping work) while removing ALL reaction heat, which isolates
the gas-solid exchange + conduction trajectory from the chemistry feedback.

Usage: python _tmp/make_zero_kinetics_config.py <src.yaml> <dst.yaml>
"""
import io
import re
import sys

src, dst = sys.argv[1], sys.argv[2]
text = io.open(src, encoding="utf8").read()
# rate-constant: {A: <value>, ...} -> A: 0.0
text, n = re.subn(r"(rate-constant:\s*\{A:\s*)[0-9.eE+-]+", r"\g<1>0.0", text)
io.open(dst, "w", encoding="utf8", newline="\n").write(text)
print(f"{dst}: zeroed {n} rate constants")
