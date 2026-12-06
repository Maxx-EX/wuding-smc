"""Generate the frozen 1,000-prompt distortion probe set (SPEC §8.3, §9.5).

The probe set is drawn once, seed-fixed, and version-controlled. Changing it invalidates every
psi != 1 comparison that cited the old revision hash, which is why generation is a script and
the output is committed as a config file rather than produced at run time.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

N_PROBES = 1000
SEED = 20261206

TEMPLATES = [
    ("word_problem", "Mia has {a} marbles and buys {b} more. How many marbles does she have now?"),
    ("word_problem", "A crate holds {a} bottles. {b} bottles are removed. How many remain?"),
    ("word_problem", "Each box contains {a} pens. How many pens are in {b} boxes?"),
    ("arithmetic", "Compute {a} + {b} * {c} and give the exact integer."),
    ("arithmetic", "Evaluate ({a} - {b}) / {c} as a fraction in lowest terms."),
    ("arithmetic", "What is the remainder when {a} * {b} is divided by {c}?"),
    ("algebra", "Solve for x: {a}x + {b} = {c}."),
    ("algebra", "Factor the expression x^2 + {a}x + {b}."),
    ("geometry", "A rectangle has sides {a} and {b}. Give its perimeter and area."),
    ("probability", "A bag holds {a} red and {b} blue balls. What is P(red) as a fraction?"),
    ("code", "Write a Python function that returns the sum of the first {a} positive integers."),
    ("code", "Given a list of {a} integers, describe how to find the maximum in O(n)."),
    ("proof", "Prove that the sum of two odd integers is even, in at most four steps."),
    ("proof", "Show that {a} is not divisible by {b}, justifying each step."),
    ("factual", "Name the SI unit of electrical resistance and state its symbol."),
    ("factual", "Which planet has the shortest orbital period in the Solar System?"),
    ("factual", "State the time complexity of binary search on a sorted array of length {a}."),
    ("format", "List {a} distinct prime numbers in increasing order."),
    ("format", "Convert {a}/{b} to a decimal with three significant digits."),
    ("format", "Express {a} percent as a reduced fraction."),
    ("long_form", "Explain step by step why the derivative of x^{a} is {a}x^{a_minus_1}."),
    ("long_form", "Derive the quadratic formula from ax^2 + bx + c = 0, step by step."),
    ("instruction", "Summarise in {a} numbered steps how to verify a numerical answer."),
    ("instruction", "Give a {a}-step procedure to sanity-check a unit conversion."),
]


def build(n: int = N_PROBES, seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []
    for i in range(n):
        family, template = TEMPLATES[i % len(TEMPLATES)]
        a = rng.randint(2, 40)
        b = rng.randint(2, 20)
        c = rng.randint(2, 12)
        prompt = template.format(a=a, b=b, c=c, a_minus_1=max(1, a - 1))
        rows.append({
            "id": f"probe-{i + 1:04d}",
            "prompt": prompt,
            "source": f"wuding-smc/{family}",
            "family": family,
            "seed": seed,
        })
    return rows


def main() -> None:
    target = Path(__file__).resolve().parent.parent / "configs" / "distortion_probe.jsonl"
    rows = build()
    target.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                      encoding="utf-8")
    print(f"wrote {len(rows)} probes -> {target}")


if __name__ == "__main__":
    main()