"""Word lists for made-up businesses, places and goods.

Names are random combinations of ordinary words. They are not meant to refer to
any real company, shop or place; any resemblance is coincidental.
"""

from __future__ import annotations

import random

FIRST = [
    "Amberline",
    "Basalt",
    "Bramblewood",
    "Cinderpath",
    "Copperleaf",
    "Driftmark",
    "Emberfield",
    "Fernhollow",
    "Foxglove",
    "Glimmerstone",
    "Granite Lane",
    "Harborlight",
    "Juniper Row",
    "Kestrelton",
    "Lanternwick",
    "Larkspur",
    "Marigold Hill",
    "Mossbank",
    "Nettlecombe",
    "Oakhaven",
    "Pebblebrook",
    "Quillfeather",
    "Rowanmere",
    "Saffronway",
    "Silverfen",
    "Thistledown",
    "Tidewater Bay",
    "Umberglen",
    "Willowcrest",
    "Wrenfield",
]
SECOND = [
    "Fabrication",
    "Supply",
    "Logistics",
    "Instruments",
    "Textiles",
    "Analytics",
    "Packaging",
    "Studio",
    "Provisions",
    "Systems",
    "Hardware",
    "Print Works",
]
SUFFIX = ["Ltd", "LLC", "Inc.", "Co.", "GmbH", "Ltd."]

SHOP_FIRST = ["The Quiet", "Little", "Corner", "Old Mill", "Bluebell", "Saltmarsh", "Hearth"]
SHOP_SECOND = ["Cafe", "Grocer", "Bakery", "Market", "Deli", "Noodle Bar", "Pantry"]

STREETS = ["Alder", "Birch", "Cedar", "Elm", "Hawthorn", "Linden", "Maple", "Rowan", "Sorrel"]
STREET_KINDS = ["Street", "Avenue", "Road", "Lane", "Way"]
TOWNS = ["Port Alder", "Millhaven", "Cedar Bluff", "Fenwick Cross", "Lower Brindle", "Saltby"]

GOODS = [
    ("Steel mounting bracket, 40mm", 4, 30),
    ("Cable assembly, 2m shielded", 6, 45),
    ("Corrugated shipping box, large", 1, 4),
    ("Label roll, 500 count", 8, 25),
    ("Calibration service, per unit", 60, 180),
    ("Consulting hours", 90, 220),
    ("Hex bolt M8, box of 100", 9, 22),
    ("Safety gloves, pair", 3, 12),
    ("Printed brochure, A4 tri-fold", 1, 3),
    ("Sensor module rev C", 25, 95),
    ("Pallet wrap, 18in roll", 15, 40),
    ("Annual maintenance plan", 300, 1200),
    ("On-site installation", 150, 600),
    ("Replacement filter cartridge", 12, 48),
    ("Cotton canvas, per metre", 6, 18),
    ("Design revision round", 120, 400),
]
FOOD = [
    ("Oat latte", 3.5, 5.5),
    ("Croissant", 2.5, 4.0),
    ("Sourdough loaf", 4.0, 7.0),
    ("Bananas 1kg", 1.2, 2.5),
    ("Free-range eggs x12", 3.0, 5.5),
    ("Tomato soup", 4.5, 7.5),
    ("Green tea", 2.0, 3.5),
    ("Pesto pasta", 8.0, 13.0),
    ("Sparkling water", 1.5, 3.0),
    ("Cheddar 250g", 3.5, 6.0),
    ("Ramen bowl", 11.0, 16.0),
    ("Lemon tart", 3.5, 6.0),
]


def company(rng: random.Random) -> str:
    return f"{rng.choice(FIRST)} {rng.choice(SECOND)} {rng.choice(SUFFIX)}"


def shop(rng: random.Random) -> str:
    return f"{rng.choice(SHOP_FIRST)} {rng.choice(SHOP_SECOND)}"


def address(rng: random.Random) -> list[str]:
    return [
        f"{rng.randint(2, 980)} {rng.choice(STREETS)} {rng.choice(STREET_KINDS)}",
        f"{rng.choice(TOWNS)} {rng.randint(10, 99)}{rng.randint(100, 999)}",
    ]
