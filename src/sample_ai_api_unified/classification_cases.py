"""Bundled classification cases for the Classification screen.

Each case is one question asked of a small batch of inputs: text, data rows,
or pictures. A classifier reads text only (no engine in library 4.10 reports
``supports_images``), so a picture is first described by the completions
engine, and the classifier answers from that description. A picture case's
``describe`` prompt asks for plain observations and no verdict, so the
answer comes from the classifier.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from . import paths

Kind = Literal["choice", "predicate", "score"]

KIND_LABELS: dict[str, str] = {
    "choice": "pick one",
    "predicate": "yes / no",
    "score": "scale",
}


@dataclass(frozen=True)
class Option:
    """A choice question's option, or a score question's level."""

    value: str
    description: str = ""


@dataclass(frozen=True)
class Item:
    """One input to classify: text, or a picture under assets/."""

    label: str
    text: str = ""
    image: str = ""

    @property
    def image_path(self) -> Path | None:
        return paths.ASSETS_DIR / self.image if self.image else None


@dataclass(frozen=True)
class Case:
    key: str
    title: str
    kind: Kind
    question: str
    items: tuple[Item, ...]
    # Choice options, or score levels lowest first. Empty for predicates.
    options: tuple[Option, ...] = ()
    # For picture cases: what the describing model should report.
    describe: str = ""
    blurb: str = ""

    @property
    def has_images(self) -> bool:
        return any(item.image for item in self.items)

    @property
    def menu_label(self) -> str:
        suffix = " (pictures)" if self.has_images else ""
        return f"{KIND_LABELS[self.kind]} · {self.title}{suffix}"


CASES: tuple[Case, ...] = (
    Case(
        key="decade",
        title="Which decade said it?",
        kind="choice",
        question="Which decade's slang is this line written in?",
        options=(
            Option("1920s", "Jazz Age and Prohibition slang."),
            Option("1960s", "Counterculture and hippie slang."),
            Option("1980s", "Valley-girl and mall slang."),
            Option("2000s", "Flip phones, burned CDs, early social networks."),
            Option("2020s", "Gen Z internet slang."),
        ),
        items=(
            Item(
                "speakeasy",
                "That flapper's the bee's knees. Meet me at the speakeasy, and don't be a wet blanket.",
            ),
            Item(
                "love-in", "Far out, man. Let's split this pad and catch the love-in at the park."
            ),
            Item("the mall", "Gag me with a spoon, the mall was totally grody. Like, whatever."),
            Item(
                "ringtone",
                "Burn me a CD with that ringtone on it, then text me on your Razr. I'm so over the MySpace drama.",
            ),
            Item(
                "mixed up",
                "Groovy, daddy-o, that's so fetch. Talk to the hand, it's giving retro.",
            ),
            Item(
                "main character",
                "No cap, that fit is giving main character energy. It's lowkey bussin.",
            ),
        ),
        blurb="Slang as a fingerprint: five eras, and one line that mixes them.",
    ),
    Case(
        key="statement",
        title="Where did the money go?",
        kind="choice",
        question="Which budget category does this bank statement line belong to?",
        options=(
            Option("groceries", "Supermarkets and food shopping."),
            Option("dining", "Restaurants, cafes, takeout."),
            Option("transport", "Transit, rideshare, fuel, parking."),
            Option("subscriptions", "Recurring digital services."),
            Option("travel", "Flights, hotels, car rental."),
            Option("income", "Money coming in."),
            Option("transfer", "Money sent to a person or between accounts."),
        ),
        items=(
            Item("Trader Joe's", "2026-11-02, TRADER JOE'S #552 OAKLAND CA, -84.17"),
            Item("Blue Bottle", "2026-11-03, SQ *BLUE BOTTLE COFFEE, -6.50"),
            Item("Clipper", "2026-11-04, BART CLIPPER RELOAD, -40.00"),
            Item("payroll", "2026-11-05, ACME CORP PAYROLL DIRECT DEP, +3812.44"),
            Item("Spotify", "2026-11-07, SPOTIFY P1A2B3 STOCKHOLM SE, -11.99"),
            Item("United", "2026-11-09, UNITED 0162345 HOUSTON TX, -412.30"),
            Item("Zelle", "2026-11-10, ZELLE TO J RIVERA, -60.00"),
        ),
        blurb="Raw statement rows, merchant codes and all, sorted into a budget.",
    ),
    Case(
        key="sarcasm",
        title="Is it sarcastic?",
        kind="predicate",
        question="Is the reviewer being sarcastic?",
        items=(
            Item(
                "Monday update",
                "Oh great, another update that moved every button. Exactly what my Monday needed.",
            ),
            Item("battery", "Battery lasts two full days. I keep forgetting where the charger is."),
            Item(
                "waterproof",
                "Love how the 'waterproof' case filled up like an aquarium on its first swim.",
            ),
            Item(
                "five stars",
                "Five stars. Arrived early, fits perfectly, and my dog has stopped stealing it.",
            ),
            Item(
                "support", "Wow, it only took support three weeks to tell me to restart it. Genius."
            ),
        ),
        blurb="Praise and sarcasm use the same words. The probability shows how sure the model is.",
    ),
    Case(
        key="pager",
        title="Page someone at 3 a.m.?",
        kind="predicate",
        question="Should this log line wake the on-call engineer at 3 a.m.?",
        items=(
            Item(
                "payments",
                "ERROR payments-api: 37% of card charges failing (5xx from processor) for 6 min",
            ),
            Item("disk", "WARN build-cache-02: disk 71% full, growing 0.4%/day"),
            Item("deploy", "INFO deploy: checkout-web v2026.12.08 rolled out to 100%"),
            Item(
                "certificate",
                "ERROR auth: TLS certificate for login.example.com expires in 46 hours",
            ),
            Item(
                "database",
                "CRIT db-primary: primary unreachable for 90s, automatic failover not started",
            ),
        ),
        blurb="Severity labels lie. Which lines are worth waking someone up for?",
    ),
    Case(
        key="cat",
        title="Would a cat knock it off the table?",
        kind="predicate",
        question="Would a typical house cat knock this object off the table?",
        items=(
            Item(
                "glass of water",
                "A full glass of water at the very edge of the table, next to your laptop.",
            ),
            Item("anvil", "A 20 kg cast-iron anvil in the middle of the table."),
            Item(
                "rolling pen",
                "A single pen, rolling slowly, while you look the cat in the eye and say 'don't'.",
            ),
            Item("cucumber", "A bowl of cucumber slices."),
            Item("car keys", "Your car keys, five minutes before you need to leave."),
        ),
        blurb="No right answers, just probabilities.",
    ),
    Case(
        key="spice",
        title="How spicy does it sound?",
        kind="score",
        question="How spicy will this dish be?",
        options=(
            Option("mild", "No noticeable heat."),
            Option("medium", "Warm, comfortable heat."),
            Option("hot", "Strong heat most people notice."),
            Option("volcanic", "Extreme heat; a challenge dish."),
        ),
        items=(
            Item(
                "egg noodles", "Buttered egg noodles with parmesan and a whisper of black pepper."
            ),
            Item(
                "tikka masala",
                "Chicken tikka masala, house style, with a gentle Kashmiri chili warmth.",
            ),
            Item("dan dan", "Sichuan dan dan noodles: chili oil, mala peppercorns, numbing heat."),
            Item("phaal", "Phaal curry with ghost pepper and scotch bonnet. Waiver required."),
        ),
        blurb="Menu copy placed on a four-step heat scale.",
    ),
    Case(
        key="pump",
        title="How healthy is pump P-7?",
        kind="score",
        question=(
            "Pump P-7 normally runs at 1450-1500 rpm, with vibration under 2.8 mm/s and "
            "bearing temperature under 70 C. How healthy is it, given this reading?"
        ),
        options=(
            Option("healthy", "Every reading in range."),
            Option("watch", "One reading drifting out of range."),
            Option("service soon", "Several readings out of range."),
            Option("stop now", "Readings suggest imminent failure."),
        ),
        items=(
            Item("08:00", '{"rpm": 1478, "vibration_mm_s": 1.9, "bearing_temp_c": 58}'),
            Item("12:00", '{"rpm": 1466, "vibration_mm_s": 3.4, "bearing_temp_c": 66}'),
            Item("16:00", '{"rpm": 1391, "vibration_mm_s": 6.2, "bearing_temp_c": 81}'),
            Item(
                "20:00",
                '{"rpm": 1102, "vibration_mm_s": 11.8, "bearing_temp_c": 104, "note": "grinding noise"}',
            ),
        ),
        blurb="Sensor JSON against a stated normal range, read as a maintenance call.",
    ),
    Case(
        key="chart",
        title="Read the chart",
        kind="choice",
        question="Which pattern do these quarterly bar heights show?",
        options=(
            Option("rising", "Bars mostly grow from left to right."),
            Option("falling", "Bars mostly shrink from left to right."),
            Option("flat", "Bars stay about the same height."),
            Option("volatile", "Bars swing up and down with no steady direction."),
        ),
        items=(
            Item("chart A", image="classify/chart_rising.png"),
            Item("chart B", image="classify/chart_falling.png"),
            Item("chart C", image="classify/chart_flat.png"),
            Item("chart D", image="classify/chart_volatile.png"),
        ),
        describe=(
            "List each bar's height from left to right as a rough percentage of the "
            "chart's height, with its label. Report the numbers only; do not describe a "
            "trend or pattern."
        ),
        blurb="The describer reads off bar heights; the classifier names the pattern.",
    ),
    Case(
        key="traffic",
        title="What does the signal say?",
        kind="choice",
        question="What should a driver approaching this traffic signal do?",
        options=(
            Option("stop", "The red lamp is lit."),
            Option("prepare to stop", "The amber lamp is lit."),
            Option("go", "The green lamp is lit."),
            Option("treat as all-way stop", "No lamp is lit; the signal is out."),
        ),
        items=(
            Item("signal 1", image="classify/light_red.png"),
            Item("signal 2", image="classify/light_amber.png"),
            Item("signal 3", image="classify/light_green.png"),
            Item("signal 4", image="classify/light_dark.png"),
        ),
        describe=(
            "Describe this traffic signal: for each lamp from top to bottom, say whether "
            "it is lit and what color it is. Do not say what a driver should do."
        ),
        blurb="Includes a signal that is out, which has its own rule.",
    ),
    Case(
        key="fuel",
        title="How much fuel is left?",
        kind="score",
        question="How full is the fuel tank?",
        options=(
            Option("empty", "Needle at or near E."),
            Option("quarter", "About a quarter tank."),
            Option("half", "About half a tank."),
            Option("three quarters", "About three quarters of a tank."),
            Option("full", "Needle at or near F."),
        ),
        items=(
            Item("gauge 1", image="classify/gauge_low.png"),
            Item("gauge 2", image="classify/gauge_half.png"),
            Item("gauge 3", image="classify/gauge_full.png"),
        ),
        describe=(
            "Describe where the needle of this gauge points, relative to the E and F marks "
            "and the tick marks between them. Report the position only."
        ),
        blurb="A needle position on a five-step scale.",
    ),
    Case(
        key="postcard",
        title="Postcard-worthy?",
        kind="predicate",
        question="Would this picture work as a scenic travel postcard?",
        items=(
            Item("sunset", image="sunset_mountains.png"),
            Item("shapes", image="red_circle_blue_square.png"),
            Item("night shapes", image="green_triangle_yellow_star.png"),
        ),
        describe="Describe what this picture shows: the scene, the colors, and the mood.",
        blurb="A judgment call on the app's three original sample pictures.",
    ),
)

CASES_BY_KEY: dict[str, Case] = {case.key: case for case in CASES}


def own_text_item(text: str) -> Item:
    """The item for text the user typed."""
    return Item("your text", text=text.strip())
