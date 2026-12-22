"""A pretend W-7 case tracker in SQLite. Every person and date in it is invented.

What it is: one table with a case number, an invented name, a status and a
date, and a lookup that never pastes the caller's words into the SQL.

Why it exists in a voice agent: the agent only knows what the firm wrote down.
It can't ask the IRS, and it must say so.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from p05_seqprob import DEFAULT_SEED

FIRST = ("Lucía", "Mateo", "Elena", "Tomás", "Irene", "Bruno", "Clara", "Hugo", "Noa", "Iker")
LAST = ("Ejemplo", "Muestra", "Ficticio", "Prueba", "Inventado")       # "Example", "Sample", "Fictional" ...
STATUSES = {
    "documents": "we are waiting for your documents, since {date}",
    "sent": "sent to the IRS on {date}, no letter yet",
    "letter": "the IRS asked for more papers on {date}, please call the office",
    "assigned": "the number arrived on {date}, please call the office",
}
STATUS_ES = {
    "documents": "esperamos sus documentos desde el {date}",
    "sent": "enviado al IRS el {date}, todavía sin carta",
    "letter": "el IRS pidió más papeles el {date}, llame a la oficina",
    "assigned": "el número llegó el {date}, llame a la oficina",
}
FIRST_DAY = date(2026, 1, 5)
DAYS = 90


@dataclass(frozen=True)
class Case:
    number: str
    name: str
    status: str
    since: str

    def sentence(self, language: str = "en") -> str:
        """What the agent says. It never says the name aloud."""
        day = date.fromisoformat(self.since)
        text = (STATUSES if language == "en" else STATUS_ES)[self.status]
        return text.format(date=f"{day.day} {day:%b}" if language == "en" else f"{day.day}/{day.month}")


# [S16] build the pretend records
def build(numbers: list[str], seed: int = DEFAULT_SEED) -> sqlite3.Connection:
    db, rng = sqlite3.connect(":memory:"), np.random.default_rng(seed)
    db.execute("CREATE TABLE cases (number TEXT PRIMARY KEY, name TEXT, status TEXT, since TEXT)")
    for number in numbers:
        since = FIRST_DAY + timedelta(days=int(rng.integers(DAYS)))
        name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        db.execute("INSERT INTO cases VALUES (?, ?, ?, ?)",
                   (number, name, str(rng.choice(list(STATUSES))), since.isoformat()))
    return db


def look_up(db: sqlite3.Connection, number: str) -> Case | None:
    row = db.execute("SELECT number, name, status, since FROM cases WHERE number = ?", (number,)).fetchone()
    return Case(*row) if row else None


def all_cases(db: sqlite3.Connection) -> list[Case]:
    return [Case(*row) for row in db.execute("SELECT number, name, status, since FROM cases ORDER BY number")]


# [S22] the trap: "helpfully" pick the most similar case on file
def nearest(db: sqlite3.Connection, number: str) -> Case:
    def differences(case: Case) -> int:
        return sum(a != b for a, b in zip(case.number, number)) + abs(len(case.number) - len(number))
    return min(all_cases(db), key=differences)
