"""A made-up Rallye Monte-Carlo 2027 in the format of the WRC API, for the rehearsal tests.

Only the ids of the event, rally, itinerary and season are the real ones (docs/data_pipeline.md,
"The 2027 season"). Drivers, teams, times and the course of the rally are invented. Nothing is
random and nothing is read from disk.

`MonteCarlo2027.responses(now)` gives every endpoint as the API would show it at `now`, keyed by
the cache path (`relative_path`). The options move the publication moments, rename classes and
correct times later. `RallyTransport` serves those answers through the real client and takes the
`overrides` of `FixtureTransport` on top (an error status, a time-out, another body).

The script of the rally (`STAGE_DUE`, a stage takes `STAGE_DURATION`):

- SS6 is cancelled, SS8 is interrupted (only cars 1 and 2 drove it, the others get a notional time).
- Car 4 retires on SS5 for good. Car 3 stops on SS7 and rejoins at SS9; only then it gets its
  penalty times for SS7 and SS8.
- Car 11 is on the entry list but does not start. Cars 1-6 are WRC27 cars, 7-11 kit cars,
  12-14 Rally2 cars.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
from conftest import FakeClock, FixtureTransport, ScriptedReply
from event_builder import EventBuilder, frame

from wrc_predictor.data import store
from wrc_predictor.data.cache import RawCache
from wrc_predictor.data.client import WrcClient

SEASON = 2027
SEASON_ID = 50
EVENT_ID = 698
RALLY_ID = 781
ITINERARY_ID = 1501


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


BASE = f"events/{EVENT_ID}"
ENTRIES_PATH = f"{BASE}/rallies/{RALLY_ID}/entries.json"
RESULTS_PATH = f"{BASE}/rallies/{RALLY_ID}/results.json"
ITINERARY_PATH = f"{BASE}/itineraries/{ITINERARY_ID}.json"
SHAKEDOWN_PATH = f"{BASE}/shakedowntimes__shakedownNumber-1.json"


def stage_id(number: int) -> int:
    return 7000 + number


def stage_path(number: int, name: str) -> str:
    """The cache path of `stagetimes`, `results` or `splittimes` of one stage."""
    return f"{BASE}/stages/{stage_id(number)}/{name}__rallyId-{RALLY_ID}.json"


# --- The field -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Car:
    number: int  # also the pace: car 1 is the fastest
    first_name: str
    last_name: str
    manufacturer: str
    team: str
    kind: str  # "wrc27", "kit" or "rally2"

    @property
    def entry_id(self) -> int:
        return 50_000 + self.number

    @property
    def person_id(self) -> int:
        return 30_000 + self.number

    @property
    def history_person_id(self) -> int:
        """The id of the same driver in the stored 2026 season (the API renumbers people)."""
        return 20_000 + self.number

    @property
    def name(self) -> str:
        return f"{self.first_name} {self.last_name}"


TOYOTA_1 = ("Toyota", "Toyota Invented Team")
TOYOTA_2 = ("Toyota", "Toyota Invented Team 2")
NEWCOMER = ("Novacar", "Novacar Invented Works")
KIT = ("Kitmaker", "Invented Privateers")
SUPPORT = ("Kitmaker", "Invented Support Team")

CARS = (
    Car(1, "Aline", "EXAMPLE", *TOYOTA_1, "wrc27"),
    Car(2, "Bruno", "FICTIVE", *TOYOTA_1, "wrc27"),
    Car(3, "Cleo", "SAMPLE", *TOYOTA_2, "wrc27"),
    Car(4, "Dario", "MOCKMAN", *TOYOTA_2, "wrc27"),
    Car(5, "Elke", "PLACEHOLDER", *NEWCOMER, "wrc27"),
    Car(6, "Finn", "DUMMY", *NEWCOMER, "wrc27"),
    Car(7, "Gaia", "NOBODY", *KIT, "kit"),
    Car(8, "Hugo", "INVENTED", *KIT, "kit"),
    Car(9, "Ines", "MADEUP", *KIT, "kit"),
    Car(10, "Jonas", "PRETEND", *KIT, "kit"),
    Car(11, "Kaja", "SPECIMEN", *KIT, "kit"),
    Car(12, "Lars", "SECONDCLASS", *SUPPORT, "rally2"),
    Car(13, "Mona", "SUPPORTING", *SUPPORT, "rally2"),
    Car(14, "Nils", "BACKGROUND", *SUPPORT, "rally2"),
)
NON_STARTER = 11
RETIRED_CAR, RETIRED_ON = 4, 5
REJOINING_CAR, STOPPED_ON, REJOINS_ON = 3, 7, 9
CANCELLED_STAGE = 6
INTERRUPTED_STAGE = 8
RC1_NUMBERS = tuple(car.number for car in CARS if car.kind != "rally2")
STARTERS = tuple(number for number in RC1_NUMBERS if number != NON_STARTER)

# --- The plan ------------------------------------------------------------------------------------

# Stage number -> (leg, first car due in UTC).
STAGE_DUE: Mapping[int, tuple[int, datetime]] = {
    1: (1, utc(2027, 1, 21, 19)),
    2: (1, utc(2027, 1, 21, 21)),
    3: (2, utc(2027, 1, 22, 8)),
    4: (2, utc(2027, 1, 22, 9, 30)),
    5: (2, utc(2027, 1, 22, 11)),
    6: (2, utc(2027, 1, 22, 13, 30)),
    7: (2, utc(2027, 1, 22, 15)),
    8: (2, utc(2027, 1, 22, 16, 30)),
    9: (3, utc(2027, 1, 23, 8)),
    10: (3, utc(2027, 1, 23, 9, 30)),
    11: (3, utc(2027, 1, 23, 11)),
    12: (3, utc(2027, 1, 23, 14)),
    13: (3, utc(2027, 1, 23, 15, 30)),
    14: (4, utc(2027, 1, 24, 7)),
    15: (4, utc(2027, 1, 24, 9)),
    16: (4, utc(2027, 1, 24, 11)),
}
STAGE_DURATION = timedelta(hours=1)
STAGES = tuple(STAGE_DUE)
TIMED_STAGES = tuple(number for number in STAGES if number != CANCELLED_STAGE)
# While a stage is running, only these cars have finished it.
EARLY_FINISHERS = (1, 2, 3, 4, 5)


def stage_distance(number: int) -> float:
    return 10.0 + number % 3 * 5.0


def running_at(number: int) -> datetime:
    """A moment at which the stage is running (only the first cars have a time)."""
    return STAGE_DUE[number][1] + STAGE_DURATION / 2


def done_at(number: int) -> datetime:
    """A moment shortly after the stage is over."""
    return STAGE_DUE[number][1] + STAGE_DURATION + timedelta(minutes=5)


@dataclass(frozen=True)
class Correction:
    """From `since` on, the time of one car on one stage is `delta_ms` slower."""

    stage: int
    car: int
    delta_ms: int
    since: datetime


@dataclass(frozen=True)
class MonteCarlo2027:
    """What the API shows of the rally at any moment. `None` means: never published."""

    entry_list_at: datetime | None = utc(2027, 1, 8, 12)  # also the itinerary
    start_list_at: datetime | None = utc(2027, 1, 20, 10)  # of the first leg
    shakedown_at: datetime | None = utc(2027, 1, 20, 8)
    wrc27_classes: tuple[str, str] = ("Rally1", "RC1")  # (group name, class name)
    kit_classes: tuple[str, str] = ("Rally1", "RC1")
    corrections: tuple[Correction, ...] = ()
    _cache: dict[datetime, dict[str, object]] = field(
        default_factory=dict, compare=False, repr=False
    )

    def responses(self, now: datetime) -> Mapping[str, object]:
        """Every endpoint as JSON data at `now`, keyed by its cache path."""
        if now not in self._cache:
            self._cache[now] = self._build(now)
        return self._cache[now]

    # --- One stage -------------------------------------------------------------------------------

    def _status(self, number: int, now: datetime) -> str:
        due = STAGE_DUE[number][1]
        if now < due:
            return "ToRun"
        if number == CANCELLED_STAGE:
            return "Cancelled"
        if now < due + STAGE_DURATION:
            return "Running"
        return "Interrupted" if number == INTERRUPTED_STAGE else "Completed"

    @staticmethod
    def _pace(number: int, car: int) -> int:
        """The invented stage time: by distance and car number, cars 1 and 2 take turns."""
        rank = car * 2
        if car in (1, 2) and number % 2 == 0:
            rank = (3 - car) * 2
        if car == 12:
            rank = 17  # a Rally2 car between the RC1 cars
        return int(stage_distance(number)) * 40_000 + rank * 1_000

    def _times(self, number: int, now: datetime) -> list[tuple[int, int | None, str, str]]:
        """`(car, elapsed_ms, status, source)` per stage-time row."""
        status = self._status(number, now)
        if status == "ToRun":
            return []
        rows = []
        for car in (car.number for car in CARS):
            if car == NON_STARTER:
                continue
            if car == RETIRED_CAR and number >= RETIRED_ON:
                if number == RETIRED_ON:
                    rows.append((car, None, "DNF", "Default"))
                continue
            if car == REJOINING_CAR and STOPPED_ON <= number < REJOINS_ON:
                if now >= STAGE_DUE[REJOINS_ON][1]:  # the penalty time, written afterwards
                    fastest = self._pace(number, 1 if number % 2 else 2)
                    rows.append((car, fastest + 600_000, "Completed", "Rally2"))
                elif number == STOPPED_ON:
                    rows.append((car, None, "DNF", "Default"))
                continue
            if status == "Cancelled" or (status == "Running" and car not in EARLY_FINISHERS):
                rows.append((car, None, "ToRun", "Default"))
                continue
            elapsed = self._pace(number, car) + sum(
                c.delta_ms
                for c in self.corrections
                if (c.stage, c.car) == (number, car) and now >= c.since
            )
            notional = status == "Interrupted" and car > 4
            rows.append((car, elapsed, "Completed", "Notional" if notional else "Default"))
        return rows

    def _classification(self, number: int, now: datetime) -> list[dict[str, object]]:
        """The overall classification after a stage: every car with a time on it."""
        if number == CANCELLED_STAGE and self._status(number, now) == "Cancelled":
            number -= 1  # nothing was driven, the order stands
        totals: dict[int, int] = {}
        for stage in STAGES[: STAGES.index(number) + 1]:
            for car, elapsed, *_ in self._times(stage, now):
                if elapsed is not None:
                    totals[car] = totals.get(car, 0) + elapsed
        on_stage = {car for car, elapsed, *_ in self._times(number, now) if elapsed is not None}
        ordered = sorted((totals[car], car) for car in on_stage)
        return [
            {
                "entryId": CARS[car - 1].entry_id,
                "position": position,
                "stageTimeMs": total,
                "penaltyTimeMs": 0,
                "totalTimeMs": total,
                "diffFirstMs": total - ordered[0][0],
                "diffPrevMs": total - ordered[max(position - 2, 0)][0],
            }
            for position, (total, car) in enumerate(ordered, start=1)
        ]

    # --- All endpoints ---------------------------------------------------------------------------

    def _entry_status(self, car: int, now: datetime) -> str:
        first_due = STAGE_DUE[1][1]
        if car == NON_STARTER and now >= first_due:
            return "NonStarter"
        if car == RETIRED_CAR and now >= STAGE_DUE[RETIRED_ON][1]:
            return "Retired"
        if car == REJOINING_CAR and now >= STAGE_DUE[STOPPED_ON][1]:
            return "Rejoined" if now >= STAGE_DUE[REJOINS_ON][1] else "Retired"
        return "Entry"

    def _classes(self, car: Car) -> tuple[str, str]:
        return {"wrc27": self.wrc27_classes, "kit": self.kit_classes, "rally2": ("Rally2", "RC2")}[
            car.kind
        ]

    def _entry(self, car: Car, now: datetime) -> dict[str, object]:
        def person(person_id: int, first: str, last: str) -> dict[str, object]:
            return {
                "personId": person_id,
                "firstName": first,
                "lastName": last,
                "code": last[:3],
                "country": {"name": "Monaco", "iso3": "MCO"},
            }

        group, event_class = self._classes(car)
        teams = sorted({other.team for other in CARS})
        manufacturers = sorted({other.manufacturer for other in CARS})
        entrant_id = 600 + teams.index(car.team)
        manufacturer_id = 800 + manufacturers.index(car.manufacturer)
        return {
            "entryId": car.entry_id,
            "eventId": EVENT_ID,
            "driverId": car.person_id,
            "codriverId": car.person_id + 500,
            "driver": person(car.person_id, car.first_name, car.last_name),
            "codriver": person(car.person_id + 500, "Co", f"{car.last_name}-CO"),
            "manufacturerId": manufacturer_id,
            "manufacturer": {"manufacturerId": manufacturer_id, "name": car.manufacturer},
            "entrantId": entrant_id,
            "entrant": {"entrantId": entrant_id, "name": car.team},
            "identifier": str(car.number),
            "vehicleModel": f"{car.manufacturer} Invented",
            "entryListOrder": car.number,
            "priority": "P1" if car.kind != "rally2" else "P2",
            "eligibility": "M" if car.kind != "rally2" else "WRC2",
            "status": self._entry_status(car.number, now),
            "group": {"groupId": 900 + len(group), "name": group},
            "eventClasses": [{"eventClassId": 950 + len(event_class), "name": event_class}],
        }

    def _start_list_times(self) -> dict[int, datetime | None]:
        """When the start list of each leg appears: the later legs the evening before."""
        later = {leg: utc(2027, 1, 19 + leg, 20) for leg in (2, 3, 4)}
        return {1: self.start_list_at, **later}

    def _itinerary(self, now: datetime, published: Mapping[int, bool]) -> dict[str, object]:
        legs = []
        for leg in (1, 2, 3, 4):
            numbers = [number for number in STAGES if STAGE_DUE[number][0] == leg]
            stages = [
                {
                    "stageId": stage_id(number),
                    "number": number,
                    "code": f"SS{number}",
                    "name": f"Invented Stage {number}",
                    "distance": stage_distance(number),
                    "status": self._status(number, now),
                    "stageType": "PowerStage" if number == STAGES[-1] else "SpecialStage",
                }
                for number in numbers
            ]
            controls = [
                {
                    "controlId": 100 + number,
                    "stageId": stage_id(number),
                    "type": "StageStart",
                    "firstCarDueDateTime": f"{STAGE_DUE[number][1]:%Y-%m-%dT%H:%M:%S}",
                }
                for number in numbers
            ]
            legs.append(
                {
                    "itineraryLegId": 400 + leg,
                    "startListId": 2000 + leg if published[leg] else None,
                    "legDate": f"2027-01-{20 + leg}",
                    "order": leg,
                    "itinerarySections": [
                        {
                            "itinerarySectionId": 500 + leg,
                            "order": 1,
                            "stages": stages,
                            "controls": controls,
                        }
                    ],
                }
            )
        return {"itineraryId": ITINERARY_ID, "eventId": EVENT_ID, "itineraryLegs": legs}

    def _build(self, now: datetime) -> dict[str, object]:
        entered = self.entry_list_at is not None and now >= self.entry_list_at
        published = {
            leg: entered and at is not None and now >= at
            for leg, at in self._start_list_times().items()
        }
        shaken = entered and self.shakedown_at is not None and now >= self.shakedown_at
        event = {
            "eventId": EVENT_ID,
            "name": "Rallye Monte-Carlo",
            "slug": "2027-wrc-monte-carlo",
            "location": "Invented",
            "country": {"name": "Monaco", "iso2": "MC", "iso3": "MCO"},
            "startDate": "2027-01-21",
            "finishDate": "2027-01-24",
            "surfaces": "",
        }
        next_round = {
            "eventId": 699,
            "name": "Rally Sweden",
            "country": {"name": "Sweden", "iso3": "SWE"},
            "startDate": "2027-02-11",
            "finishDate": "2027-02-14",
            "surfaces": "",
        }
        finished = now >= STAGE_DUE[STAGES[-1]][1] + STAGE_DURATION
        responses: dict[str, object] = {
            "seasons.json": [
                {"seasonId": SEASON_ID, "name": "World Rally Championship", "year": SEASON}
            ],
            f"season-detail__seasonId-{SEASON_ID}.json": {
                "seasonId": SEASON_ID,
                "name": "World Rally Championship",
                "year": SEASON,
                "seasonRounds": [
                    {
                        "seasonId": SEASON_ID,
                        "eventId": item["eventId"],
                        "order": order,
                        "event": item,
                    }
                    for order, item in enumerate((event, next_round), start=1)
                ],
            },
            f"{BASE}.json": {
                **event,
                "shakedownCount": 1,
                "rallies": [
                    {
                        "rallyId": RALLY_ID,
                        "eventId": EVENT_ID,
                        "itineraryId": ITINERARY_ID,
                        "isMain": True,
                    }
                ],
            },
            ENTRIES_PATH: [self._entry(car, now) for car in CARS] if entered else [],
            ITINERARY_PATH: self._itinerary(now, published)
            if entered
            else {"itineraryId": ITINERARY_ID, "eventId": EVENT_ID, "itineraryLegs": []},
            f"{BASE}/stages.json": [
                {
                    "stageId": stage_id(number),
                    "number": number,
                    "splitPoints": [{"splitPointId": 8000 + number, "number": 1, "distance": 4.0}],
                }
                for number in STAGES
            ],
            RESULTS_PATH: self._classification(STAGES[-1], now) if finished else [],
            SHAKEDOWN_PATH: [
                {
                    "shakedownTimeId": 100 * car.number + run,
                    "entryId": car.entry_id,
                    "runNumber": run,
                    "shakedownNumber": 1,
                    "runDurationMs": 120_000 + 500 * car.number - 100 * run,
                }
                for car in CARS
                if car.number != NON_STARTER
                for run in (1, 2)
            ]
            if shaken
            else [],
        }
        for leg, visible in published.items():
            if visible:
                responses[f"{BASE}/startLists/{2000 + leg}.json"] = {
                    "startListId": 2000 + leg,
                    "publishedStatus": "Published",
                    "startListItems": [
                        {
                            "startListItemId": 100 * leg + car.number,
                            "entryId": car.entry_id,
                            "order": order,
                        }
                        for order, car in enumerate(
                            (car for car in CARS if car.number != NON_STARTER), start=1
                        )
                    ],
                }
        for number in STAGES:
            times = self._times(number, now)
            responses[stage_path(number, "stagetimes")] = [
                {
                    "stageTimeId": 100 * number + car,
                    "stageId": stage_id(number),
                    "entryId": CARS[car - 1].entry_id,
                    "elapsedDurationMs": elapsed,
                    "status": status,
                    "source": source,
                }
                for car, elapsed, status, source in times
            ]
            responses[stage_path(number, "results")] = self._classification(number, now)
            responses[stage_path(number, "splittimes")] = [
                {
                    "splitPointId": 8000 + number,
                    "entryId": CARS[car - 1].entry_id,
                    "elapsedDurationMs": elapsed // 3,
                    "startDateTime": f"{STAGE_DUE[number][1]:%Y-%m-%dT%H:%M:%S}",
                }
                for car, elapsed, *_ in times
                if elapsed is not None
            ]
        return responses


# --- Serving it ----------------------------------------------------------------------------------


class RallyTransport(FixtureTransport):
    """The rally as the API, at the moment `now` (set it before every run).

    `overrides` works as in `FixtureTransport` and wins over the rally; assign or delete entries
    of `overrides` between runs to start or end a fault.
    """

    def __init__(
        self,
        rally: MonteCarlo2027,
        now: datetime,
        overrides: Mapping[str, ScriptedReply | list[ScriptedReply]] | None = None,
    ) -> None:
        super().__init__(Path(), overrides)
        self.rally = rally
        self.now = now

    @property
    def overrides(self) -> dict[str, ScriptedReply | list[ScriptedReply]]:
        return self._overrides

    def _handle(self, request: httpx.Request) -> httpx.Response:
        relative = self._relative(request)
        self.requests.append(relative or request.url.path)
        if relative in self._overrides:
            return self._scripted(relative)
        responses = self.rally.responses(self.now)
        if relative in responses:
            return httpx.Response(200, json=responses[relative])
        return httpx.Response(404, html="<html><body>Not Found</body></html>")


def rally_client(
    raw_dir: Path, rally: MonteCarlo2027, now: datetime, **kwargs: object
) -> tuple[WrcClient, RallyTransport]:
    """A real `WrcClient` on the rally; its pauses only move a fake clock."""
    clock = FakeClock(now)
    transport = RallyTransport(rally, now, **kwargs)
    client = WrcClient(
        RawCache(raw_dir),
        transport=transport,
        monotonic=clock.monotonic,
        sleep=clock.sleep,
        now=lambda: transport.now,
    )
    return client, transport


# --- The stored history --------------------------------------------------------------------------

# The finishing order of both stored 2026 rallies, by car number: the reverse of the car numbers,
# so the championship order differs from the entry list order.
HISTORY_ORDER = tuple(reversed(RC1_NUMBERS))


def write_history_season(tables_dir: Path) -> None:
    """Two stored 2026 rallies with the same drivers under their old `personId`s."""
    rows = []
    for round_number, (event_id, start) in enumerate(
        ((9001, "2026-03-01"), (9002, "2026-06-01")), start=1
    ):
        builder = EventBuilder(season=2026, event_id=event_id)
        for car in CARS:
            if car.number in RC1_NUMBERS:
                builder.entry(
                    car.number,
                    car.history_person_id,
                    entry_list_order=car.number,
                    name=(car.first_name, car.last_name),
                    manufacturer=car.manufacturer,
                )
        builder.stage(1).stage(2)
        for number in (1, 2):
            for place, car in enumerate(HISTORY_ORDER):
                builder.time(car, number, 600_000 + 1_000 * place)
        tables = builder.classify(*HISTORY_ORDER).tables()
        store.write_event_tables(tables_dir, 2026, event_id, tables)
        rows.append(
            {
                "season": 2026,
                "event_id": event_id,
                "round": round_number,
                "name": f"Invented Rally {event_id}",
                "country_iso3": "FIN",
                "start_date": start,
                "finish_date": start,
                "has_data": True,
            }
        )
    store.write_calendar(tables_dir, 2026, frame("events", rows))
