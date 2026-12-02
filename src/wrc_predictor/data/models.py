"""Pydantic models of the WRC API responses.

The models only describe what the pipeline uses. Unknown fields are ignored and every field the API
can null or omit is optional. Status, source and type fields stay plain strings, so a value that
was never seen before never breaks a run (``schema.KNOWN_VALUES`` reports them instead).

Only the ``*Ms`` integer durations are modelled; the ISO and .NET duration strings and every
``*Local`` datetime are unreliable and are not read.
"""

from datetime import UTC, date, datetime
from functools import cache
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, ConfigDict, TypeAdapter, ValidationError
from pydantic.alias_generators import to_camel


def _as_utc(value: datetime) -> datetime:
    """The API sends UTC datetimes without an offset; make them timezone-aware."""
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


UtcDatetime = Annotated[datetime, AfterValidator(_as_utc)]


class ApiModel(BaseModel):
    model_config = ConfigDict(
        alias_generator=to_camel, populate_by_name=True, extra="ignore", frozen=True
    )


class ApiShapeError(ValueError):
    """A response does not have the shape the models expect."""


@cache
def _adapter(type_: Any) -> TypeAdapter[Any]:
    return TypeAdapter(type_)


def validate[T](type_: type[T] | Any, body: bytes, *, what: str) -> T:
    """Parse a JSON body into ``type_``; ``what`` names the endpoint in the error message."""
    try:
        return _adapter(type_).validate_json(body)
    except ValidationError as error:
        details = "; ".join(
            f"{'.'.join(str(part) for part in item['loc']) or '<root>'}: {item['msg']}"
            for item in error.errors()[:3]
        )
        raise ApiShapeError(
            f"Unexpected response shape for {what}: {error.error_count()} error(s), {details}"
        ) from error


class Season(ApiModel):
    season_id: int
    name: str
    year: int


class Country(ApiModel):
    name: str | None = None
    iso2: str | None = None
    iso3: str | None = None


class EventSummary(ApiModel):
    event_id: int
    name: str
    slug: str | None = None
    location: str | None = None
    country: Country | None = None
    start_date: date | None = None
    finish_date: date | None = None
    surfaces: str | None = None


class SeasonRound(ApiModel):
    season_id: int
    event_id: int
    order: int
    event: EventSummary


class SeasonDetail(ApiModel):
    season_id: int
    name: str
    year: int
    season_rounds: list[SeasonRound] = []


class Rally(ApiModel):
    rally_id: int
    event_id: int
    itinerary_id: int | None = None
    name: str | None = None
    is_main: bool = False


class EventDetail(EventSummary):
    shakedown_count: int | None = None
    rallies: list[Rally] = []


class Person(ApiModel):
    person_id: int
    first_name: str | None = None
    last_name: str | None = None
    code: str | None = None
    country: Country | None = None


class Manufacturer(ApiModel):
    manufacturer_id: int
    name: str | None = None


class Entrant(ApiModel):
    entrant_id: int
    name: str | None = None


class Group(ApiModel):
    group_id: int
    name: str | None = None


class EventClass(ApiModel):
    event_class_id: int
    name: str | None = None


class Entry(ApiModel):
    entry_id: int
    event_id: int
    driver_id: int
    codriver_id: int | None = None
    manufacturer_id: int | None = None
    entrant_id: int | None = None
    identifier: str
    vehicle_model: str | None = None
    entry_list_order: int | None = None
    eligibility: str | None = None
    priority: str | None = None
    status: str
    driver: Person
    codriver: Person | None = None
    manufacturer: Manufacturer | None = None
    entrant: Entrant | None = None
    group: Group | None = None
    event_classes: list[EventClass] = []


class RallyResult(ApiModel):
    """A classification line, used for the final result and the result after a stage."""

    entry_id: int
    position: int | None = None
    stage_time_ms: int | None = None
    penalty_time_ms: int | None = None
    total_time_ms: int | None = None
    diff_first_ms: int | None = None
    diff_prev_ms: int | None = None


class Stage(ApiModel):
    stage_id: int
    number: int
    name: str | None = None
    distance: float | None = None
    status: str
    stage_type: str | None = None
    code: str | None = None


class Control(ApiModel):
    control_id: int
    stage_id: int | None = None
    type: str | None = None
    first_car_due_date_time: UtcDatetime | None = None


class Section(ApiModel):
    itinerary_section_id: int
    order: int
    stages: list[Stage] = []
    controls: list[Control] = []


class Leg(ApiModel):
    itinerary_leg_id: int
    start_list_id: int | None = None
    name: str | None = None
    leg_date: date | None = None
    order: int
    itinerary_sections: list[Section] = []


class Itinerary(ApiModel):
    itinerary_id: int
    event_id: int
    itinerary_legs: list[Leg] = []


class StartListItem(ApiModel):
    start_list_item_id: int
    entry_id: int
    start_date_time: UtcDatetime | None = None
    order: int | None = None


class StartList(ApiModel):
    start_list_id: int
    name: str | None = None
    published_status: str | None = None
    start_list_items: list[StartListItem] = []


class ShakedownTime(ApiModel):
    shakedown_time_id: int
    entry_id: int
    run_number: int
    shakedown_number: int
    run_duration_ms: int | None = None


class StageTime(ApiModel):
    stage_time_id: int | None = None
    stage_id: int
    entry_id: int
    elapsed_duration_ms: int | None = None
    status: str | None = None
    source: str | None = None
    position: int | None = None
    diff_first_ms: int | None = None
    diff_prev_ms: int | None = None


class SplitTime(ApiModel):
    split_point_id: int
    entry_id: int
    elapsed_duration_ms: int | None = None
    start_date_time: UtcDatetime | None = None


class SplitPoint(ApiModel):
    split_point_id: int
    number: int
    distance: float | None = None


class EventStage(ApiModel):
    """A stage as listed by ``stages.json``: the only source of the split-point order."""

    stage_id: int
    number: int
    split_points: list[SplitPoint] = []
