"""Project configuration from `config/config.yaml`: seasons, API client, paths, backtest, predict,
model.

The CLI reads this file and passes the settings as explicit arguments to the library
functions. Fields and defaults are described in `docs/data_pipeline.md` (data),
`docs/evaluation.md` (backtest and models) and `docs/usage.md` (predict).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import date
from pathlib import Path
from typing import Any

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from wrc_predictor.data.client import DEFAULT_BASE_URL, MIN_INTERVAL_SECONDS
from wrc_predictor.models.baselines import MODE_A_BASELINES, MODE_B_BASELINES
from wrc_predictor.models.specs import MODEL_FAMILIES, ModelSpec
from wrc_predictor.paths import CONFIG_PATH, ROOT

FIRST_SEASON = 2018
# `predict.mode_a_model: model` runs the final model of the `model` section (`model.final`).
MODE_A_MODEL_KEYWORD = "model"


class ConfigError(ValueError):
    """The configuration file is missing or contains an invalid value."""


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SeasonsConfig(_Section):
    """Which seasons `wrc fetch` fetches by default; `last=None` is the current year."""

    first: StrictInt = FIRST_SEASON
    last: StrictInt | None = None

    @field_validator("first")
    @classmethod
    def _first_is_supported(cls, value: int) -> int:
        if value < FIRST_SEASON:
            raise ValueError(f"first must be {FIRST_SEASON} or later, got {value}")
        return value

    @field_validator("last")
    @classmethod
    def _last_follows_first(cls, value: int | None, info: ValidationInfo) -> int | None:
        first = info.data.get("first", FIRST_SEASON)
        if value is not None and value < first:
            raise ValueError(f"last must be empty or at least first ({first}), got {value}")
        return value

    def resolved_last(self, today: date) -> int:
        """The last season; without `last` the calendar year of `today`."""
        return self.last if self.last is not None else today.year


class ApiConfig(_Section):
    """Settings of the WRC API client."""

    base_url: str = DEFAULT_BASE_URL
    min_interval_seconds: float = MIN_INTERVAL_SECONDS

    @field_validator("base_url")
    @classmethod
    def _base_url_is_https(cls, value: str) -> str:
        if not value.startswith("https://"):
            raise ValueError(f"base_url must start with https://, got {value!r}")
        return value if value.endswith("/") else value + "/"

    @field_validator("min_interval_seconds", mode="before")
    @classmethod
    def _not_a_bool(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("min_interval_seconds must be a number, not a boolean")
        return value

    @field_validator("min_interval_seconds")
    @classmethod
    def _at_least_the_api_rule(cls, value: float) -> float:
        if value < MIN_INTERVAL_SECONDS:
            raise ValueError(
                f"min_interval_seconds must be at least {MIN_INTERVAL_SECONDS} "
                f"(a rule for using the API), got {value}"
            )
        return value


class PathsConfig(_Section):
    """Local data and output folders, relative to the repository root unless absolute."""

    raw_dir: Path = Path("data/raw")
    tables_dir: Path = Path("data/tables")
    output_dir: Path = Path("output")

    def raw_path(self, root: Path = ROOT) -> Path:
        return root / self.raw_dir

    def tables_path(self, root: Path = ROOT) -> Path:
        return root / self.tables_dir

    def output_path(self, root: Path = ROOT) -> Path:
        return root / self.output_dir


class BacktestConfig(_Section):
    """The walk-forward backtest: seasons before `first_season` are training history only."""

    first_season: StrictInt = FIRST_SEASON + 1

    @field_validator("first_season")
    @classmethod
    def _first_season_has_data(cls, value: int) -> int:
        if value < FIRST_SEASON:
            raise ValueError(f"first_season must be {FIRST_SEASON} or later, got {value}")
        return value


class PredictConfig(_Section):
    """The models `wrc predict --next` uses: a baseline of its mode, or for mode A also `model`,
    the final model of the `model` section."""

    mode_a_model: str = "championship"
    mode_b_model: str = "current_order"

    @field_validator("mode_a_model")
    @classmethod
    def _mode_a_model_exists(cls, value: str) -> str:
        return _known_model(value, [*MODE_A_BASELINES, MODE_A_MODEL_KEYWORD], "mode_a_model")

    @field_validator("mode_b_model")
    @classmethod
    def _mode_b_model_exists(cls, value: str) -> str:
        return _known_model(value, MODE_B_BASELINES, "mode_b_model")


def _known_model(value: str, allowed: Iterable[str], name: str) -> str:
    names = sorted(allowed)
    if value not in names:
        raise ValueError(f"{name} must be one of {', '.join(names)}, got {value!r}")
    return value


class TunedModel(_Section):
    """One tuned model of a family: what `wrc tune` selected (see `ModelSpec`)."""

    # No defaults: a hand-edited entry that forgets a field must fail, not run another model.
    feature_set: str
    label: str
    params: dict[str, Any]
    half_life: float | None  # required: write `null` for equal weights

    def spec(self, family: str) -> ModelSpec:
        return ModelSpec(
            family,
            feature_set=self.feature_set,
            label=self.label,
            params=self.params,
            half_life=self.half_life,
        )


class ModelConfig(_Section):
    """The chosen configuration per model family (`tuned`) and the family of the final model.

    Empty until `wrc tune` has run; the section is then filled in by hand (see `config.yaml`).
    """

    tuned: dict[str, TunedModel] = Field(default_factory=dict)
    final: str | None = None

    @field_validator("tuned")
    @classmethod
    def _tuned_models_are_valid(cls, value: dict[str, TunedModel]) -> dict[str, TunedModel]:
        for family, tuned in value.items():
            if family not in MODEL_FAMILIES:
                raise ValueError(
                    f"Unknown model family {family!r}, choose from {list(MODEL_FAMILIES)}"
                )
            try:
                tuned.spec(family)
            except ValueError as error:
                raise ValueError(f"{family}: {error}") from error
        return value

    @model_validator(mode="after")
    def _final_is_tuned(self) -> ModelConfig:
        if self.final is not None and self.final not in self.tuned:
            raise ValueError(f"final ({self.final!r}) must be one of the tuned families")
        return self

    def specs(self) -> dict[str, ModelSpec]:
        """The tuned models by family."""
        return {family: tuned.spec(family) for family, tuned in self.tuned.items()}

    def final_spec(self) -> ModelSpec | None:
        """The final model, or None while no final model is chosen."""
        return None if self.final is None else self.tuned[self.final].spec(self.final)


class ProjectConfig(_Section):
    """The full configuration; every section has defaults."""

    seasons: SeasonsConfig = Field(default_factory=SeasonsConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    predict: PredictConfig = Field(default_factory=PredictConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)

    @model_validator(mode="after")
    def _mode_a_model_has_a_final_model(self) -> ProjectConfig:
        if self.predict.mode_a_model == MODE_A_MODEL_KEYWORD and self.model.final is None:
            raise ValueError(
                f"predict.mode_a_model is {MODE_A_MODEL_KEYWORD!r}, but model.final is empty: "
                "choose the final model first"
            )
        return self

    def mode_a_predictor(self) -> str | ModelSpec:
        """What mode A of `wrc predict --next` runs: a baseline name or the final model's spec."""
        if self.predict.mode_a_model == MODE_A_MODEL_KEYWORD:
            return self.model.final_spec()  # never None: checked by the validator above
        return self.predict.mode_a_model


def _describe(error: dict[str, Any]) -> str:
    """One readable line per validation error, naming unknown keys explicitly."""
    location = list(error["loc"])
    if error["type"] == "extra_forbidden":
        key = location[-1]
        where = ".".join(map(str, location[:-1])) or "the configuration"
        return f"Unknown key {key!r} in {where}"
    message = error["msg"].removeprefix("Value error, ")
    # A check across sections has no location; its message names the fields itself.
    return f"{'.'.join(map(str, location))}: {message}" if location else message


def parse_config(raw: object) -> ProjectConfig:
    """Validate the parsed YAML; every section and key is optional except unknown ones."""
    if raw is None:
        raise ConfigError("The configuration is empty")
    if not isinstance(raw, Mapping):
        raise ConfigError("The configuration must be a mapping of sections")
    try:
        return ProjectConfig.model_validate(raw)
    except ValidationError as error:
        lines = [_describe(item) for item in error.errors()]
        raise ConfigError("; ".join(lines)) from error


def load_config(path: Path = CONFIG_PATH) -> ProjectConfig:
    """Read and validate the configuration file at `path`."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as error:
        raise ConfigError(f"Configuration file not found: {path}") from error
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise ConfigError(f"{path} is not valid YAML: {error}") from error
    try:
        return parse_config(raw)
    except ConfigError as error:
        raise ConfigError(f"{path}: {error}") from error
