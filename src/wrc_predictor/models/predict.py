"""Predictions of one event and the files in `output/predictions/`.

A prediction is one JSON file per event and moment: `{season}-{round:02d}-{stages:02d}.json`,
where `stages` is the number of stages completed when the prediction was made (`00` is mode A,
before the first stage). The event id is inside the file, not in its name, so a renumbered
calendar can be detected instead of silently overwriting another event. `latest.json` is a copy
of the chronologically latest prediction file. The payload (schema version 1) is documented in
`docs/automation.md`.

This module holds the file naming; the functions that build and write a prediction follow.
"""

import re
from pathlib import Path

SCHEMA_VERSION = 1
PREDICTIONS_DIR_NAME = "predictions"
LATEST_NAME = "latest.json"

_NAME = re.compile(r"(\d{4})-(\d{2,})-(\d{2,})\.json")


def predictions_dir(output_dir: Path) -> Path:
    """The folder with the prediction files, `output_dir/predictions`."""
    return output_dir / PREDICTIONS_DIR_NAME


def prediction_path(
    output_dir: Path, season: int, round_number: int, stages_completed: int
) -> Path:
    """The file of the prediction of this round after `stages_completed` stages."""
    name = f"{season}-{round_number:02d}-{stages_completed:02d}.json"
    return predictions_dir(output_dir) / name


def saved_predictions(output_dir: Path) -> list[tuple[tuple[int, int, int], Path]]:
    """Every prediction file as `((season, round, stages_completed), path)`, sorted.

    Only names of the form `2027-01-00.json` count (so not `latest.json`); an absent folder gives
    an empty list.
    """
    folder = predictions_dir(output_dir)
    if not folder.is_dir():
        return []
    found = []
    for path in folder.iterdir():
        match = _NAME.fullmatch(path.name)
        if match and path.is_file():
            found.append((tuple(int(part) for part in match.groups()), path))
    return sorted(found)
