"""The GitHub Actions workflows match the CLI and only commit from main.

A scheduled workflow only fails at the moment it runs (e.g. on a rally weekend); a renamed command
or a removed option must therefore already show up here.
"""

import re

import typer
import yaml

from wrc_predictor import cli
from wrc_predictor.paths import ROOT

WORKFLOWS = ROOT / ".github" / "workflows"
# `uv run [uv-options] wrc [global options] <command> <arguments>`
WRC_CALL = re.compile(r"uv run (?:-\S+ )*wrc (?:-\S+ )*(?P<command>\w[\w-]*)(?P<args>[^\n;&|]*)")
WRC_STEPS = ("fetch", "predict", "evaluate", "readme")


def _workflow(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def _triggers(workflow: dict) -> dict:
    # PyYAML follows YAML 1.1 and reads the key `on` as the boolean True.
    return workflow.get("on", workflow.get(True))


def _steps(workflow: dict) -> list[dict]:
    return [step for job in workflow["jobs"].values() for step in job["steps"]]


def _index(steps: list[dict], predicate) -> int:
    return next(i for i, step in enumerate(steps) if predicate(step))


def test_workflows_only_call_existing_cli_commands_and_options():
    commands = typer.main.get_command(cli.app).commands
    calls = []
    for path in sorted(WORKFLOWS.glob("*.yml")):
        for step in _steps(_workflow(path.name)):
            for match in WRC_CALL.finditer(step.get("run", "")):
                calls.append(match["command"])
                command = commands.get(match["command"])
                assert command is not None, f"{path.name}: unknown command wrc {match[0]}"
                options = {option for param in command.params for option in param.opts}
                for flag in re.findall(r"(?<!\S)(--?[\w-]+)", match["args"]):
                    assert flag in options, f"{path.name}: unknown option {flag} in {match[0]}"

    assert {"fetch", "predict", "evaluate", "readme"} <= set(calls)


def test_predict_workflow_is_scheduled_and_commits_only_from_main():
    workflow = _workflow("predict.yml")
    triggers = _triggers(workflow)

    assert {"schedule", "workflow_dispatch", "pull_request"} <= set(triggers)
    assert triggers["schedule"] == [{"cron": "17 * * * *"}]
    assert triggers["pull_request"]["paths"] == [".github/workflows/predict.yml"]
    assert workflow["permissions"] == {"contents": "write"}
    assert "output-commit" in workflow["concurrency"]["group"]
    assert workflow["concurrency"]["cancel-in-progress"] is False

    steps = _steps(workflow)
    pushes = [step for step in steps if "git push" in step.get("run", "")]
    assert len(pushes) == 1
    assert pushes[0]["if"] == "github.ref == 'refs/heads/main'"
    assert "git add output/ README.md data/tables/" in pushes[0]["run"]
    # A run from the queue must see the commit of the previous run (the latest state of the
    # branch), otherwise it redoes the same work and its commit clashes.
    checkout = next(step for step in steps if step.get("uses", "").startswith("actions/checkout"))
    assert checkout["with"]["ref"] == "${{ github.ref }}"


def test_predict_workflow_runs_the_commands_in_order_before_the_commit():
    steps = _steps(_workflow("predict.yml"))
    ids = {step["id"]: i for i, step in enumerate(steps) if "id" in step}
    commit = _index(steps, lambda step: "git push" in step.get("run", ""))

    assert set(WRC_STEPS) <= set(ids)
    assert ids["fetch"] < ids["predict"] < ids["evaluate"] < ids["readme"] < commit
    for name in WRC_STEPS:
        assert steps[ids[name]]["run"] == f"uv run wrc {name}" + (
            " --next" if name == "predict" else ""
        )


def test_the_wrc_steps_continue_on_error_and_the_last_step_checks_all_of_them():
    steps = _steps(_workflow("predict.yml"))
    for step in steps:
        if step.get("id") in WRC_STEPS:
            assert step["continue-on-error"] is True

    last = steps[-1]
    for name in WRC_STEPS:
        assert f"steps.{name}.outcome == 'failure'" in last["if"]
    assert "::error::" in last["run"]
    assert "exit 1" in last["run"]


def test_the_raw_responses_and_the_output_are_uploaded_as_artifacts():
    steps = _steps(_workflow("predict.yml"))
    uploads = {
        step["with"]["name"]: step
        for step in steps
        if step.get("uses", "").startswith("actions/upload-artifact")
    }

    # The attempt number in the name: a rerun must not clash with the earlier attempt's artifact.
    raw = uploads["raw-api-responses-${{ github.run_attempt }}"]
    assert raw["if"] == "always()"
    assert raw["with"]["path"] == "data/raw/events/"
    assert raw["with"]["retention-days"] == 30
    assert raw["with"]["if-no-files-found"] == "ignore"

    output = uploads["output"]
    assert output["if"] == "always() && github.ref != 'refs/heads/main'"
    assert output["with"]["overwrite"] is True
    assert set(output["with"]["path"].split()) == {
        "output/predictions/",
        "output/prediction_history.json",
        "README.md",
    }
