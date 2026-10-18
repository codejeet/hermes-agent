"""The CLI must not hide dispatcher deferrals from operators."""
import argparse
import json
from contextlib import nullcontext

import pytest

from hermes_cli import kanban as cli
from hermes_cli import kanban_db as kb


@pytest.mark.parametrize("as_json", [True, False])
def test_cli_dispatch_exposes_respawn_reasons_and_rate_limited(monkeypatch, capsys, as_json):
    result = kb.DispatchResult(
        respawn_guarded=[("t_pr", "active_pr"), ("t_quota", "rate_limit_cooldown")],
        rate_limited=["t_quota"],
    )
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {})
    monkeypatch.setattr(cli.kb, "connect_closing", lambda: nullcontext(object()))
    monkeypatch.setattr(cli.kb, "dispatch_once", lambda conn, **kwargs: result)
    assert cli._cmd_dispatch(argparse.Namespace(dry_run=True, max=None, json=as_json)) == 0
    output = capsys.readouterr().out
    if as_json:
        data = json.loads(output)
        assert data["respawn_guarded"] == [
            {"task_id": "t_pr", "reason": "active_pr"},
            {"task_id": "t_quota", "reason": "rate_limit_cooldown"},
        ]
        assert data["rate_limited"] == ["t_quota"]
        assert data["spawned"] == []
    else:
        assert "active_pr" in output and "t_pr" in output
        assert "rate_limit_cooldown" in output and "t_quota" in output
        assert "Rate limited:" in output


def test_cli_dispatch_empty_guard_arrays_are_stable(monkeypatch, capsys):
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {})
    monkeypatch.setattr(cli.kb, "connect_closing", lambda: nullcontext(object()))
    monkeypatch.setattr(cli.kb, "dispatch_once", lambda conn, **kwargs: kb.DispatchResult())
    cli._cmd_dispatch(argparse.Namespace(dry_run=True, max=None, json=True))
    data = json.loads(capsys.readouterr().out)
    assert data["respawn_guarded"] == []
    assert data["rate_limited"] == []
