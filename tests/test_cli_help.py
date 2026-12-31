"""試験は工程別の一覧と既存の書き出し操作の互換性を確認します。"""

import argparse
import json

from astra_dance import cli, production


def test_guide_lists_all_commands_by_stage():
    parser = cli._parser()
    commands = next(a.choices for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    guide = parser.format_help()
    assert "その他の操作を確認する" not in guide
    rows = [line.strip().split("  ", 1)[0] for line in parser.epilog.splitlines() if line.startswith("  ")]
    assert sorted(name for row in rows for name in row.split(", ")) == sorted(commands)
    assert rows.index("design") < rows.index("rehearse") < rows.index("plan-choreography")
    assert rows.index("plan-choreography") < rows.index("generate-motion") < rows.index("run")
    assert rows.index("generate-motion") < rows.index("render-preview") < rows.index("finish")
    assert rows.index("finish") < rows.index("analyze-reference")
    assert "astra-dance run " in commands["run"].format_help()
    assert "apply-motion, export" in rows
    assert commands["apply-motion"] is commands["export"]


def test_export_alias_keeps_command_in_json(monkeypatch, tmp_path, capsys):
    calls = []

    def record(model, motion, output, **options):
        calls.append((model, motion, output, options))
        return {"output": str(output), "blender": "test", "frames": 60}

    monkeypatch.setattr(cli, "_object", lambda path, kind: {})
    monkeypatch.setattr(production, "apply_motion", record)
    for command in ["apply-motion", "export"]:
        args = [command, "motion.json", "model.blend", "--camera", "mv", "--stride", "1",
                "-o", str(tmp_path / "dance.blend")]
        assert cli.main(args) == 0
        result = json.loads(capsys.readouterr().out)
        assert result["ok"] and result["command"] == command
    assert len(calls) == 2 and calls[0] == calls[1]
    assert calls[0][-1]["camera"] == "mv" and calls[0][-1]["stride"] == 1
