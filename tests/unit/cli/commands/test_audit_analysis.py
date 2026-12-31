"""``spectramr audit`` on an analysis YAML."""

import pytest

from spectramr.cli.app import main
from spectramr.cli.commands.audit_operation import top_level_keys

TEXT = """\
analysis:
  output: out
  inputs: {{scan: {{kind: volume, path: not_here.nii.gz}}}}
  steps: [{{name: {name}, reads: {{image: scan}}}}]
"""


@pytest.mark.parametrize("name,code", [("brain_mask", 0), ("brain_msk", 2)])
def test_the_audit_reads_the_declaration_alone(tmp_path, capsys, name, code) -> None:
    path = tmp_path / "a.yaml"
    path.write_text(TEXT.format(name=name))
    assert top_level_keys(str(path)) == {"analysis"}
    assert main(["audit", str(path), "--json"]) == code
    assert ("unknown analysis step 'brain_msk'" in capsys.readouterr().out) == (code == 2)


def test_other_yamls_go_their_own_way(tmp_path) -> None:
    path = tmp_path / "a.yaml"
    path.write_text("operation: fisher_diagonal\n")
    assert top_level_keys(str(path)) == {"operation"}
    assert top_level_keys(str(tmp_path / "none.yaml")) == frozenset()
