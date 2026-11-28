import pytest

from amp_benchkit import cli


def test_cli_selftest_completes(capsys):
    with pytest.raises(SystemExit) as result:
        cli.main(["selftest"])

    assert result.value.code == 0
    output = capsys.readouterr().out
    assert "Test6 OK: amplitude safety" in output
    assert "Test10 OK:" in output
    assert "Selftest FAIL:" not in output
