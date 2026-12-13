import robotdata_sdk
from robotdata_sdk.cli import main


def test_version():
    assert robotdata_sdk.__version__


def test_cli_stub_returns_not_implemented():
    assert main(["doctor"]) == 2
