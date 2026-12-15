import robotdata_sdk
from robotdata_sdk.cli import main


def test_version():
    assert robotdata_sdk.__version__


def test_cli_unimplemented_commands_say_so():
    assert main(["watch"]) == 2
