from spectramr.cli.app import build_parser
from spectramr.cli.commands.stress_test import stress_test


def test_the_command_takes_a_checkpoint_a_scanners_file_and_axes():
    args = build_parser().parse_args(
        ["stress-test", "-ckpt", "c", "--scanners", "s.yaml", "-o", "out", "--axes", "field,noise"]
    )
    assert args.func is stress_test and args.axes == "field,noise" and args.device is None
