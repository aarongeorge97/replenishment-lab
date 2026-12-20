"""A one-minute version of the experiment, for CI and for trying it out. Numbers here are noisier than the README's."""
import os
import tempfile

from .experiment import main, report


def quick():
    with tempfile.TemporaryDirectory() as d:
        return main(train=range(600), tune=range(1_000, 1_010), test=range(900_000, 900_020), repeats=1, out=os.path.join(d, "r.json"))


if __name__ == "__main__":
    report(quick())
