# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0


import pytest
from loguru import logger

from kokab_core import log
from kokab_core.log import format_duration, Progress, rule, run_log


@pytest.fixture(autouse=True)
def fresh_log():
    """A log of its own for every test, and none left open for the next one."""
    log.stop()
    yield
    log.stop()


@pytest.fixture
def log_dir(tmp_path, monkeypatch):
    """Where this test's log goes."""
    monkeypatch.setenv("KOKAB_CORE_LOG_DIR", str(tmp_path))
    return tmp_path


def from_the_package():
    """A logger whose records claim to come from the package, as a test's do not.

    The sinks are filtered on the module a record was emitted from, which is the whole
    of how this package stays out of a caller's own logging -- so a test that wants to
    see one of its own records arrive has to emit it the way :mod:`kokab_core` does.
    """
    return logger.patch(lambda record: record.update(name=log.NAME))


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0.0, "0.0s"),
        (4.24, "4.2s"),
        (59.9, "59.9s"),
        (60.0, "1m 00s"),
        (187.0, "3m 07s"),
        (9671.0, "2h 41m 11s"),
        (float("inf"), "?"),
        (float("nan"), "?"),
    ],
)
def test_a_duration_reads_as_coarsely_as_it_can(seconds: float, expected: str) -> None:
    assert format_duration(seconds) == expected


def test_a_rule_is_one_line_of_a_fixed_width() -> None:
    assert len(rule()) == len(rule("environment")) == log.WIDTH
    assert rule("environment").startswith("== environment ")


def test_a_run_writes_a_log_file_as_it_goes(log_dir) -> None:
    """The heading, the settings and the ending, in a file that is readable throughout.

    Read once from inside the block on purpose: a log that only arrives when the run
    ends is no use to the run that is killed, and nothing else here would notice a sink
    that had started buffering.
    """
    with run_log("toy", updates="7", population="Flow") as path:
        from_the_package().info("the walk is under way")
        midway = path.read_text()

    assert path.suffix == ".log"
    assert path.parent == log_dir
    assert "the walk is under way" in midway

    text = path.read_text()
    assert rule("toy") in text
    assert "updates    : 7" in text
    assert "population : Flow" in text
    assert "toy finished in" in text


def test_the_environment_is_recorded_once_at_the_top(log_dir) -> None:
    with run_log("outer") as outer:
        with run_log("inner") as inner:
            pass

    assert outer == inner
    assert [entry.name for entry in log_dir.iterdir()] == [outer.name]
    text = outer.read_text()
    assert text.count(rule("environment")) == 1
    assert "kokab_core " in text
    assert "jax " in text
    assert text.index(rule("environment")) < text.index(rule("outer"))


def test_what_stopped_a_run_is_the_last_thing_in_its_log(log_dir) -> None:
    with pytest.raises(ValueError, match="nothing to fit"):
        with run_log("doomed") as path:
            raise ValueError("nothing to fit")

    text = path.read_text()
    assert "doomed stopped after" in text
    assert "ValueError: nothing to fit" in text
    assert "Traceback" in text
    assert "doomed finished" not in text


def test_a_silenced_package_leaves_nothing_behind(log_dir) -> None:
    """``logger.disable`` is the off switch, and off means no file rather than an empty
    one.
    """
    logger.disable(log.NAME)
    try:
        with run_log("quiet") as path:
            logger.info("unheard")
    finally:
        logger.enable(log.NAME)

    assert not path.exists()
    assert list(log_dir.iterdir()) == []


def test_a_caller_s_own_records_are_not_written_here(log_dir) -> None:
    """The sinks are filtered on this package, so somebody else's logging is somebody
    else's.
    """
    with run_log("filtered") as path:
        logger.bind().patch(lambda record: record.update(name="someone_else")).info(
            "not ours"
        )

    assert "not ours" not in path.read_text()


def test_the_file_can_be_named_outright(log_dir, monkeypatch) -> None:
    monkeypatch.setenv("KOKAB_CORE_LOG_FILE", "study.log")
    with run_log("one") as path:
        pass

    assert path == log_dir / "study.log"


def test_a_level_that_is_not_a_severity_says_so(monkeypatch) -> None:
    monkeypatch.setenv("KOKAB_CORE_LOG_LEVEL", "LOUD")
    with pytest.raises(ValueError, match="LOUD"):
        log.start("never opened")


def test_the_file_keeps_more_than_the_terminal_shows(log_dir, monkeypatch) -> None:
    """``INFO`` on the terminal is ``DEBUG`` in the file: the per-draw bookkeeping is
    worth having in the record and is not worth scrolling past.
    """
    monkeypatch.setenv("KOKAB_CORE_LOG_LEVEL", "INFO")
    with run_log("verbose") as path:
        from_the_package().debug("draw 3 kept")
        from_the_package().trace("every last thing")

    text = path.read_text()
    assert "draw 3 kept" in text
    assert "every last thing" not in text


def test_progress_is_a_hundred_lines_however_long_the_walk_is(log_dir) -> None:
    with run_log("walk") as path:
        progress = Progress(50, lines=5)
        for step in range(50):
            progress.record(step, 1.0 / (step + 1))

    lines = [line for line in path.read_text().splitlines() if "step " in line]
    assert len(lines) == 6
    assert "step  1 / 50" in lines[0]
    assert "step 50 / 50" in lines[-1]
    assert "loss" in lines[0] and "1.0000000000e+00" in lines[0] and "eta" in lines[0]


def test_progress_takes_a_stated_stride_and_still_reports_the_last_step(
    log_dir,
) -> None:
    """A stated ``every`` is the stride as given, whatever ``lines`` would have made
    it.
    """
    with run_log("stated") as path:
        progress = Progress(50, every=10)
        for step in range(50):
            progress.record(step, float(step))

    lines = [line for line in path.read_text().splitlines() if "step " in line]
    assert [line.split("/")[0].split()[-1] for line in lines] == [
        "1",
        "11",
        "21",
        "31",
        "41",
        "50",
    ]

    with pytest.raises(ValueError, match="at least every one"):
        Progress(5, every=0)


def test_progress_renders_a_loss_scientific_and_anything_else_plain(log_dir) -> None:
    """A loss has no scale known in advance; a count or a step size does."""
    with run_log("rendered") as path:
        Progress(1).record(0, -1234.5678)
        counted = Progress(2, what="accepted", scientific=False)
        counted.record(0, 42)
        counted.record(1, 0.03125)

    lines = [line for line in path.read_text().splitlines() if "step " in line]
    assert len(lines) == 3
    assert "-1.2345678000e+03 |" in lines[0]
    assert " 42 |" in lines[1] and "42.0" not in lines[1]
    assert " 0.03125 |" in lines[2]

    # One column width whichever rendering was asked for, so the lines stay aligned.
    columns = [line.split(" | ")[1].split(" ", 1)[1] for line in lines]
    assert len({len(column) for column in columns}) == 1


def test_progress_reads_a_value_only_on_the_step_it_reports(log_dir) -> None:
    """One copy back from the device per line, and not one per update."""

    class Counted:
        def __init__(self) -> None:
            self.reads = 0

        def __float__(self) -> float:
            self.reads += 1
            return 1.0

    value = Counted()
    with run_log("counted"):
        progress = Progress(100, lines=10)
        for step in range(100):
            progress.record(step, value)

    # Ten strides of ten, and the last step besides -- which is the one line a walk
    # whose length is not a multiple of the stride would otherwise end without.
    assert value.reads == 11


def test_stopping_closes_the_file_and_the_next_run_opens_another(log_dir) -> None:
    with run_log("first") as first:
        pass
    log.stop()
    with run_log("second") as second:
        pass

    assert first != second
    assert {entry.name for entry in log_dir.iterdir()} == {first.name, second.name}


def test_an_admitted_package_is_let_through_and_named_in_the_banner(
    log_dir, monkeypatch
) -> None:
    """A library built on this one logs through the same sinks once it has said so."""
    monkeypatch.setattr(log, "PACKAGES", dict(log.PACKAGES))
    downstream = logger.patch(lambda record: record.update(name="downstream.fit"))

    with run_log("before") as path:
        downstream.info("unheard")
    log.stop()
    log.admit("downstream", "1.2.3")
    with run_log("after") as admitted:
        downstream.info("heard")

    assert "unheard" not in path.read_text()
    assert "heard" in admitted.read_text()
    assert "downstream 1.2.3" in admitted.read_text()
