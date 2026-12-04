"""Pins the fork's cross-volume containment relaxation in folder_paths.

Upstream is_within_directory() realpaths both operands. On Windows that makes a
deliberate junction redirect inside an allowed tree (output/audio -> another
drive) look like an escape, because the realpath'd paths end up on different
volumes and commonpath() raises. The fork allows that case by falling back to a
textual comparison of the as-supplied paths.

These tests pin both halves of the contract:

* a redirect whose textual location is inside the base is allowed, because the
  user created it and the file still lives under output/;
* a target that is only textually outside the base, or is a same-volume symlink
  escape, is still rejected -- the fallback is not a blanket allow.

They are Windows-only because the ValueError only exists for drive letters.
"""
import os

import pytest

import folder_paths

windows_only = pytest.mark.skipif(os.name != "nt", reason="cross-volume paths need drive letters")


def test_redirect_under_base_is_allowed(monkeypatch, tmp_path):
    """A junction at output/audio that resolves to another drive must pass.

    Simulated by making realpath() return a foreign volume for one target
    inside the base, which is what a cross-drive junction produces.
    """
    base = str(tmp_path)
    target = os.path.join(base, "audio", "clip.wav")
    real_realpath = os.path.realpath

    def fake_realpath(path):
        if os.path.normcase(str(path)) == os.path.normcase(target):
            return "F:\\redirected\\audio\\clip.wav"
        return real_realpath(path)

    monkeypatch.setattr(os.path, "realpath", fake_realpath)
    assert folder_paths.is_within_directory(base, target) is True


@windows_only
def test_other_drive_target_is_rejected_without_raising():
    """A different-drive path that is not a redirect is outside, not an error.

    The fallback re-runs commonpath() on the as-supplied paths, which raises
    again for genuinely different drives; it must answer False like before.
    """
    assert folder_paths.is_within_directory("C:\\out", "F:\\out\\x.png") is False


@windows_only
def test_exists_annotated_filepath_on_other_drive_returns_false(monkeypatch):
    """The user-facing contract: a foreign absolute name is missing, not a 500."""
    monkeypatch.setattr(folder_paths, "get_input_directory", lambda: "C:\\out")
    assert folder_paths.exists_annotated_filepath("F:\\missing.png") is False


def test_dotdot_escape_still_rejected(tmp_path):
    base = str(tmp_path)
    assert folder_paths.is_within_directory(base, os.path.join(base, "..", "elsewhere", "f")) is False


def test_symlink_escape_still_rejected(tmp_path):
    """An in-base symlink pointing outside is still an escape on the same volume."""
    base = tmp_path / "base"
    outside = tmp_path / "outside"
    base.mkdir()
    outside.mkdir()
    (outside / "secret.txt").write_text("x")

    link = base / "escape_link"
    try:
        os.symlink(outside, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not supported on this platform/filesystem")

    assert folder_paths.is_within_directory(str(base), str(link / "secret.txt")) is False


def test_plain_child_is_allowed(tmp_path):
    base = str(tmp_path)
    assert folder_paths.is_within_directory(base, os.path.join(base, "sub", "x.png")) is True
