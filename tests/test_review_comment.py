"""Tests for the CI design review's comment builder (.github/scripts/review_comment.py).

The script takes the findings out of the previous review comment, checks the
follow-up pass's answer, and builds the new comment. The rules it enforces are
in REVIEW.md ("Follow-up pass"); no model output is trusted.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / ".github" / "scripts" / "review_comment.py"
MARKER = "<!-- claude-design-review -->"
HEADING = "### Claude design review"
FORCED = "**Don't merge**: An earlier Must fix is still open (see Earlier findings)."


@pytest.fixture(scope="module")
def rc():
    spec = importlib.util.spec_from_file_location("review_comment", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    # Its dataclasses look their module up by name while they're created.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    del sys.modules[spec.name]


# ────────────────────────────────────────────────────────────────────
# Helpers
# ────────────────────────────────────────────────────────────────────

def _review(verdict: str = "**Merge**: Fine.", a5: str = "Yes.", a6: str = "No.", details: str = "") -> str:
    body = f"""This PR does a thing.

{verdict}

1. **Does the PR make sense?** Yes.
2. **Does it fit what's already there?** Yes.
3. **Is it organized well?** Yes.
4. **Is it a one-time patch?** No.
5. **Does it think about future changes?** {a5}
6. **Could it be simpler or done better?** {a6}
"""
    if details:
        body += f"\n<details>\n<summary>Details for the agent</summary>\n\n{details}\n\n</details>\n"
    return body


# A previous comment: a Must fix under question 5, a Nice to have under 6.
PREVIOUS = "\n".join([
    MARKER,
    HEADING,
    "",
    _review(
        "**Don't merge**: Backup missing.",
        a5="**Must fix:** The cleanup can lose the user's text. Keep a backup first.",
        a6="**Nice to have:** Two copies of the backup code. Use one.",
        details="5. **No backup** (`a.py:1`).\n   - Fix: back up.\n\n6. **Dup** (`b.py:2`).\n   - Fix: share.",
    ),
    "<sub>old footer</sub>",
])

# The old comment format (before question numbers): findings numbered 1, 2.
OLD_FORMAT = f"""{MARKER}
{HEADING}

**Minor changes**

This PR moves rules into the app.

1. **Nice to have:** The cleanup runs at every start. Record that it ran.
2. **Nice to have:** Two copies of the backup code. Use one.

<details>
<summary>Details for the agent</summary>

1. **Cleanup has no "done" state** (`x.py:81`).
   - Fix: persist a marker.

2. **Duplicated history-copy logic.**
   - Fix: extract one helper.

</details>
"""


def _prepare(rc, tmp_path: Path, previous: str) -> tuple[Path, list[dict]]:
    """Run `prepare` on `previous`; returns earlier.json's path and contents."""
    prev = tmp_path / "previous.md"
    prev.write_text(previous)
    out = Path(tempfile.mkdtemp(dir=tmp_path))
    rc.prepare(argparse.Namespace(previous=str(prev), outdir=str(out)))
    path = out / "earlier.json"
    return path, json.loads(path.read_text())


def _assemble(rc, tmp_path: Path, earlier: Path, review: str | None, followup: str | None,
              *, lookup_failed: bool = False) -> str:
    def write(name: str, text: str | None) -> str:
        if text is None:
            return ""
        (tmp_path / name).write_text(text)
        return str(tmp_path / name)

    return rc.assemble(argparse.Namespace(
        earlier=str(earlier),
        review=write("review.md", review),
        followup=write("followup.txt", followup),
        marker=MARKER,
        heading=HEADING,
        footer="<sub>footer</sub>",
        failed="The review failed.",
        lookup_failed=lookup_failed,
    ))


@pytest.fixture
def earlier(rc, tmp_path: Path) -> Path:
    path, _ = _prepare(rc, tmp_path, PREVIOUS)
    return path


# ────────────────────────────────────────────────────────────────────
# Taking findings out of the previous comment
# ────────────────────────────────────────────────────────────────────

def test_prepare_finds_answers_and_their_details(rc, tmp_path):
    _, found = _prepare(rc, tmp_path, PREVIOUS)
    assert [(f["id"], f["kind"]) for f in found] == [("E1", "Must fix"), ("E2", "Nice to have")]
    assert found[0]["text"] == "The cleanup can lose the user's text. Keep a backup first."
    assert found[0]["details"].startswith("**No backup**")
    assert "Fix: share." in found[1]["details"]


def test_prepare_reads_the_old_comment_format(rc, tmp_path):
    _, found = _prepare(rc, tmp_path, OLD_FORMAT)
    assert [f["kind"] for f in found] == ["Nice to have", "Nice to have"]
    assert found[0]["details"].startswith('**Cleanup has no "done" state**')
    assert found[1]["details"].startswith("**Duplicated history-copy logic.**")


@pytest.mark.parametrize("previous", [
    "",  # no previous comment
    f"{MARKER}\n{HEADING}\n\nThe review of abc failed, so there is no review of the current code.\n",
    f"{MARKER}\n{HEADING}\n\n" + _review() + "\n<sub>footer</sub>\n",  # no findings
])
def test_nothing_to_check_skips_the_follow_up_pass(rc, tmp_path, capsys, previous):
    path, found = _prepare(rc, tmp_path, previous)
    assert found == []
    assert capsys.readouterr().out == "0\n"  # the workflow skips pass 2 on 0

    out = _assemble(rc, tmp_path, path, _review(), None)
    assert "Earlier findings" not in out
    assert out == f"{MARKER}\n{HEADING}\n\n{_review().strip()}\n\n<sub>footer</sub>\n"


# ────────────────────────────────────────────────────────────────────
# Building the comment
# ────────────────────────────────────────────────────────────────────

def test_fixed_finding_is_shown_once_then_drops_out(rc, tmp_path, earlier):
    out = _assemble(rc, tmp_path, earlier, _review(),
                    "E1 | Fixed | - | The app now keeps a backup first.\n"
                    "E2 | Still open | - | Both copies are still there.")
    assert "**Merge**: Fine." in out
    assert "- **E1 · Fixed** · **Must fix:** The cleanup can lose" in out
    assert "_Check: The app now keeps a backup first._" in out
    assert "E1. " not in out  # no details carried for a fixed finding

    _, next_round = _prepare(rc, tmp_path, out)
    assert [f["text"] for f in next_round] == ["Two copies of the backup code. Use one."]


def test_still_open_finding_is_carried_with_its_details(rc, tmp_path, earlier):
    out = _assemble(rc, tmp_path, earlier, _review(),
                    "E1 | Fixed | - | Backup kept.\nE2 | Still open | - | Both copies remain.")
    assert "- **E2 · Still open** · **Nice to have:** Two copies" in out
    assert "E2. **Dup** (`b.py:2`).\n   - Fix: share." in out

    _, next_round = _prepare(rc, tmp_path, out)
    assert len(next_round) == 1
    assert next_round[0]["kind"] == "Nice to have"
    assert next_round[0]["details"].startswith("**Dup**")


def test_still_open_must_fix_forces_dont_merge(rc, tmp_path, earlier):
    out = _assemble(rc, tmp_path, earlier, _review(),
                    "E1 | Still open | - | It still deletes text without a backup.\n"
                    "E2 | Fixed | - | One copy now.")
    assert FORCED in out
    assert "**Merge**" not in out
    assert "E1. **No backup**" in out


def test_dont_merge_from_the_review_keeps_its_reason(rc, tmp_path, earlier):
    review = _review("**Don't merge**: New problem.", a6="**Must fix:** X breaks. Fix X.")
    out = _assemble(rc, tmp_path, earlier, review,
                    "E1 | Still open | - | Still no backup.\nE2 | Fixed | - | Done.")
    assert ("**Don't merge**: New problem. "
            "Also, an earlier Must fix is still open (see Earlier findings).") in out


@pytest.mark.parametrize("followup", [
    "Sure! Here is my analysis:\nE1: fixed\n| E2 | Still open |",  # wrong format
    "E1 | Fixed | - | a\nE1 | Fixed | - | b\nE2 | Done | - | c",  # E1 twice, bad status
    "",  # the pass failed or gave nothing
    None,  # the pass was skipped
])
def test_malformed_follow_up_marks_findings_not_rechecked(rc, tmp_path, earlier, followup):
    out = _assemble(rc, tmp_path, earlier, _review(), followup)
    assert out.count("Not re-checked") == 2
    assert "_Check:" not in out
    # Carried as if still open, and an unchecked Must fix still blocks the merge.
    assert "E1. **No backup**" in out and "E2. **Dup**" in out
    assert "**Don't merge**: An earlier Must fix was not checked again" in out


def test_follow_up_reason_cannot_break_the_line_format(rc, tmp_path, earlier):
    out = _assemble(rc, tmp_path, earlier, _review(),
                    "E1 | Fixed | - | Uses `share()` now_ok\nE2 | Fixed | - | Done.\nE9 | Fixed | - | ?")
    assert "_Check: Uses share() nowok_" in out
    assert "E9" not in out


def test_problem_raised_again_is_not_carried_twice(rc, tmp_path, earlier):
    review = _review(a6="**Nice to have:** Backup code is copied. Share it.", details="6. **Dup again**")
    out = _assemble(rc, tmp_path, earlier, review,
                    "E1 | Fixed | - | Backup kept.\nE2 | Still open | 6 | Both copies remain.")
    assert "- **E2 · Still open (see question 6)**" in out
    assert "E2. " not in out

    _, next_round = _prepare(rc, tmp_path, out)
    assert [f["details"] for f in next_round] == ["**Dup again**"]


def test_earlier_must_fix_is_not_replaced_by_a_new_nice_to_have(rc, tmp_path, earlier):
    out = _assemble(rc, tmp_path, earlier, _review(a5="**Nice to have:** Add a backup."),
                    "E1 | Still open | 5 | No backup yet.\nE2 | Fixed | - | ok")
    assert "- **E1 · Still open** ·" in out
    assert "E1. **No backup**" in out
    assert FORCED in out


def test_failed_review_still_carries_earlier_findings(rc, tmp_path, earlier):
    out = _assemble(rc, tmp_path, earlier, None, None)
    assert out.startswith(f"{MARKER}\n{HEADING}\n\nThe review failed.")
    assert out.count("Not re-checked") == 2
    assert "footer" not in out

    _, next_round = _prepare(rc, tmp_path, out)
    assert len(next_round) == 2


def test_carried_and_new_findings_are_counted_once(rc, tmp_path, earlier):
    review = _review("**Don't merge**: New.", a5="**Must fix:** New thing. Fix it.", details="5. **New**")
    out = _assemble(rc, tmp_path, earlier, review, "E1 | Fixed | - | a\nE2 | Still open | - | b")

    _, next_round = _prepare(rc, tmp_path, out)
    assert [(f["kind"], f["text"]) for f in next_round] == [
        ("Must fix", "New thing. Fix it."),
        ("Nice to have", "Two copies of the backup code. Use one."),
    ]
    assert [f["details"].split()[0] for f in next_round] == ["**New**", "**Dup**"]


# ────────────────────────────────────────────────────────────────────
# Withdrawn: the finding was wrong from the start
# ────────────────────────────────────────────────────────────────────

def test_withdrawn_must_fix_does_not_force_dont_merge(rc, tmp_path, earlier):
    out = _assemble(rc, tmp_path, earlier, _review(),
                    "E1 | Withdrawn | - | The app never deletes the text; it only reads it.\n"
                    "E2 | Fixed | - | One copy now.")
    assert "**Merge**: Fine." in out
    assert "Don't merge" not in out
    assert "- **E1 · Withdrawn** · **Must fix:** The cleanup can lose" in out
    assert "_Check: The app never deletes the text; it only reads it._" in out


def test_withdrawn_finding_is_shown_once_then_drops_out(rc, tmp_path, earlier):
    out = _assemble(rc, tmp_path, earlier, _review(),
                    "E1 | Withdrawn | - | Never happened.\nE2 | Still open | - | Both copies remain.")
    assert "E1. " not in out  # no details carried
    assert "E2. **Dup**" in out

    _, next_round = _prepare(rc, tmp_path, out)
    assert [f["text"] for f in next_round] == ["Two copies of the backup code. Use one."]


def test_withdrawn_ignores_a_question_number(rc, tmp_path, earlier):
    out = _assemble(rc, tmp_path, earlier, _review(a5="**Must fix:** New. Fix it."),
                    "E1 | Withdrawn | 5 | Never happened.\nE2 | Fixed | - | ok")
    assert "- **E1 · Withdrawn** ·" in out
    assert "see question" not in out


@pytest.mark.parametrize("line", [
    "E1 | Withdrawn | - |",  # no reason
    "E1 | Withdrawn? | - | Maybe wrong.",  # unsure
    "E1 | Unsure | - | Could not tell.",
    "E1 | Withdrawn | 7 | Not a question.",
])
def test_unsure_or_invalid_withdrawal_keeps_the_must_fix_open(rc, tmp_path, earlier, line):
    out = _assemble(rc, tmp_path, earlier, _review(), f"{line}\nE2 | Fixed | - | ok")
    assert "- **E1 · Not re-checked** ·" in out
    assert "E1. **No backup**" in out
    assert "**Don't merge**: An earlier Must fix was not checked again" in out


# ────────────────────────────────────────────────────────────────────
# The previous comment could not be read: fail closed
# ────────────────────────────────────────────────────────────────────

@pytest.fixture
def no_earlier(rc, tmp_path: Path) -> Path:
    path, _ = _prepare(rc, tmp_path, "")  # what a failed lookup leaves
    return path


def test_failed_lookup_forces_dont_merge_and_says_so(rc, tmp_path, no_earlier):
    out = _assemble(rc, tmp_path, no_earlier, _review(), None, lookup_failed=True)
    assert "**Don't merge**: The earlier findings could not be checked again (see Earlier findings)." in out
    assert "**Merge**" not in out
    assert "#### Earlier findings\n\n" + rc.LOOKUP_FAILED_LINE in out


def test_failed_lookup_keeps_the_reviews_own_dont_merge(rc, tmp_path, no_earlier):
    out = _assemble(rc, tmp_path, no_earlier, _review("**Don't merge**: New problem."), None, lookup_failed=True)
    assert ("**Don't merge**: New problem. "
            "Also, the earlier findings could not be checked again (see Earlier findings).") in out


def test_failed_lookup_with_a_failed_review_still_says_so(rc, tmp_path, no_earlier):
    out = _assemble(rc, tmp_path, no_earlier, None, None, lookup_failed=True)
    assert out.startswith(f"{MARKER}\n{HEADING}\n\nThe review failed.")
    assert rc.LOOKUP_FAILED_LINE in out


def test_banner_on_the_kept_comment_flags_it_and_keeps_its_findings(rc, tmp_path):
    banner = rc.banner("abc123", "https://example.test/run")
    assert banner.startswith(rc.BANNER_START) and banner.rstrip().endswith(rc.BANNER_END)
    assert "**Don't merge**" in banner and "abc123" in banner and "(https://example.test/run)" in banner

    # The post job puts it under the marker and heading, replacing an older one.
    lines = PREVIOUS.splitlines()
    kept = "\n".join([*lines[:2], "", banner, *lines[2:]])
    _, before = _prepare(rc, tmp_path, PREVIOUS)
    _, after = _prepare(rc, tmp_path, kept)
    assert after == before  # the next round still finds every earlier finding
