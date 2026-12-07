"""Build the Claude design review comment from its two passes.

Used by .github/workflows/claude-review.yml; the format is in REVIEW.md
("The comment" and "Follow-up pass"). No model output is trusted here:

  prepare PREVIOUS OUTDIR
      Take the findings out of our previous comment (its six answers and its
      "Earlier findings" lines that are still open), number them E1, E2, ...
      and write OUTDIR/earlier.json (for `assemble`) and OUTDIR/earlier.md
      (for the follow-up pass). Prints how many findings there are.

  assemble --earlier JSON [--review MD] [--followup TXT] ...
      Put the main review, the checked earlier findings and their details for
      the agent into one comment, on stdout. Forces **Don't merge** when an
      earlier Must fix is still open (or could not be checked again), or
      when the previous comment could not be read (--lookup-failed).

  banner --head SHA --run-url URL
      The notice the post job puts on top of the previous comment, which it
      keeps, when that comment could not be read.

Standard library only, so the workflow needs no install step.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

EARLIER_HEADING = "#### Earlier findings"
DETAILS_SUMMARY = "<summary>Details for the agent</summary>"
KINDS = ("Must fix", "Nice to have")
FIXED, WITHDRAWN = "Fixed", "Withdrawn"  # shown once, then dropped
OPEN, UNCHECKED = "Still open", "Not re-checked"  # carried forward
DONE = (FIXED, WITHDRAWN)
MAX_REASON = 200
# When the previous comment could not be fetched: fail closed.
LOOKUP_FAILED_LINE = (
    "- The previous review comment could not be read, so its findings were not checked again."
)
LOOKUP_FAILED_REASON = "The earlier findings could not be checked again (see Earlier findings)."
BANNER_START, BANNER_END = "<!-- claude-review-recheck-failed -->", "<!-- /claude-review-recheck-failed -->"

# "5. **Does it think about future changes?** **Must fix:** text"
ANSWER_RE = re.compile(r"^(\d+)\.\s.*?\*\*(Must fix|Nice to have):\*\*\s*(.+?)\s*$")
# "- **E2 · Still open** · **Nice to have:** text _Check: reason_"
# "- **E2 · Still open (see question 5)** · ..." is not carried: answer 5 is.
EARLIER_RE = re.compile(
    r"^- \*\*E\d+ · (Fixed|Withdrawn|Still open|Not re-checked)( \(see question \d\))?\*\*"
    r" · \*\*(Must fix|Nice to have):\*\* (.+?)(?: _Check: .*_)?\s*$"
)
DETAILS_ENTRY_RE = re.compile(r"^(E?\d+)\.\s+(.*)$")
FOLLOWUP_RE = re.compile(r"^E(\d+) \| (Fixed|Withdrawn|Still open) \| ([1-6]|-) \| (.+)$")
VERDICT_RE = re.compile(r"^\*\*(Merge|Don't merge)\*\*:?\s*(.*)$")


@dataclass
class Finding:
    id: str
    kind: str
    text: str
    details: str


@dataclass
class Check:
    status: str
    same_as: int | None = None
    reason: str = ""


# --- reading a comment -------------------------------------------------------


def split_details(text: str) -> tuple[str, str]:
    """(everything outside the details block, the block's inside)."""
    lines = text.splitlines()
    start = next((i for i, x in enumerate(lines) if x.strip() == "<details>"), None)
    if start is None:
        return text, ""
    end = next(
        (i for i in range(len(lines) - 1, start, -1) if lines[i].strip() == "</details>"),
        len(lines),
    )
    inside = [x for x in lines[start + 1 : end] if not x.strip().startswith("<summary>")]
    outside = lines[:start] + lines[end + 1 :]
    return "\n".join(outside), "\n".join(inside)


def details_entries(inside: str, keys: set[str]) -> dict[str, str]:
    """Details entries by their number ("5", "E2"). A line that starts with a
    number but names no finding stays part of the entry before it."""
    entries: dict[str, list[str]] = {}
    current: list[str] | None = None
    for line in inside.splitlines():
        m = DETAILS_ENTRY_RE.match(line)
        if m and m.group(1) in keys and m.group(1) not in entries:
            current = entries[m.group(1)] = [m.group(2)]
        elif current is not None:
            current.append(line)
    return {k: "\n".join(v).strip() for k, v in entries.items()}


def extract_findings(previous: str) -> list[Finding]:
    """The findings of our previous comment that still need a check: its own
    answers' findings, then its earlier findings that are not fixed or withdrawn."""
    outside, inside = split_details(previous)
    answers_part, _, earlier_part = outside.partition(EARLIER_HEADING)
    raw: list[tuple[str, str, str]] = []  # (details key, kind, text)
    for line in answers_part.splitlines():
        if m := ANSWER_RE.match(line):
            raw.append((m.group(1), m.group(2), m.group(3)))
    for line in earlier_part.splitlines():
        m = EARLIER_RE.match(line)
        if m and m.group(1) not in DONE and not m.group(2):
            key = line.split("·")[0].removeprefix("- **").strip()
            raw.append((key, m.group(3), m.group(4)))
    details = details_entries(inside, {key for key, _, _ in raw})
    return [
        Finding(f"E{n}", kind, text, details.get(key, ""))
        for n, (key, kind, text) in enumerate(raw, start=1)
    ]


def earlier_markdown(findings: list[Finding]) -> str:
    parts = ["# Earlier findings to check again", ""]
    for f in findings:
        parts += [f"## {f.id}", "", f"Kind: {f.kind}", "", f"Finding: {f.text}", ""]
        parts += ["Details for the agent:", "", f.details or "(none were written)", ""]
    return "\n".join(parts)


# --- the follow-up pass's answer ---------------------------------------------


def clean_reason(reason: str) -> str:
    """One plain sentence: no markup that could break our own line format."""
    reason = re.sub(r"[`*_|<>]", "", reason).strip()
    if len(reason) > MAX_REASON:
        reason = reason[: MAX_REASON - 3].rstrip() + "..."
    return reason


def parse_followup(text: str, ids: list[str]) -> tuple[dict[str, Check], list[str]]:
    """Checks by finding id, and warnings. A finding without exactly one valid
    line is "Not re-checked"."""
    seen: dict[str, list[Check]] = {}
    warnings: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("```"):
            continue
        m = FOLLOWUP_RE.match(line)
        if not m:
            warnings.append(f"follow-up line not understood: {line[:120]}")
            continue
        fid, status = f"E{m.group(1)}", m.group(2)
        same_as = int(m.group(3)) if m.group(3) != "-" and status == OPEN else None
        seen.setdefault(fid, []).append(Check(status, same_as, clean_reason(m.group(4))))
    checks: dict[str, Check] = {}
    for fid in ids:
        got = seen.get(fid, [])
        if len(got) == 1 and got[0].reason:
            checks[fid] = got[0]
        else:
            warnings.append(f"{fid}: {len(got)} valid follow-up lines, so it is not re-checked")
            checks[fid] = Check(UNCHECKED)
    if extra := sorted(set(seen) - set(ids)):
        warnings.append(f"follow-up named unknown findings: {', '.join(extra)}")
    return checks, warnings


# --- writing the comment -----------------------------------------------------


def answer_kinds(review_outside: str) -> dict[int, str]:
    """The new review's findings: question number -> kind."""
    kinds: dict[int, str] = {}
    for line in review_outside.splitlines():
        if m := ANSWER_RE.match(line):
            kinds[int(m.group(1))] = m.group(2)
    return kinds


def dedupe(findings: list[Finding], checks: dict[str, Check], kinds: dict[int, str]) -> None:
    """Keep "same as question N" only when answer N exists and is at least as
    serious; else the earlier finding is carried on its own."""
    for f in findings:
        c = checks[f.id]
        new_kind = kinds.get(c.same_as) if c.same_as else None
        if new_kind is None or (f.kind == "Must fix" and new_kind != "Must fix"):
            c.same_as = None


def earlier_line(f: Finding, c: Check) -> str:
    status = f"{c.status} (see question {c.same_as})" if c.same_as else c.status
    line = f"- **{f.id} · {status}** · **{f.kind}:** {f.text}"
    return f"{line} _Check: {c.reason}_" if c.reason else line


def carried(f: Finding, c: Check) -> bool:
    return c.status not in DONE and c.same_as is None


def force_verdict(owner: str, reason: str) -> str:
    """Rewrite the verdict line to **Don't merge** with `reason`."""
    lines = owner.splitlines()
    for i, line in enumerate(lines):
        if m := VERDICT_RE.match(line.strip()):
            if m.group(1) == "Merge":
                lines[i] = f"**Don't merge**: {reason}"
            else:
                lines[i] = f"{line.rstrip()} Also, {reason[0].lower()}{reason[1:]}"
            return "\n".join(lines)
    # No verdict line: put one after the first paragraph.
    blank = next((i for i, x in enumerate(lines) if i and not x.strip()), len(lines))
    return "\n".join(lines[:blank] + ["", f"**Don't merge**: {reason}"] + lines[blank:])


def verdict_reason(findings: list[Finding], checks: dict[str, Check]) -> str | None:
    must = [checks[f.id].status for f in findings if f.kind == "Must fix"]
    if OPEN in must:
        return "An earlier Must fix is still open (see Earlier findings)."
    if UNCHECKED in must:
        return "An earlier Must fix was not checked again (see Earlier findings)."
    return None


def details_block(review_inside: str, entries: list[str]) -> list[str]:
    body = [x for x in [review_inside.strip(), *entries] if x]
    if not body:
        return []
    return ["<details>", DETAILS_SUMMARY, "", "\n\n".join(body), "", "</details>", ""]


def clean_review(review: str, drop: set[str]) -> str:
    """The main review without lines only the workflow may write."""
    return "\n".join(x for x in review.splitlines() if x.strip() not in drop).strip()


def earlier_section(findings: list[Finding], checks: dict[str, Check], *, lookup_failed: bool) -> list[str]:
    lines = [earlier_line(f, checks[f.id]) for f in findings]
    if lookup_failed:
        lines.append(LOOKUP_FAILED_LINE)
    return [EARLIER_HEADING, "", *lines, ""] if lines else []


def banner(head: str, run_url: str) -> str:
    """Put on top of the previous comment when it could not be read: that
    comment is kept, findings and all, and says that this round failed."""
    return "\n".join([
        BANNER_START,
        f"> **Don't merge**: The review of {head} could not read this comment, so it could"
        " not check the earlier findings below again. This comment is kept as it was until"
        f" a review succeeds. See [the run]({run_url}).",
        BANNER_END,
    ]) + "\n"


def assemble(args: argparse.Namespace) -> str:
    data = json.loads(Path(args.earlier).read_text()) if args.earlier else []
    findings = [Finding(**d) for d in data]
    ids = [f.id for f in findings]
    review = Path(args.review).read_text() if args.review else ""
    review = clean_review(review, {args.marker, args.heading, EARLIER_HEADING})
    followup = Path(args.followup).read_text() if args.followup else ""
    if review and followup.strip():
        checks, warnings = parse_followup(followup, ids)
    else:
        checks, warnings = {i: Check(UNCHECKED) for i in ids}, []
    for w in warnings:
        print(f"::warning::{w}", file=sys.stderr)

    if review:
        owner, inside = split_details(review)
        dedupe(findings, checks, answer_kinds(owner))
        reason = verdict_reason(findings, checks)
        if reason := reason or (LOOKUP_FAILED_REASON if args.lookup_failed else None):
            owner = force_verdict(owner.strip(), reason)
        footer = args.footer
    else:
        owner, inside, footer = args.failed, "", ""

    out = [args.marker, args.heading, "", owner.strip(), ""]
    out += earlier_section(findings, checks, lookup_failed=args.lookup_failed)
    carry = [
        f"{f.id}. {f.details or 'No details were written for this finding.'}"
        for f in findings
        if carried(f, checks[f.id])
    ]
    out += details_block(inside, carry)
    if footer:
        out.append(footer)
    return "\n".join(out).rstrip() + "\n"


def prepare(args: argparse.Namespace) -> None:
    previous = Path(args.previous).read_text() if Path(args.previous).is_file() else ""
    findings = extract_findings(previous)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "earlier.json").write_text(json.dumps([asdict(f) for f in findings], indent=2))
    (out / "earlier.md").write_text(earlier_markdown(findings))
    sys.stdout.write(f"{len(findings)}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("previous")
    p.add_argument("outdir")
    a = sub.add_parser("assemble")
    a.add_argument("--earlier", default="", help="earlier.json from prepare")
    a.add_argument("--review", default="", help="the main review; empty if it failed")
    a.add_argument("--followup", default="", help="the follow-up pass's answer")
    a.add_argument("--marker", required=True)
    a.add_argument("--heading", required=True)
    a.add_argument("--footer", default="")
    a.add_argument("--failed", required=True, help="text when the main review failed")
    a.add_argument("--lookup-failed", action="store_true", help="the previous comment could not be read")
    b = sub.add_parser("banner")
    b.add_argument("--head", required=True)
    b.add_argument("--run-url", required=True)
    args = parser.parse_args()
    if args.cmd == "prepare":
        prepare(args)
    elif args.cmd == "banner":
        sys.stdout.write(banner(args.head, args.run_url))
    else:
        sys.stdout.write(assemble(args))


if __name__ == "__main__":
    main()
