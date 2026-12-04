# Reviewing a pull request

How memclaw PRs are reviewed. The Claude reviewer in CI
(`.github/workflows/claude-review.yml`) follows this file, and so should anyone
(person or agent) before opening a PR.

This review is about design: whether the change is the right one, shaped the
right way. Lint, tests, types and code shape (`code-shape check`) are CI's job,
so don't repeat them here.

## How to review

Review the whole PR as it stands, not only its latest commit. Read the code
around the change, not only the diff: most findings are about how the change
fits what's already there.

## The questions

1. **Does the PR make sense?** Is the problem real and stated? Is this the
   right change for it, at the right scope: not too much, not half a fix?
2. **Does it fit what's already there?** Does it extend an existing concept,
   tool, table or module, or add a parallel one next to it? Does each piece
   live in the module that owns that concept?
3. **Is it organized well?** Do names (modules, functions, tables, tools,
   settings) still say what the thing is after this change? Does each new
   abstraction or boundary earn its keep, or only pass calls along?
4. **Is it a one-time patch?** Special cases, flags, compat shims, copied
   logic, workarounds for a symptom, or leftovers of an old design, where a
   fix at the root would remove the need for them.
5. **Does it think about future changes?** Will the next likely change (a new
   file type, platform, backend, tool) be cheap, or touch many files? Is
   something hardcoded that will drift: names repeated in templates, prompts,
   docs or user-owned files? Do stored data and schemas upgrade cleanly, and
   what happens to an install that is already running?
6. **Could it be simpler or done better?** If there is a better design, say
   what it is in a sentence or two.

## The comment

Two parts: a short one for the PR's owner, then the details for the agent
that will make the changes.

**For the owner (on top).** They should know within ten seconds whether the
PR is ready and what is wrong with it, without reading the code.

- Start with a verdict: **Looks good**, **Minor changes** or **Rethink**.
- Then at most 5 findings, most important first, numbered. Each one is one
  or two plain sentences: what is wrong and why it matters, in terms of the
  product and the design. No file names, function or variable names, code,
  or line numbers.
- Only findings that matter to the design. No nitpicks, style, praise, or a
  summary of the diff. If nothing matters, say so in one line.

**For the agent (below, collapsed).** A `<details>` block with the summary
"Details for the agent", holding the same findings with the same numbers.
Each one: the files and lines involved, and the concrete steps to fix it.

**Every review stands alone.** Review the PR as it is now. Never refer to
earlier reviews, earlier commits' problems, or what changed since: the reader
may not have seen any of them.
