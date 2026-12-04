# Reviewing a pull request

How memclaw PRs are reviewed. The Claude reviewer in CI
(`.github/workflows/claude-review.yml`) follows this file, and so should anyone
(person or agent) before opening a PR.

This review is about design: whether the change is the right one, shaped the
right way. Lint, tests, types and code shape (`code-shape check`) are CI's job,
so don't repeat them here.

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

Short and focused. A reader should know within ten seconds whether the PR is
ready and what to change.

- Start with a verdict: **Looks good**, **Minor changes** or **Rethink**.
- Then at most 5 findings, most important first. Each one: what is wrong,
  where (file or concept), and what to do instead, in 1–3 sentences.
- Only findings that matter to the design. No nitpicks, style, praise, or a
  summary of the diff. If nothing matters, say so in one line.
- On a re-review after new commits, mark earlier findings that are now fixed
  (✅) in one line each, and drop them next time.
