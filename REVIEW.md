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
that will make the changes. Start the comment with the sentence on what the
PR does: no greeting, no "here is the review", no heading.

**For the owner (on top).** The owner must understand it in ten seconds,
without reading the code. Use exactly this shape:

```
<one plain sentence that says what the PR does>

**Merge** or **Don't merge**: <the main reason, one short sentence>

1. **Does the PR make sense?** <answer>
2. **Does it fit what's already there?** <answer>
3. **Is it organized well?** <answer>
4. **Is it a one-time patch?** <answer>
5. **Does it think about future changes?** <answer>
6. **Could it be simpler or done better?** <answer>
```

- The first line says what the PR does, in one plain sentence. It
  describes the change; it doesn't judge it.
- The verdict is one line. **Don't merge** if at least one answer has a
  **Must fix:**. Otherwise **Merge**, even with **Nice to have:** items.
- Answer all six questions, in this order. Never skip one, and never add
  other sections.
- Each answer is one line: one or two short sentences. Start with a direct
  answer ("Yes.", "No.", "Partly."). If nothing is wrong, stop there or add
  a few words of reason.
- If something is wrong, start the answer with **Must fix:** or
  **Nice to have:**. Say what goes wrong for the owner or for users, then the
  fix in a few words. Put each problem under the question it fits best, and
  name it only once.
- Only problems that matter. No nitpicks, style, praise or a list of the
  changes.
- No code words: no file, function, variable or table names, and no
  developer terms such as "module", "lifecycle", "config setup",
  "abstraction" or "migration". Say what happens instead.
- Write in ASD-STE100 Simplified Technical English: at most 20 words in a
  sentence, active voice, one idea in a sentence, common words, and one
  meaning for each word.

Example answer:

> 5. **Does it think about future changes?** **Must fix:** If the automatic
> cleanup of the instructions file goes wrong, the user's own instructions
> are lost. Keep a backup copy first.

**For the agent (below, collapsed).** Only if an answer has a **Must fix:**
or **Nice to have:**: a `<details>` block with the summary "Details for the
agent". One entry for each problem, numbered with the same number as its
question. Each one: the files and lines involved, and the concrete steps to
fix it. This part is technical; the plain-language rules above don't apply
to it.

**Every review stands alone.** Review the PR as it is now. Never refer to
earlier reviews, earlier commits' problems, or what changed since: the reader
may not have seen any of them.
