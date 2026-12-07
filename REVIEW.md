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
The workflow adds an "Earlier findings" section and its details below your
comment (see the next part). Don't write that section yourself.

## Follow-up pass

This part is only for the CI workflow's second pass. The review above ignores
it, and never sees earlier reviews.

After the review above, the workflow takes the findings out of its previous
comment on the PR: the **Must fix:** and **Nice to have:** items of the six
answers, and the earlier findings that were still open (or not re-checked). It numbers them E1,
E2, ... A second pass then checks each one against the code as it is now.

**What the follow-up pass gets.** The PR head is checked out, with the same
`.claude-review/changes.diff` as the review. Also:

- `.claude-review/followup/earlier.md`: each earlier finding, with its id,
  its kind, its text for the owner and its details for the agent.
- `.claude-review/followup/new-review.md`: the new review of the current code.

**What it does.** For each earlier finding, decide only one thing: is it
**Fixed**, **Withdrawn** or **Still open** in the code as it is now?

- Read the code. Don't trust the PR description or the commit messages.
- Fixed: the problem no longer happens, with the proposed fix or another one.
- Withdrawn: the code shows that the finding was wrong from the start: the
  problem it describes never happened. Use it only when the code proves this.
  A problem that you think is small, or a fix that you don't like, is not
  wrong: say Still open.
- Still open: the problem still happens, even if only partly. If you can't
  tell, say Still open.
- Don't review anything else, and don't add findings.
- If the new review names the same problem under one of its six questions,
  give that question's number. Otherwise give `-`.

**What it answers.** Only these lines, nothing else: no heading, no other
text, no code fence. Exactly one line for each id, in id order:

```
E1 | Still open | - | <reason>
E2 | Fixed | - | <reason>
E3 | Still open | 5 | <reason>
E4 | Withdrawn | - | <reason>
```

- The fields are separated by ` | `. The second field is `Fixed`,
  `Withdrawn` or `Still open`. The third is a question number (1 to 6) or
  `-`; it is always `-` for Fixed and Withdrawn.
- The reason is one sentence that says what the code does now. For
  Withdrawn, it says why the finding was wrong. Write it for
  the owner, with the plain-language rules of the review above: ASD-STE100,
  at most 20 words, no code words (no file, function or variable names), and
  no markdown. Technical detail stays in the details for the agent.

**What the workflow does with it.** The workflow, not a model, does this:

- It adds an "Earlier findings" section after the six answers, one line for
  each earlier finding: `- **E1 · Still open** · **Nice to have:** <the
  finding as written before> _Check: <reason>_`.
- A finding that the new review names again is marked `Still open (see
  question N)`. It is not carried as an earlier finding, because the new
  answer N carries it. This happens only if answer N is at least as serious:
  an earlier Must fix is never carried by a new Nice to have.
- **Verdict:** an earlier **Must fix:** that is still open (or that could not
  be checked) makes the verdict **Don't merge**, whatever the review said. A
  fixed or withdrawn Must fix does not.
- **Carry forward:** each finding that is still open keeps its details for the
  agent, as entry `E<n>.` in the collapsed block, so the next round can check
  it again. A fixed or withdrawn finding is shown once, with its reason, then
  drops out.
- If the follow-up pass fails, or a finding has no valid line (missing, given
  twice, or in another format), that finding is marked `Not re-checked` and
  is carried forward as if still open.
- The follow-up pass is skipped when the previous comment has no findings, or
  when there is no previous comment.
- If the previous comment can't be read, that is not "no previous comment".
  The verdict is **Don't merge**, and Earlier findings says the findings were
  not checked again. If that comment exists, it is kept with its findings,
  and a **Don't merge** notice is put on top of it instead of the new review.
