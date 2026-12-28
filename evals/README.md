# Embedding model eval

Which embedding model finds the right note? Every model goes through Memclaw's
own index and search (`embeddings.py`), on the same questions. Run 2026-12-25 on
an M1 Mac mini.

- **public:** [Belebele](https://huggingface.co/datasets/facebook/belebele), 900
  questions over 488 passages, translated by people into every language. Serbian
  is in Cyrillic there; "Serbian" below is the same text in Latin script.
- **long notes:** the same passages, four unrelated ones run together in one entry (about
  300 words, one vector). A hard case, not a usual day: Memclaw gives each entry its own vector.
- **memories:** 40 short made-up notes (`notes.json`), asked about in other words.
  Written before any model was scored. A small set.

Memclaw's search (embeddings + keywords): the right note **first / in the first
five**, in %. "+" and "-": better or worse than OpenAI by more than chance (95%
bootstrap over the notes, for that number).

| | e5-small | OpenAI | bge-m3 |
|---|---|---|---|
| public: English | 94 / 98 | 95 / 98 | 94 / 99+ |
| public: Serbian | 79- / 90- | 85 / 95 | 90+ / 98+ |
| public: Serbian, Cyrillic | 86+ / 94+ | 76 / 89 | 89+ / 97+ |
| public: Serbian question, English notes | 59- / 78- | 74 / 89 | 85+ / 95+ |
| public: English question, Serbian notes | 77- / 91- | 86 / 97 | 85 / 96 |
| public, long notes: English | 76+ / 89 | 72 / 91 | 75+ / 88- |
| public, long notes: Serbian | 53+ / 75+ | 45 / 69 | 67+ / 83+ |
| memories: English | 57- / 88- | 82 / 100 | 70 / 98 |
| memories: Serbian | 40- / 90 | 72 / 90 | 85 / 100+ |
| memories: Serbian question, English notes | 42- / 75- | 80 / 92 | 82 / 100 |
| memories: English question, Serbian notes | 57- / 85- | 85 / 100 | 78 / 95 |
| Download | 487 MB | none | 587 MB |
| Time to embed a question | 7 ms | 170 ms | 21 ms |

bge-m3 is the int8 file of `Xenova/bge-m3` (MIT), as Memclaw runs it
(`memclaw/local_models.py`); OpenAI is `text-embedding-3-small`; e5-small is
`multilingual-e5-small`, the local model before this eval, here reading the first
512 tokens of a text. (Memclaw averaged the parts of a longer one, which was worse:
37 / 56 on the long Serbian notes.)

Memclaw embeds one text at a time. In batches, the int8 model gives a text a slightly
different vector depending on what is next to it: that moved bge-m3's numbers by a
point on the public searches and by up to 7 on the 40 memories. The int8 models below
were run in batches of 8.

Other local models (`candidates.py`), on six of the searches. They read a text only up
to their limit, which matters for minilm: 128 tokens, so it misses the end of long passages.

| | minilm | embeddinggemma-300m-int8 | e5-base-int8 |
|---|---|---|---|
| public: Serbian | 76- / 89- | 82 / 92- | 83 / 93- |
| public: Serbian question, English notes | 68- / 84- | 71 / 86- | 65- / 81- |
| memories: English | 62- / 88- | 82 / 100 | 65- / 98 |
| memories: Serbian | 68 / 85 | 52- / 85 | 45- / 78- |
| memories: Serbian question, English notes | 75 / 90 | 55- / 90 | 55- / 85 |
| memories: English question, Serbian notes | 65- / 90- | 75 / 98 | 60- / 100 |

## Run it

From the repo's root:

```bash
export OPENAI_API_KEY=...
python -m evals.embeddings run openai out
python -m evals.embeddings run bge-m3 out        # about 10 minutes
python -m evals.embeddings run e5-small out      # or another candidate; about 6 minutes
python -m evals.embeddings report out            # compares with openai
```
