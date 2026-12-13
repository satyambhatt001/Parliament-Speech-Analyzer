# Parliament Speech Analyser 

An end-to-end data project on Lok Sabha debates: **scrape → store → analyse → model → dashboard**.

Data comes from the public REST API behind the Parliament Digital Library
(`elibrary.sansad.in`, a DSpace 7 server). Each debate record already carries the
participating MPs, date, Lok Sabha and session number, debate type and subject keywords,
so we get "who took part in what" without parsing a single PDF.

## Architecture

```
Sansad API ──► fetch_metadata.py ──► data/raw/*.jsonl ──► db/load.py ──► PostgreSQL
     │                                                                     ▲
     └──────► download_pdfs.py ──► data/pdfs/*.pdf ──► (Phase 3) speech extraction
                                                              │
                                     (Phase 4) BERTopic + sentiment ──► Streamlit dashboard
```

## Quick start

```bash
# 1. Set up
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
docker compose up -d                                   # starts Postgres with the schema

# 2. Smoke test (2 pages = 200 debates, ~5 seconds)
python -m src.ingest.fetch_metadata --lok-sabha 17 --max-pages 2

# 3. Full 17th Lok Sabha metadata (resumable: stop and re-run any time)
python -m src.ingest.fetch_metadata --lok-sabha 17

# 4. Load into Postgres
python -m src.db.load data/raw/ls17_debates.jsonl

# 5. Grab some PDFs for Phase 3 (start small)
python -m src.ingest.download_pdfs data/raw/ls17_debates.jsonl --limit 50
python -m src.db.load data/raw/ls17_debates.jsonl     # re-run to register the PDFs

# 6. Phase 2: party, state and constituency for every MP
python -m src.ingest.fetch_members      # official directory from sansad.in (1 request)
python -m src.db.link_members           # match debate names to it, fill members.party/state

# 7. Phase 3: speech text, split by speaker
python -m src.ingest.fetch_texts data/raw/ls17_debates.jsonl --types bills --limit 20   # try 20 first
python -m src.db.load_speeches
python -m src.ingest.fetch_texts data/raw/ls17_debates.jsonl --types bills              # then the rest

# 8. Phase 4: topics across Hindi and English
python -m src.nlp.topics embed     # passages + multilingual embeddings (cached in data/models/)
python -m src.nlp.topics fit       # BERTopic -> topics, passages tables; charts in data/models/

# 9. Findings: name the topics, compare parties, states, years, women and men MPs
python -m src.analysis.findings    # writes data/findings/summary.md and CSVs

# Tests
python -m pytest -q
```

### Topics (Phase 4)

More than half of the speech text is Hindi, so an English-only model would miss most of
the debate. Speeches are cut into ~150-word passages (at most 12 per speech, spread across
it, so a few very long speeches or OCR merges can't dominate) and embedded with
`paraphrase-multilingual-MiniLM-L12-v2`, which places Hindi and English text on the same
subject close together. BERTopic then clusters the passages (UMAP + HDBSCAN) and describes
each cluster with c-TF-IDF.

Three details that matter for Hindi:
- BERTopic's default `language="english"` deletes every non-Latin character before counting
  words; we set `language="multilingual"`.
- scikit-learn's default token pattern splits Devanagari words at each vowel sign
  ("सरकार" -> "सरक" + "र"); `src/nlp/textproc.py` tokenises Devanagari and Latin runs instead,
  with Hindi, English and parliamentary-procedure stop words.
- Topic labels take top words from both scripts, so neither language hides the other.

Each speech gets the topic that most of its words fall in.

`src/analysis/findings.py` gives topics readable names from `data/manual/topic_names.csv` (with
check words, so a refitted model is never mislabelled), sets aside procedural topics, and
compares groups by **lift**: a party's share of its words on a topic divided by the whole
House's share. Groups under 50,000 words are skipped so a handful of speeches can't produce
chance results. Output: `data/findings/summary.md` plus CSVs for parties, states, years and
gender. `data/models/topic_words.html`
and `topic_map.html` are interactive charts of the result.

### Speech text (Phase 3)

The library stores an extracted-text copy of every debate next to the PDF. It is ~200x smaller
(a Budget debate: 258 MB PDF, 1.25 MB text), so we download that instead of parsing PDFs.
`--types` picks what to fetch: `bills` (legislation, Budget, Rule 193 discussions, the Motion of
Thanks: the substantive debates), `mentions` (Special Mentions, Rule 377), `statements`, or `all`.
At two polite requests per debate, `all` takes several hours, so grow into it.

`src/nlp/segment.py` cleans the OCR text (page footers, print stamps, time markers, interruption
notes) and splits it at speaker labels in both scripts:

```
SHRI BHARTRUHARI MAHTAB (CUTTACK): ...
श्री रामप्रीत मंडल (झंझारपुर): ...
THE MINISTER OF STATE IN THE MINISTRY OF FINANCE ... (SHRI ANURAG SINGH THAKUR): ...
HON. CHAIRPERSON: ...
```

It keeps the record's own markers: `*` = speech laid on the table, `#` = translated, plus the
time and who was in the Chair. `src/nlp/attribute.py` then decides who spoke by matching the
label against *that debate's* member list, comparing constituency and name through a
script-neutral consonant skeleton (`झंझारपुर` and `Jhanjharpur` both become `j n j r p r`).
Speakers missing from the list (often ministers) get a second, stricter try against all MPs.
Labels that still can't be placed are listed in `data/reports/unattributed_speakers.csv`.

Known limits: the text is OCR, so expect misspellings; Hindi and English speeches are kept in
their original language (the `language` column says which).

### Linking MPs to the official directory (Phase 2)

Debate records and the official member list spell names differently (`A. Raja` vs `Raja A`,
`S. Jagathratchakan` vs `Dr. S Jagathratchakan`). `src/ingest/match.py` matches them in order of
confidence: manual alias → exact token match → ignoring initials → subset of words → fuzzy
(score ≥ 84 and 8 points clear of the runner-up). Initials must not contradict each other, and
ambiguous names are left unmatched rather than guessed. Each match is stored with its method
and score so it can be audited.

Unmatched names go to `data/reports/unmatched_members.csv`. Review them and add rows to
`data/manual/member_aliases.csv` (`debate_name,mpsno,note`), then re-run `link_members`.
Instead of a number, the mpsno column also takes:

| Code | Meaning |
|---|---|
| `RS` | Rajya Sabha minister answering in the Lok Sabha (not a Lok Sabha member) |
| `OFFICIAL` | Secretary-General or other staff |
| `EXCLUDE` | Reviewed: never link this name (blocks a wrong automatic match) |

Coverage is reported over Lok Sabha MPs only; RS ministers and officials are counted separately.

**Known limitation:** the directory stores each MP's party as of their *latest* term, so an MP who
switched parties after 2024 shows their new party. This affects a small number of MPs.

Only public profile fields are kept from the directory; phone numbers, emails and addresses
are dropped at download time.

Useful flags: `--session III`, `--debate-type "GOVERNMENT BILLS"`, `--questions`
(Part 1: Question Hour instead of debates).

## First queries to try

```sql
-- Most active MPs in the 17th Lok Sabha
SELECT name, debates_participated FROM member_activity
WHERE lok_sabha = 17 ORDER BY debates_participated DESC LIMIT 20;

-- Which parties take part most per MP (Phase 2)
SELECT * FROM party_activity WHERE lok_sabha = 17 AND mps_active >= 5 ORDER BY per_mp DESC;

-- What each state's MPs raise most (Phase 2)
SELECT state, term, mentions FROM (
  SELECT *, RANK() OVER (PARTITION BY state ORDER BY mentions DESC) r FROM state_topics) t
WHERE r = 1 ORDER BY mentions DESC;

-- Who actually spoke the most words (Phase 3)
SELECT m.name, m.party_short, COUNT(*) AS speeches, SUM(s.word_count) AS words
FROM speeches s JOIN members m USING (member_id)
GROUP BY 1, 2 ORDER BY words DESC LIMIT 20;

-- Topics each party talks about most (Phase 4)
SELECT party_short, label, words FROM (
  SELECT *, RANK() OVER (PARTITION BY party_short ORDER BY words DESC) r FROM topic_words_by_party) t
WHERE r <= 3 AND party_short IN ('BJP','INC','DMK','AITC') ORDER BY party_short, words DESC;

-- What Parliament spent its time on
SELECT debate_type, COUNT(*) FROM debates GROUP BY 1 ORDER BY 2 DESC;

-- Rising topics by year
SELECT EXTRACT(YEAR FROM d.debate_date) AS yr, k.term, COUNT(*) AS n
FROM debate_keywords dk JOIN keywords k USING (keyword_id) JOIN debates d USING (debate_id)
GROUP BY 1, 2 ORDER BY 1, 3 DESC;
```

## Schema

| Table | What it holds |
|---|---|
| `debates` | One row per debate item: title, date, Lok Sabha, session, type |
| `members` | Names as they appear in debates, linked to `mp_directory` with party, state, match method |
| `mp_directory` | Official Lok Sabha member list (sansad.in), all MPs since 1952 |
| `debate_members` | Who took part in which debate |
| `keywords`, `debate_keywords` | Subject tags from the Lok Sabha indexers |
| `documents` | Downloaded PDFs |
| `speeches` | One row per speech turn: speaker, MP, language, words, laid/translated flags, time, chair |
| `topics`, `passages` | Topic of each ~150-word passage, and each topic's top words |
| `member_activity` (view) | Per-MP participation summary |
| `party_activity`, `state_topics` (views) | Participation per party; topics raised per state |
| `topic_words_by_party` / `_by_year` / `_by_state` (views) | Words spoken on each topic |

## Roadmap

- [x] **Phase 1:** API client, metadata ingest, Postgres schema, loader, tests
- [x] **Phase 2a:** official MP directory, name matching, party/state/constituency on every MP
- [ ] **Phase 2b:** Airflow/Prefect DAG for incremental runs
- [x] **Phase 3:** debate text download, bilingual speech splitting, speaker attribution
- [x] **Phase 4a:** bilingual topic model (multilingual embeddings + BERTopic)
- [ ] **Phase 4b:** sentiment/tone, MP similarity map, "promise vs action" tracker
- [ ] **Phase 5:** Streamlit dashboard and write-up of key findings

## Notes

- Requests are throttled to 1/second with retries and back-off. Please keep it that way;
  it is a government server.
- Older debates (pre-2000s) are often scanned images and need OCR (Tesseract).
