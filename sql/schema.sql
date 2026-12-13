-- Parliament Speech Analyser: core schema (PostgreSQL)
-- Phase 1 tables hold metadata; `speeches` is filled in Phase 3 from the PDFs.

CREATE TABLE IF NOT EXISTS members (
    member_id    SERIAL PRIMARY KEY,
    name         TEXT NOT NULL UNIQUE,
    party        TEXT,              -- joined later from TCPD / Lok Dhaba data
    state        TEXT,
    constituency TEXT
);

CREATE TABLE IF NOT EXISTS debates (
    debate_id     UUID PRIMARY KEY,           -- DSpace item uuid
    handle        TEXT,
    title         TEXT NOT NULL,
    debate_date   DATE,
    lok_sabha     SMALLINT,
    session       SMALLINT,
    session_raw   TEXT,
    category      TEXT,                       -- Part 1 (Q&A) / Part 2 (debates)
    debate_type   TEXT,                       -- e.g. GOVERNMENT BILLS, BUDGET (GENERAL)
    question_type TEXT,                       -- Starred / Unstarred (Part 1 only)
    ministry      TEXT,
    language      TEXT,
    source_uri    TEXT,
    last_modified TIMESTAMPTZ,
    ingested_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS debate_members (
    debate_id UUID REFERENCES debates(debate_id) ON DELETE CASCADE,
    member_id INT  REFERENCES members(member_id),
    position  SMALLINT,                       -- order listed in the record
    PRIMARY KEY (debate_id, member_id)
);

CREATE TABLE IF NOT EXISTS keywords (
    keyword_id SERIAL PRIMARY KEY,
    term       TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS debate_keywords (
    debate_id  UUID REFERENCES debates(debate_id) ON DELETE CASCADE,
    keyword_id INT  REFERENCES keywords(keyword_id),
    PRIMARY KEY (debate_id, keyword_id)
);

CREATE TABLE IF NOT EXISTS documents (
    debate_id     UUID PRIMARY KEY REFERENCES debates(debate_id) ON DELETE CASCADE,
    file_name     TEXT NOT NULL,
    bytes         BIGINT,
    downloaded_at TIMESTAMPTZ
);

-- Phase 3: one row per speech turn, extracted from the PDF text.
CREATE TABLE IF NOT EXISTS speeches (
    speech_id   BIGSERIAL PRIMARY KEY,
    debate_id   UUID REFERENCES debates(debate_id) ON DELETE CASCADE,
    member_id   INT  REFERENCES members(member_id),
    speaker_raw TEXT,
    seq         INT,
    text        TEXT NOT NULL,
    word_count  INT,
    sentiment   REAL,                         -- Phase 4
    topic_id    INT                           -- Phase 4 (BERTopic)
);

-- Phase 2: official member directory from sansad.in/api_ls/member
CREATE TABLE IF NOT EXISTS mp_directory (
    mpsno         INT PRIMARY KEY,
    name          TEXT NOT NULL,
    gender        TEXT,
    party         TEXT,          -- party as of the MP's latest term
    party_short   TEXT,
    state         TEXT,
    constituency  TEXT,
    reserved      TEXT,          -- SC / ST reserved seat
    lok_sabhas    SMALLINT[],
    terms         SMALLINT,
    status        TEXT,
    qualification TEXT,
    profession    TEXT
);

ALTER TABLE members ADD COLUMN IF NOT EXISTS mpsno        INT REFERENCES mp_directory(mpsno);
ALTER TABLE members ADD COLUMN IF NOT EXISTS party_short  TEXT;
ALTER TABLE members ADD COLUMN IF NOT EXISTS gender       TEXT;
ALTER TABLE members ADD COLUMN IF NOT EXISTS match_method TEXT;   -- alias/exact/no_initials/subset/fuzzy
ALTER TABLE members ADD COLUMN IF NOT EXISTS match_score  REAL;

-- Phase 3: details from splitting the debate text into speeches
ALTER TABLE speeches ADD COLUMN IF NOT EXISTS role           TEXT;     -- member / minister / chair
ALTER TABLE speeches ADD COLUMN IF NOT EXISTS name_raw       TEXT;
ALTER TABLE speeches ADD COLUMN IF NOT EXISTS constituency_raw TEXT;
ALTER TABLE speeches ADD COLUMN IF NOT EXISTS language       TEXT;     -- en / hi / mixed
ALTER TABLE speeches ADD COLUMN IF NOT EXISTS laid_on_table  BOOLEAN;  -- '*' in the record
ALTER TABLE speeches ADD COLUMN IF NOT EXISTS translated     BOOLEAN;  -- '#' in the record
ALTER TABLE speeches ADD COLUMN IF NOT EXISTS time_marker    TEXT;
ALTER TABLE speeches ADD COLUMN IF NOT EXISTS chair          TEXT;
ALTER TABLE speeches ADD COLUMN IF NOT EXISTS interruptions  SMALLINT;
ALTER TABLE speeches ADD COLUMN IF NOT EXISTS match_method   TEXT;     -- constituency / name / global
ALTER TABLE speeches ADD COLUMN IF NOT EXISTS match_score    REAL;
CREATE INDEX IF NOT EXISTS idx_speech_debate ON speeches (debate_id);

-- Phase 4: topics found by BERTopic over ~150-word passages of speeches
CREATE TABLE IF NOT EXISTS topics (
    topic_id   INT PRIMARY KEY,      -- -1 = outliers (no clear topic)
    label      TEXT,                 -- first top words; rename by hand once you've read them
    top_words  TEXT[],
    n_passages INT
);
CREATE TABLE IF NOT EXISTS passages (
    speech_id BIGINT REFERENCES speeches(speech_id) ON DELETE CASCADE,
    idx       SMALLINT,
    words     INT,
    topic_id  INT,
    PRIMARY KEY (speech_id, idx)
);
CREATE INDEX IF NOT EXISTS idx_passage_topic ON passages (topic_id);
ALTER TABLE topics ADD COLUMN IF NOT EXISTS name TEXT;   -- readable name from data/manual/topic_names.csv
ALTER TABLE topics ADD COLUMN IF NOT EXISTS kind TEXT;   -- policy / procedural

CREATE INDEX IF NOT EXISTS idx_debates_date ON debates (debate_date);
CREATE INDEX IF NOT EXISTS idx_debates_type ON debates (debate_type);
CREATE INDEX IF NOT EXISTS idx_dm_member    ON debate_members (member_id);
CREATE INDEX IF NOT EXISTS idx_speech_member ON speeches (member_id);

-- Handy view for the dashboard: how active each MP is.
CREATE OR REPLACE VIEW member_activity AS
SELECT m.member_id,
       m.name,
       m.party,
       d.lok_sabha,
       COUNT(*)                         AS debates_participated,
       COUNT(DISTINCT d.debate_type)    AS debate_types,
       MIN(d.debate_date)               AS first_seen,
       MAX(d.debate_date)               AS last_seen
FROM members m
JOIN debate_members dm USING (member_id)
JOIN debates d USING (debate_id)
GROUP BY m.member_id, m.name, m.party, d.lok_sabha;

-- Phase 2 views
CREATE OR REPLACE VIEW party_activity AS
SELECT m.party_short,
       d.lok_sabha,
       COUNT(DISTINCT m.member_id)                                   AS mps_active,
       COUNT(*)                                                      AS participations,
       ROUND(COUNT(*)::numeric / COUNT(DISTINCT m.member_id), 1)     AS per_mp
FROM members m
JOIN debate_members dm USING (member_id)
JOIN debates d USING (debate_id)
WHERE m.party_short IS NOT NULL
GROUP BY m.party_short, d.lok_sabha;

CREATE OR REPLACE VIEW state_topics AS
SELECT m.state, k.term, COUNT(*) AS mentions
FROM members m
JOIN debate_members dm USING (member_id)
JOIN debate_keywords dk USING (debate_id)
JOIN keywords k USING (keyword_id)
WHERE m.state IS NOT NULL
GROUP BY m.state, k.term;

-- Phase 4 views: who talks about what, and when (measured in words of speech).
CREATE OR REPLACE VIEW topic_words_by_party AS
SELECT m.party_short, t.topic_id, t.label, SUM(p.words) AS words
FROM passages p
JOIN speeches s USING (speech_id)
JOIN members m USING (member_id)
JOIN topics t ON t.topic_id = p.topic_id
WHERE t.topic_id <> -1 AND m.party_short IS NOT NULL
GROUP BY m.party_short, t.topic_id, t.label;

CREATE OR REPLACE VIEW topic_words_by_year AS
SELECT EXTRACT(YEAR FROM d.debate_date)::int AS year, t.topic_id, t.label, SUM(p.words) AS words
FROM passages p
JOIN speeches s USING (speech_id)
JOIN debates d USING (debate_id)
JOIN topics t ON t.topic_id = p.topic_id
WHERE t.topic_id <> -1
GROUP BY 1, t.topic_id, t.label;

CREATE OR REPLACE VIEW topic_words_by_state AS
SELECT m.state, t.topic_id, t.label, SUM(p.words) AS words
FROM passages p
JOIN speeches s USING (speech_id)
JOIN members m USING (member_id)
JOIN topics t ON t.topic_id = p.topic_id
WHERE t.topic_id <> -1 AND m.state IS NOT NULL
GROUP BY m.state, t.topic_id, t.label;
