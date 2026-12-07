-- search_issues: hybrid search. Builds a keyword ranking and a vector ranking,
-- then combines them with Reciprocal Rank Fusion (RRF).
--
-- Apply (written to be re-run safely):
--   docker compose exec -T db psql -U issues -d issues -v ON_ERROR_STOP=1 < db/004_search_issues.sql
-- Test:
--   set -a && . ./.env && set +a && .venv/bin/pytest tests/test_search_sql.py -v
-- Try it in VS Code (keyword mode doesn't use the vector, so a vector of zeros is fine):
--   SELECT * FROM search_issues('cuda out of memory', array_fill(0, ARRAY[384])::vector, 5, 'keyword');
--   SELECT query_terms('RuntimeError: CUDA out of memory');


-- lexeme_stats: in how many issues (ndoc) each word appears. A "lexeme" is a word as search_tsv stores it:
-- lowercased and stemmed ("memory" -> 'memori'). ts_stat reads every issue, so it is computed ahead of time;
-- db/transform_issues.sql refreshes it after each load.
CREATE MATERIALIZED VIEW IF NOT EXISTS lexeme_stats AS
    SELECT word, ndoc FROM ts_stat('SELECT search_tsv FROM issues');
CREATE UNIQUE INDEX IF NOT EXISTS lexeme_stats_word_idx ON lexeme_stats (word);

-- query_terms: the keyword query for a pasted error, as an OR of its words, each once.
-- OR: a pasted error rarely has ALL its words in one issue. Each once: a traceback repeats the same words
-- in every frame (1,700 terms instead of 270 made ts_rank_cd take 80s).
-- Keyword cost grows with the number of words (~100 words took ~1 s), so it keeps at most max_terms of them.
-- 50 is the most distinct words any eval query has: the cap changes no eval query, and keeps ranking under ~0.3 s.
CREATE OR REPLACE FUNCTION query_terms(q text, max_terms integer DEFAULT 50)
RETURNS tsquery
LANGUAGE sql STABLE   -- STABLE: reads a table, so the same input can give a new answer after a refresh
AS $$
    WITH words AS (
        SELECT DISTINCT t   -- t is quoted, as tsquery text writes it: 'token'
        FROM unnest(string_to_array(plainto_tsquery('english', q)::text, ' & ')) AS t
    ),
    rarest AS (
        -- The inner JOIN drops words no issue contains: they can't match, so they'd only use up slots.
        SELECT w.t
        FROM words w
        JOIN lexeme_stats s ON s.word = trim(both '''' FROM w.t)
        ORDER BY s.ndoc, s.word   -- rarest first; ties by word, so the same paste always gives the same query
        LIMIT max_terms           -- pick the rows here: a LIMIT next to string_agg would cut its single output row
    )
    SELECT coalesce(string_agg(t, ' | ' ORDER BY t), '')::tsquery   -- no words: an empty query, as before
    FROM rarest
$$;


DROP FUNCTION IF EXISTS search_issues(q text, q_vec vector(384), k integer, mode text);

-- kw_norm is ts_rank_cd's normalization flags. 4 (divide by the mean distance between matches) won the dev sweep
-- over 0, 1, 2, 4, 8, 16: hybrid MRR@10 0.487 -> 0.612. See eval/runs/dev-kwnorm-*.json.
CREATE OR REPLACE FUNCTION search_issues(q text, q_vec vector(384), k integer DEFAULT 10, mode text DEFAULT 'hybrid', kw_norm integer DEFAULT 4)
RETURNS TABLE (issue_id bigint, score double precision, kw_rank bigint, vec_rank bigint)
LANGUAGE plpgsql
SET hnsw.ef_search = 100   -- an HNSW scan returns at most ef_search rows (default 40); we need 50
AS $$
#variable_conflict use_column
BEGIN
    IF mode NOT IN ('keyword', 'vector', 'hybrid') THEN
        RAISE EXCEPTION 'unknown search mode: % (use keyword, vector or hybrid)', mode;
    END IF;

    RETURN QUERY
    -- MATERIALIZED: computed once. Inlined, query_terms re-ran inside ts_rank_cd for every matching issue.
    WITH terms AS MATERIALIZED (
        SELECT query_terms(q) AS tsq   -- the query's rarest words, OR'ed (see query_terms above)
    ),
    kw AS (
        -- Keyword list: the 50 best text matches, ranked 1, 2, 3, … (ties broken by issue_id).
        SELECT i.issue_id, row_number() OVER (ORDER BY ts_rank_cd(i.search_tsv, t.tsq, kw_norm) DESC, i.issue_id) AS rnk
        FROM issues i, terms t
        WHERE i.search_tsv @@ t.tsq
        ORDER BY rnk
        LIMIT 50
    ),
    vec AS (
        -- Vector list: the 50 closest vectors (smallest cosine distance <=>), ranked 1, 2, 3, …
        -- The inner query does ORDER BY + LIMIT alone, so the HNSW index can answer it.
        SELECT c.issue_id, row_number() OVER (ORDER BY c.dist, c.issue_id) AS rnk
        FROM (SELECT e.issue_id, e.embedding <=> q_vec AS dist
              FROM issue_embeddings e
              ORDER BY e.embedding <=> q_vec
              LIMIT 50) c
    )

    SELECT
    COALESCE(kw.issue_id, vec.issue_id)::bigint AS issue_id,

    (
            CASE
                WHEN mode IN ('keyword', 'hybrid') AND kw.rnk IS NOT NULL
                THEN 1.0 / (60 + kw.rnk)
                ELSE 0.0
            END
            +
            CASE
                WHEN mode IN ('vector', 'hybrid') AND vec.rnk IS NOT NULL
                THEN 1.0 / (60 + vec.rnk)
                ELSE 0.0
            END
        )::double precision AS score,

    kw.rnk AS kw_rank,
    vec.rnk AS vec_rank

    FROM kw
    FULL OUTER JOIN vec ON kw.issue_id = vec.issue_id
    WHERE (mode IN ('keyword', 'hybrid') AND kw.rnk IS NOT NULL)
       OR (mode IN ('vector', 'hybrid') AND vec.rnk IS NOT NULL)
    ORDER BY score DESC, issue_id ASC
    LIMIT k;   
    
END;
$$;
