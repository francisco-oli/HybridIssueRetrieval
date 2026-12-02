-- search_issues: hybrid search. Builds a keyword ranking and a vector ranking,
-- then combines them with Reciprocal Rank Fusion (RRF).
--
-- Apply (written to be re-run safely):
--   docker compose exec -T db psql -U issues -d issues -v ON_ERROR_STOP=1 < db/004_search_issues.sql
-- Test:
--   set -a && . ./.env && set +a && .venv/bin/pytest tests/test_search_sql.py -v
-- Try it in VS Code (keyword mode doesn't use the vector, so a vector of zeros is fine):
--   SELECT * FROM search_issues('cuda out of memory', array_fill(0, ARRAY[384])::vector, 5, 'keyword');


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
    WITH terms AS (
        -- OR of the query's DISTINCT words: a pasted error rarely has ALL its words in one issue, and a
        -- traceback repeats the same words in every frame (1,700 terms instead of 270 made ts_rank_cd take 80s).
        SELECT coalesce(string_agg(DISTINCT t, ' | '), '')::tsquery AS tsq
        FROM unnest(string_to_array(plainto_tsquery('english', q)::text, ' & ')) AS t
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
