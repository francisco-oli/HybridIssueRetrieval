-- transform_issues.sql: fills the clean `issues` and `issue_comments` tables from `raw_issues` (snapshot rows only).
-- Each is an INSERT … SELECT with an upsert, so running it again is safe.
-- Apply db/005_issue_comments.sql once before the first run (it adds the comments table and two issue columns).
--
-- Run on the real database (-1 = all or nothing):
--   docker compose exec -T db psql -U issues -d issues -1 -v ON_ERROR_STOP=1 < db/transform_issues.sql
-- Test:
--   set -a && . ./.env && set +a && .venv/bin/pytest tests/test_transform.py -v

INSERT INTO issues (issue_id, repo, number, title, body, state, created_at, closed_at,
                    updated_at, comment_count, source, author, closed_by)
SELECT r.issue_id,
       f.repo,                                    -- the lowercase name from focus_repos
       r.issue_number,
       x.title,
       -- remove issue-template comments <!-- … -->, then trim the whitespace around the text
       btrim(regexp_replace(coalesce(x.body, ''), '<!--.*?-->', '', 'g'), E' \t\r\n'),
       x.state,
       x.created_at,
       CASE WHEN x.state = 'closed' THEN x.last_closed_at END,   -- stays NULL while open
       x.updated_at,
       x.comment_count,
       'stack',
       x.author,
       CASE WHEN x.state = 'closed' THEN x.last_closer END       -- stays NULL while open
FROM raw_issues r
JOIN focus_repos f ON f.repo = lower(r.repo)      -- keeps only the 30 ML repos, any capitalisation
CROSS JOIN LATERAL (
    -- Runs once PER ISSUE: unpacks that issue's events (one row per event, named e)
    -- and squeezes them back into ONE row of facts about the issue, named x.
    SELECT
        -- Example of pattern A ("pick the first one by time"): the earliest event that has a title.
        (array_agg(e->>'title' ORDER BY (e->>'datetime')::timestamptz)
            FILTER (WHERE e->>'title' IS NOT NULL))[1] AS title,

        (array_agg(e->>'text' ORDER BY (e->>'datetime')::timestamptz)
            FILTER (WHERE e->>'action' like 'opened'))[1] AS body,

        (min((e->>'datetime')::timestamptz) FILTER (WHERE e->>'action' like 'opened')) AS created_at,

        (max((e->>'datetime')::timestamptz) FILTER (WHERE e->>'action' like 'closed')) AS last_closed_at,

        (max((e->>'datetime')::timestamptz)) AS updated_at,

        (count(*) FILTER (WHERE e->>'type' like 'comment')) AS comment_count,

        (array_agg(e->>'author' ORDER BY (e->>'datetime')::timestamptz)
            FILTER (WHERE e->>'action' like 'opened'))[1] AS author,

        -- whoever made the latest close; only used when that close is the issue's final state
        (array_agg(e->>'author' ORDER BY (e->>'datetime')::timestamptz DESC)
            FILTER (WHERE e->>'action' like 'closed'))[1] AS last_closer,

        CASE (array_agg(e->>'action' ORDER BY (e->>'datetime')::timestamptz DESC)
            FILTER (WHERE e->>'action' IN ('opened', 'reopened', 'closed')))[1]
            WHEN 'closed' THEN 'closed'
            ELSE 'open'
        END AS state


    FROM jsonb_array_elements(r.events) AS e
) x
WHERE r.pull_request IS NULL                      -- issues only, no pull requests
  AND x.created_at IS NOT NULL                    -- must have an 'opened' event
ON CONFLICT (issue_id) DO UPDATE SET              -- already in the table? update it…
    repo = EXCLUDED.repo, number = EXCLUDED.number, title = EXCLUDED.title, body = EXCLUDED.body,
    state = EXCLUDED.state, created_at = EXCLUDED.created_at, closed_at = EXCLUDED.closed_at,
    updated_at = EXCLUDED.updated_at, comment_count = EXCLUDED.comment_count,
    author = EXCLUDED.author, closed_by = EXCLUDED.closed_by
WHERE issues.source = 'stack';                    -- …but never overwrite rows that came from the GitHub API

-- The comments of every snapshot issue, one row each. A few comment ids appear twice in a thread (11 in the ML slice),
-- and one INSERT can't update the same row twice, so DISTINCT ON keeps each id's latest event.
INSERT INTO issue_comments (comment_id, issue_id, author, created_at, body)
SELECT DISTINCT ON ((e->>'comment_id')::bigint)
       (e->>'comment_id')::bigint,
       i.issue_id,
       e->>'author',
       (e->>'datetime')::timestamptz,
       coalesce(e->>'text', '')
FROM raw_issues r
JOIN issues i ON i.issue_id = r.issue_id AND i.source = 'stack'   -- PRs and other repos never reach issues; API rows get API comments
CROSS JOIN LATERAL jsonb_array_elements(r.events) AS e
WHERE e->>'type' = 'comment'
  AND e->>'comment_id' IS NOT NULL                -- a comment can't be cited without its id
ORDER BY (e->>'comment_id')::bigint, (e->>'datetime')::timestamptz DESC
ON CONFLICT (comment_id) DO UPDATE SET
    author = EXCLUDED.author, created_at = EXCLUDED.created_at, body = EXCLUDED.body;

-- Keyword search keeps a query's rarest words, so the per-word issue counts must follow the issues.
REFRESH MATERIALIZED VIEW lexeme_stats;
