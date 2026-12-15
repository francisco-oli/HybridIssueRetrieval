-- fix_comments: for each closed issue, the one comment most likely to hold its fix (at most one row per issue).
-- Rule: the last non-empty comment written by whoever made the final close, at or before that close. That includes
-- openers who closed their own issue, since they often post what fixed it. A closer who never commented gives no row.
-- Spec: docs/superpowers/specs/2026-12-01-issue-fix-finder-design.md, section "RAG answers (scoped 2026-12-15)".
--
-- Apply (written to be re-run safely), after db/005_issue_comments.sql:
--   docker compose exec -T db psql -U issues -d issues -v ON_ERROR_STOP=1 < db/006_fix_comments.sql
-- Test:
--   set -a && . ./.env && set +a && .venv/bin/pytest tests/test_fix_comments.py -v

CREATE OR REPLACE VIEW fix_comments AS
SELECT DISTINCT ON (i.issue_id)                     -- one row per issue: the first after the ORDER BY below
       i.issue_id, c.comment_id
FROM issues i
JOIN issue_comments c ON c.issue_id = i.issue_id
                     AND c.author = i.closed_by     -- written by the person who closed it (NULL closer: no match)
                     AND c.created_at <= i.closed_at -- at or before the final close
                     AND btrim(c.body) <> ''
WHERE i.state = 'closed'
ORDER BY i.issue_id, c.created_at DESC, c.comment_id DESC;   -- the latest; same second → the higher id
