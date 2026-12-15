-- issue_comments: one row per comment on an issue, from any source (the snapshot's events now, the GitHub API later).
-- Also adds who opened each issue and who made its final close, which the fix-comment view (006) needs.
-- Spec: docs/superpowers/specs/2026-12-01-issue-fix-finder-design.md, section "RAG answers (scoped 2026-12-15)".
--
-- Apply (written to be re-run safely), before running db/transform_issues.sql:
--   docker compose exec -T db psql -U issues -d issues -v ON_ERROR_STOP=1 < db/005_issue_comments.sql
-- Test:
--   set -a && . ./.env && set +a && .venv/bin/pytest tests/test_transform.py -v

ALTER TABLE issues ADD COLUMN IF NOT EXISTS author    text;   -- who opened the issue
ALTER TABLE issues ADD COLUMN IF NOT EXISTS closed_by text;   -- who made the final close; NULL while open

CREATE TABLE IF NOT EXISTS issue_comments (
    comment_id  bigint      PRIMARY KEY,                                    -- GitHub's comment id: links to #issuecomment-<id>
    issue_id    bigint      NOT NULL REFERENCES issues ON DELETE CASCADE,
    author      text        NOT NULL,
    created_at  timestamptz NOT NULL,
    body        text        NOT NULL                                        -- '' when the comment had no text
);

-- Loading a thread reads one issue's comments in time order.
CREATE INDEX IF NOT EXISTS issue_comments_issue_time ON issue_comments (issue_id, created_at);
