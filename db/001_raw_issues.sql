--
-- Source Parquet schema (read from the shards, 2026-11-30):
--   repo          string
--   issue_id      int64     unique across all 731,883 rows
--   issue_number  int64     NOT unique per repo (35 collisions)
--   pull_request  struct<number int64, repo string, user_login string>, null for issues
--   events        list<struct<action, author, comment_id int64, datetime string,
--                             masked_author, text, title, type>>
--   text_size     int64
--   content       string    events re-joined with <issue_start>/<issue_comment> tokens
--   usernames     string    a JSON array stored as a string

CREATE TABLE IF NOT EXISTS raw_issues (
    issue_id      bigint  PRIMARY KEY,     -- GitHub's id; unique across all 731,883 rows
    repo          text    NOT NULL,        -- e.g. 'kubernetes/kubernetes'
    issue_number  bigint  NOT NULL,        -- the #number inside the repo (not unique!)
    pull_request  jsonb,                   -- empty for issues, {number, repo, user_login} for PRs
    events        jsonb   NOT NULL,        -- the whole thread: opened, comments, closed…
    text_size     integer NOT NULL,        -- length of content, as given by the dataset
    content       text    NOT NULL,        -- the thread flattened into one string
    usernames     jsonb   NOT NULL,        -- e.g. ["alice", "bob"]
    ingested_at   timestamptz NOT NULL DEFAULT now()   -- when the row was loaded (filled in automatically)
);