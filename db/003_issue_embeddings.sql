-- issue_embeddings: one bge-small vector per issue, for meaning-based (semantic) search.
--
-- Apply (written to be re-run safely):
--   docker compose exec -T db psql -U issues -d issues -v ON_ERROR_STOP=1 < db/003_issue_embeddings.sql

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS issue_embeddings (
    issue_id    bigint      PRIMARY KEY REFERENCES issues ON DELETE CASCADE,
    model       text        NOT NULL,   -- vectors from different models can't be compared, so record which made it
    embedding   vector(384) NOT NULL,
    embedded_at timestamptz NOT NULL DEFAULT now()
);

-- Approximate nearest-neighbour index for cosine distance (the <=> operator).
CREATE INDEX IF NOT EXISTS issue_embeddings_hnsw_idx
    ON issue_embeddings USING hnsw (embedding vector_cosine_ops);
