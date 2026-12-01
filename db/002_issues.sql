-- issues: the clean, source-neutral table the search engine reads (one row per real issue).
-- focus_repos: the ML-ecosystem repos the product covers, as lowercase 'owner/name'.
-- Spec: docs/superpowers/specs/2026-12-01-issue-fix-finder-design.md, section "Decisions".
--
-- Apply (written to be re-run safely):
--   docker compose exec -T db psql -U issues -d issues -v ON_ERROR_STOP=1 < db/002_issues.sql
-- Test:
--   set -a && . ./.env && set +a && .venv/bin/pytest tests/test_issues_schema.py -v
--
-- The 30 focus repos, ready to paste into a VALUES list:
--   pytorch/pytorch, tensorflow/tensorflow, pandas-dev/pandas, numpy/numpy, scikit-learn/scikit-learn,
--   huggingface/transformers, huggingface/datasets, keras-team/keras, matplotlib/matplotlib,
--   jupyter/notebook, jupyterlab/jupyterlab, ray-project/ray, mlflow/mlflow, pytorch/vision, dask/dask,
--   scipy/scipy, streamlit/streamlit, explosion/spacy, pytorchlightning/pytorch-lightning, google/jax,
--   microsoft/onnxruntime, ultralytics/yolov5, facebookresearch/detectron2, tensorflow/models,
--   apache/airflow, open-mmlab/mmdetection, nvidia/apex, python/mypy, pypa/pip, conda/conda

CREATE TABLE IF NOT EXISTS focus_repos (
    repo text PRIMARY KEY
);

INSERT INTO focus_repos (repo)
VALUES
    ('pytorch/pytorch'),
    ('tensorflow/tensorflow'),
    ('pandas-dev/pandas'),
    ('numpy/numpy'),
    ('scikit-learn/scikit-learn'),
    ('huggingface/transformers'),
    ('huggingface/datasets'),
    ('keras-team/keras'),
    ('matplotlib/matplotlib'),
    ('jupyter/notebook'),
    ('jupyterlab/jupyterlab'),
    ('ray-project/ray'),
    ('mlflow/mlflow'),
    ('pytorch/vision'),
    ('dask/dask'),
    ('scipy/scipy'),
    ('streamlit/streamlit'),
    ('explosion/spacy'),
    ('pytorchlightning/pytorch-lightning'),
    ('google/jax'),
    ('microsoft/onnxruntime'),
    ('ultralytics/yolov5'),
    ('facebookresearch/detectron2'),
    ('tensorflow/models'),
    ('apache/airflow'),
    ('open-mmlab/mmdetection'),
    ('nvidia/apex'),
    ('python/mypy'),
    ('pypa/pip'),
    ('conda/conda')
ON CONFLICT (repo) DO NOTHING;

CREATE TABLE IF NOT EXISTS issues (
    issue_id      bigint  PRIMARY KEY,     -- GitHub's id; unique across all rows
    repo          text    NOT NULL,        -- e.g. 'kubernetes/kubernetes'
    number        integer NOT NULL,        -- the #number inside the repo (not unique!)
    title         text    NOT NULL,        -- Issue title
    body          text    NOT NULL,        -- Issue contents
    state         text    NOT NULL      CHECK(state IN ('open', 'closed')),  --open or closed issue
    state_reason  text, --state reason,
    created_at    timestamptz       NOT NULL, --date of issue creation
    closed_at     timestamptz, --date of issue closing
    updated_at    timestamptz       NOT NULL, -- date of last update
    comment_count integer       NOT NULL        DEFAULT 0, --number of comments
    labels        text[]        NOT NULL        DEFAULT '{}', --issue labels
    source        text      NOT NULL        CHECK(source IN ('stack', 'github_api')), --source of the issue
    search_tsv tsvector GENERATED ALWAYS AS (
    setweight(to_tsvector('english', title), 'A') || setweight(to_tsvector('english', body), 'B')
) STORED

);

CREATE INDEX IF NOT EXISTS issues_search_tsv_idx ON issues USING gin (search_tsv);