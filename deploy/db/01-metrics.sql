BEGIN;
CREATE TABLE model_runs (
    fingerprint text PRIMARY KEY,
    recorded_at timestamptz NOT NULL DEFAULT now(),
    metrics jsonb NOT NULL
);
CREATE ROLE churn_reader LOGIN PASSWORD 'churn-reader-dev';
GRANT CONNECT ON DATABASE churn TO churn_reader;
GRANT USAGE ON SCHEMA public TO churn_reader;
GRANT SELECT ON model_runs TO churn_reader;
COMMIT;
