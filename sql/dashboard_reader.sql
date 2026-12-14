-- Read-only login for the public dashboard. Run once on the hosted database, as its owner,
-- replacing the password. The dashboard can then read every table but change nothing.
CREATE ROLE dashboard_reader LOGIN PASSWORD 'choose-a-long-random-password';
GRANT CONNECT ON DATABASE parliament TO dashboard_reader;
GRANT USAGE ON SCHEMA public TO dashboard_reader;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO dashboard_reader;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO dashboard_reader;
-- Keep slow queries from tying up a small free database.
ALTER ROLE dashboard_reader SET statement_timeout = '30s';
