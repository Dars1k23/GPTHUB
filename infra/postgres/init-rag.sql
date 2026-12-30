-- Provision only the mapping table. No access to the Open WebUI database is needed.
\set rag_password `cat /run/secrets/rag_db`
SELECT 'CREATE ROLE gpthub_rag LOGIN' WHERE NOT EXISTS (
    SELECT 1 FROM pg_roles WHERE rolname = 'gpthub_rag'
) \gexec
ALTER ROLE gpthub_rag PASSWORD :'rag_password';
-- Only expose existence of an owned file in at least one surviving chat.
CREATE OR REPLACE VIEW public.rag_chat_files AS
SELECT DISTINCT cf.user_id, cf.file_id
FROM public.chat_file cf
JOIN public.chat c ON c.id = cf.chat_id AND c.user_id = cf.user_id
JOIN public.file f ON f.id = cf.file_id AND f.user_id = cf.user_id;
GRANT SELECT ON public.rag_chat_files TO gpthub_rag;
SELECT 'CREATE DATABASE gpthub_rag' WHERE NOT EXISTS (
    SELECT 1 FROM pg_database WHERE datname = 'gpthub_rag'
) \gexec
\connect gpthub_rag
REVOKE ALL ON DATABASE gpthub_rag FROM PUBLIC;
GRANT CONNECT ON DATABASE gpthub_rag TO gpthub_rag;
CREATE TABLE IF NOT EXISTS public.rag_users (
    user_id uuid PRIMARY KEY,
    collection_name text UNIQUE NOT NULL,
    data_dir text UNIQUE NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
GRANT USAGE ON SCHEMA public TO gpthub_rag;
GRANT SELECT, INSERT ON public.rag_users TO gpthub_rag;
