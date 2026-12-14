SHOW shared_preload_libraries;
SELECT version();
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_textsearch;
SELECT extname, extversion FROM pg_extension WHERE extname IN ('vector','pg_textsearch');
CREATE TABLE chunks (id serial PRIMARY KEY, content text, embedding vector(3));
INSERT INTO chunks (content, embedding) VALUES
 ('SHAP assigns each feature an importance value for a prediction', '[1,0,0]'),
 ('LIME fits a local linear surrogate model', '[0,1,0]'),
 ('Grad-CAM highlights image regions for a class', '[0,0,1]'),
 ('Shapley values come from cooperative game theory', '[1,1,0]');
CREATE INDEX chunks_bm25 ON chunks USING bm25(content) WITH (text_config='english');
CREATE INDEX chunks_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
SET enable_seqscan = off;
SELECT id, content, content <@> 'shapley feature importance' AS score
  FROM chunks ORDER BY content <@> 'shapley feature importance' LIMIT 3;
EXPLAIN (COSTS OFF) SELECT id FROM chunks ORDER BY content <@> 'shapley' LIMIT 3;
SELECT id, embedding <=> '[1,0.1,0]' AS dist FROM chunks ORDER BY embedding <=> '[1,0.1,0]' LIMIT 2;
EXPLAIN (COSTS OFF) SELECT id FROM chunks ORDER BY embedding <=> '[1,0.1,0]' LIMIT 2;
