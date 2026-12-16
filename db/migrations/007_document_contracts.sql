ALTER TABLE documents RENAME COLUMN sha256 TO content_hash;
ALTER TABLE documents RENAME COLUMN ext TO kind;
UPDATE documents SET kind = ltrim(kind, '.');
ALTER TABLE documents ALTER COLUMN size_bytes SET DEFAULT 0;
ALTER TABLE documents ALTER COLUMN storage_path DROP NOT NULL;

ALTER TABLE fragments RENAME TO chunks;
ALTER TABLE chunks RENAME COLUMN document_id TO doc_id;
ALTER TABLE chunks RENAME COLUMN ord TO ordinal;
ALTER TABLE chunks ADD COLUMN metadata JSONB NOT NULL DEFAULT '{}'::jsonb;
UPDATE chunks SET metadata = jsonb_strip_nulls(jsonb_build_object(
    'doc_id', doc_id, 'page', page, 'section', section,
    'articul', article, 'brand', brand
));
ALTER TABLE chunks DROP COLUMN page, DROP COLUMN section,
    DROP COLUMN article, DROP COLUMN brand;
ALTER INDEX fragments_embedding_hnsw_idx RENAME TO chunks_embedding_hnsw_idx;
ALTER INDEX fragments_search_vector_gin_idx RENAME TO chunks_search_vector_gin_idx;
