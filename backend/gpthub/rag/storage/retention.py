"""Reconcile a user's catalog with their files and the surviving Open WebUI chats."""
from pathlib import Path
from uuid import UUID


def expire_documents(engine, corpus, linked, now, ttl):
    """A missing link is meaningful only if one was previously observed."""
    state = engine.state
    with engine.index_lock:
        state.retry_deletions(engine.vector_store)
        removed = set()
        # Older deployments stored managed uploads without a retention entry.
        tracked = {Path(row[0]) for row in state.attachments()}
        for entry in engine.list_documents():
            path = entry.path
            if (path not in tracked and path.parent.parent == corpus / "attachments"
                    and path.is_file() and not path.is_symlink() and path.resolve() == path):
                try:
                    UUID(path.parent.name)
                except ValueError:
                    continue
                state.touch_attachments([path], int(path.stat().st_mtime), linked)
        for raw, file_id, used_at, had_chat in state.attachments():
            path = Path(raw)
            expected = corpus / "attachments" / str(UUID(file_id))
            if path.parent != expected or path.resolve() != path or path.is_symlink():
                raise ValueError("Invalid attachment path in catalog")
            if file_id in linked and not had_chat:
                # The chat/file relation can appear after the first request.
                state.touch_attachments([path], used_at, linked)
            if now - used_at < ttl and not (had_chat and file_id not in linked):
                continue
            # Only RAG's managed copy is eligible for automatic deletion.
            path.unlink(missing_ok=True)
            removed.add(path)

        deleted = 0
        for entry in engine.list_documents():
            if not entry.path.is_relative_to(corpus):
                raise ValueError("Unexpected document path in catalog")
            if not entry.path.exists():
                engine.delete_document(entry.document.id)
                removed.add(entry.path)
                deleted += 1
        for path in removed:
            state.forget_attachment(path)
        if deleted:
            # A cache entry can be shared by multiple chunks. Clear this user's
            # derived cache only, leaving all still-published vectors intact.
            engine.embedding_model.clear_cache()
        return removed
