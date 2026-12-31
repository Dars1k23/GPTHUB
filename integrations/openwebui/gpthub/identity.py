"""Mint a short-lived identity only for the internal RAG chat provider."""

import asyncio
import base64
import hashlib
import json
import os
import re
import time
from pathlib import Path
from uuid import UUID

import jwt
from fastapi import HTTPException
from open_webui.models.chats import Chats
from open_webui.models.files import Files
from open_webui.storage.provider import Storage

from .profile_memory import apply_memory, session_context


async def attachments(user, metadata):
    metadata = metadata or {}
    message = metadata.get("user_message") or {}
    refs = message.get("files") or metadata.get("files") or []
    if not refs and metadata.get("chat_id"):
        chat = await Chats.get_chat_by_id_and_user_id(metadata["chat_id"], user.id)
        if chat:
            refs = chat.chat.get("files") or []
    files = []
    seen = set()
    for ref in refs:
        if not isinstance(ref, dict) or ref.get("type") != "file":
            continue
        file_id = ref.get("id")
        try:
            file_id = str(UUID(file_id))
        except (ValueError, TypeError, AttributeError):
            raise HTTPException(400, "Некорректный ID вложения") from None
        if file_id in seen:
            continue
        seen.add(file_id)
        file = await Files.get_file_by_id_and_user_id(file_id, user.id)
        if not file or not file.path:
            raise HTTPException(403, "Вложение недоступно для этого аккаунта")
        path = await asyncio.to_thread(Storage.get_file, file.path)
        raw = await asyncio.to_thread(Path(path).read_bytes)
        files.append(
            {
                "id": file_id,
                "name": file.filename,
                "data": base64.b64encode(raw).decode("ascii"),
            }
        )
    return files


async def add_identity(url, headers, user, payload, metadata):
    if url != "http://rag:8000/v1/chat/completions":
        return
    if user is None:
        raise ValueError("RAG requires an authenticated user")
    payload.pop("rag_attachments", None)
    memory_confirmation = None
    memory_context = None
    memory_backend = os.getenv("GPTHUB_MEMORY_BACKEND", "legacy")
    if memory_backend not in {"legacy", "session", "off"}:
        raise ValueError("Invalid memory backend")
    messages = payload.get("messages") or []
    # Native memory and skill results can follow the latest user message.
    latest = next(
        (msg for msg in reversed(messages) if msg.get("role") == "user"), None
    )
    if latest is not None:
        content = latest.get("content")
        if isinstance(content, str) and not content.startswith("### Task:"):
            if memory_backend == "legacy":
                memory_confirmation = await apply_memory(user, payload, metadata)
            files = await attachments(user, metadata)
            if files:
                payload["rag_attachments"] = files
                latest["content"] = re.sub(
                    r"^<attached_files>.*?</attached_files>\s*",
                    "",
                    content,
                    count=1,
                    flags=re.DOTALL,
                )
            if memory_backend == "session":
                memory_context = await session_context(
                    user, metadata, latest["content"].strip()
                )
    digest = hashlib.sha256(
        json.dumps(
            payload.get("rag_attachments", []), sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()
    now = int(time.time())
    secret = Path("/run/secrets/rag_jwt").read_text().strip()
    headers["X-OpenWebUI-User-Jwt"] = jwt.encode(
        {
            "sub": str(user.id),
            "iss": "open-webui",
            "aud": "gpthub-rag",
            "iat": now,
            "exp": now + 300,
            "attachments_sha256": digest,
            "memory_backend": memory_backend,
            "memory_context": memory_context,
            "memory_confirmation": memory_confirmation,
        },
        secret,
        algorithm="HS256",
    )
