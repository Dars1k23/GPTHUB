"""Mint a short-lived identity only for the internal RAG chat provider."""
import asyncio
import base64
import hashlib
import json
import re
import time
from pathlib import Path
from uuid import UUID

import jwt
from fastapi import HTTPException
from open_webui.models.chats import Chats
from open_webui.models.files import Files
from open_webui.storage.provider import Storage
from open_webui.rag_memory import apply_memory
from open_webui.utils.misc import is_raster_image_content_type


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
        if is_raster_image_content_type(ref.get("content_type")):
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
        if is_raster_image_content_type((file.meta or {}).get("content_type")):
            continue
        path = await asyncio.to_thread(Storage.get_file, file.path)
        raw = await asyncio.to_thread(Path(path).read_bytes)
        files.append({"id": file_id, "name": file.filename,
                      "data": base64.b64encode(raw).decode("ascii")})
    return files


async def add_identity(url, headers, user, payload, metadata):
    if url != "http://rag:8000/v1/chat/completions":
        return
    if user is None:
        raise ValueError("RAG requires an authenticated user")
    payload.pop("rag_attachments", None)
    payload.pop("rag_skills", None)
    memory_confirmation = None
    messages = payload.get("messages") or []
    # Native memory and skill results can follow the latest user message.
    latest = next((msg for msg in reversed(messages) if msg.get("role") == "user"), None)
    if latest is not None:
        content = latest.get("content")
        parts = content if isinstance(content, list) else [{"type": "text", "text": content}]
        texts = [part for part in parts if isinstance(part, dict) and part.get("type") == "text"
                 and isinstance(part.get("text"), str)]
        if not any(part["text"].startswith("### Task:") for part in texts):
            if metadata and metadata.get("rag_skills"):
                payload["rag_skills"] = metadata["rag_skills"]
            memory_confirmation = await apply_memory(user, payload, metadata)
            files = await attachments(user, metadata)
            if files:
                payload["rag_attachments"] = files
                for part in texts:
                    part["text"] = re.sub(
                        r"^<attached_files>.*?</attached_files>\s*", "", part["text"],
                        count=1, flags=re.DOTALL,
                    )
                if isinstance(content, str):
                    latest["content"] = parts[0]["text"]
    digest = hashlib.sha256(json.dumps(
        payload.get("rag_attachments", []), sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()
    skills_digest = hashlib.sha256(json.dumps(
        payload.get("rag_skills", []), sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()
    now = int(time.time())
    secret = Path("/run/secrets/rag_jwt").read_text().strip()
    headers["X-OpenWebUI-User-Jwt"] = jwt.encode(
        {"sub": str(user.id), "iss": "open-webui", "aud": "gpthub-rag",
         "iat": now, "exp": now + 300, "attachments_sha256": digest,
         "skills_sha256": skills_digest,
         "memory_confirmation": memory_confirmation},
        secret, algorithm="HS256",
    )
