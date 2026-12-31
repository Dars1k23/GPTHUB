"""Validate the identity received from the Open WebUI adapter."""

from uuid import UUID

from fastapi import HTTPException, Request

MODEL_ID = "gpthub-rag"


def verified_user(request: Request) -> UUID:
    headers = request.headers.getlist("X-OpenWebUI-User-Jwt")
    if len(headers) != 1:
        raise HTTPException(401, "Требуется подтверждённый аккаунт Open WebUI")
    import jwt

    try:
        claims = jwt.decode(
            headers[0],
            request.app.state.signing_key,
            algorithms=["HS256"],
            issuer="open-webui",
            audience=MODEL_ID,
            options={"require": ["sub", "exp", "iat", "aud", "iss"]},
        )
        request.state.attachments_sha256 = claims.get("attachments_sha256")
        request.state.memory_backend = claims.get("memory_backend", "legacy")
        request.state.memory_context = claims.get("memory_context")
        request.state.memory_confirmation = claims.get("memory_confirmation")
        return UUID(claims["sub"])
    except (jwt.InvalidTokenError, ValueError, TypeError):
        raise HTTPException(401, "Недействительный токен Open WebUI") from None
