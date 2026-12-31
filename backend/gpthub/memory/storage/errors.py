class MemoryStorageError(Exception):
    """Base storage exception."""


class MemoryNotFoundError(MemoryStorageError):
    """Requested record does not exist."""


class MemoryAlreadyExistsError(MemoryStorageError):
    """Record identifier already exists."""


class MemoryIntegrityError(MemoryStorageError):
    """Storage integrity constraint was violated."""


class MemoryVectorError(MemoryStorageError):
    """Invalid vector or vector index operation."""
