from gpthub.memory.enums import MemoryStatus


class InvalidMemoryTransition(ValueError):
    pass


class MemoryTransitions:
    ALLOWED = {
        MemoryStatus.PENDING: {
            MemoryStatus.ACTIVE,
            MemoryStatus.INVALIDATED,
            MemoryStatus.EXPIRED,
        },
        MemoryStatus.ACTIVE: {
            MemoryStatus.SUPERSEDED,
            MemoryStatus.ARCHIVED,
            MemoryStatus.EXPIRED,
            MemoryStatus.INVALIDATED,
        },
        MemoryStatus.ARCHIVED: {
            MemoryStatus.ACTIVE,
            MemoryStatus.EXPIRED,
            MemoryStatus.INVALIDATED,
        },
        MemoryStatus.SUPERSEDED: set(),
        MemoryStatus.EXPIRED: set(),
        MemoryStatus.INVALIDATED: set(),
    }

    @classmethod
    def can_transition(
        cls,
        current: MemoryStatus,
        target: MemoryStatus,
    ) -> bool:

        return target in cls.ALLOWED.get(current, set())

    @classmethod
    def validate(
        cls,
        current: MemoryStatus,
        target: MemoryStatus,
    ) -> None:

        if not cls.can_transition(current, target):
            raise InvalidMemoryTransition(
                f"Invalid transition: {current.value} -> {target.value}"
            )
