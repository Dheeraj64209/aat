"""
Database CRUD helpers — async wrappers used by routes and the WS handler.
"""

from sqlalchemy import func, select

from server.database.models import Violation, async_session


async def save_violation(
    track_id: int,
    violation_type: str,
    plate_text: str | None,
    confidence: float,
    speed_kmh: float | None,
    snapshot: str,
) -> Violation:
    """Insert a new violation record and return it."""
    async with async_session() as session:
        v = Violation(
            track_id=track_id,
            type=violation_type,
            plate_text=plate_text,
            confidence=confidence,
            speed_kmh=speed_kmh,
            snapshot=snapshot,
        )
        session.add(v)
        await session.commit()
        await session.refresh(v)
        return v


async def get_violations(
    violation_type: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> list[dict]:
    """Fetch violations with optional type filter, paginated."""
    async with async_session() as session:
        query = select(Violation).order_by(Violation.created_at.desc())

        if violation_type:
            query = query.where(Violation.type == violation_type)

        query = query.offset(offset).limit(limit)
        result = await session.execute(query)
        rows = result.scalars().all()
        return [r.to_dict() for r in rows]


async def get_stats() -> dict:
    """Return violation counts grouped by type."""
    async with async_session() as session:
        query = (
            select(Violation.type, func.count(Violation.id))
            .group_by(Violation.type)
        )
        result = await session.execute(query)
        rows = result.all()

        counts = {row[0]: row[1] for row in rows}
        counts["total"] = sum(counts.values())
        return counts
