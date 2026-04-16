"""
SQLite database module — schema, connection, and all CRUD in one place.

    from server.database.db import ViolationDB

    db = ViolationDB()          # or ViolationDB("sqlite+aiosqlite:///custom.db")
    await db.init()             # CREATE TABLE IF NOT EXISTS
    await db.insert(...)        # insert one violation
    rows = await db.fetch_all() # read all records
    await db.close()            # dispose engine

Table: ``violations``
    id              INTEGER     PRIMARY KEY  AUTOINCREMENT
    plate_number    TEXT        nullable     — OCR result
    violation_type  TEXT        NOT NULL     — "helmet" | "speed" | "line_crossing"
    vehicle_id      INTEGER     NOT NULL     — DeepSORT track ID
    confidence      REAL        NOT NULL     — detection confidence
    speed_kmh       REAL        nullable     — only for speed violations
    snapshot        TEXT        NOT NULL     — filename of saved frame
    timestamp       TEXT        NOT NULL     — ISO-8601 UTC

The class is async-first (aiosqlite) and fully self-contained.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from sqlalchemy import (
    Column,
    Float,
    Integer,
    String,
    Text,
    func,
    select,
)
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from config import settings

logger = logging.getLogger(__name__)


# ── ORM base + model ──────────────────────────────


class _Base(DeclarativeBase):
    pass


class Violation(_Base):
    __tablename__ = "violations"

    id = Column(Integer, primary_key=True, autoincrement=True)
    plate_number = Column(String(30), nullable=True)
    violation_type = Column(String(30), nullable=False, index=True)
    vehicle_id = Column(Integer, nullable=False, index=True)
    confidence = Column(Float, nullable=False)
    speed_kmh = Column(Float, nullable=True)
    snapshot = Column(Text, nullable=False)
    timestamp = Column(
        String(30),
        nullable=False,
        default=lambda: datetime.now(timezone.utc).isoformat(),
    )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "plate_number": self.plate_number,
            "violation_type": self.violation_type,
            "vehicle_id": self.vehicle_id,
            "confidence": round(self.confidence, 3) if self.confidence else 0.0,
            "speed_kmh": self.speed_kmh,
            "snapshot": self.snapshot,
            "timestamp": self.timestamp,
            # ── aliases for backward compatibility ──
            "track_id": self.vehicle_id,
            "type": self.violation_type,
            "plate_text": self.plate_number,
            "created_at": self.timestamp,
        }


# ── Database class ─────────────────────────────────


class ViolationDB:
    """
    Async SQLite database — owns the engine, session factory, and all
    queries.  One instance lives on ``app.state.db`` for the server
    lifetime.

    Parameters
    ----------
    url : str
        SQLAlchemy async connection string.
        Default: ``sqlite+aiosqlite:///data/violations.db``
    echo : bool
        If True, log every SQL statement (noisy, useful for debugging).
    """

    def __init__(
        self,
        url: str | None = None,
        echo: bool = False,
    ) -> None:
        self._url = url or settings.database_url
        self._engine = create_async_engine(self._url, echo=echo)
        self._session = async_sessionmaker(
            self._engine,
            class_=AsyncSession,
            expire_on_commit=False,
        )

    # ── Lifecycle ──────────────────────────────────

    async def init(self) -> None:
        """Create the ``violations`` table if it doesn't exist."""
        async with self._engine.begin() as conn:
            await conn.run_sync(_Base.metadata.create_all)
        logger.info("database ready — %s", self._url)

    async def close(self) -> None:
        """Dispose the engine and release the connection pool."""
        await self._engine.dispose()
        logger.info("database connection closed")

    # ── Insert ─────────────────────────────────────

    async def insert(
        self,
        *,
        plate_number: str | None,
        violation_type: str,
        vehicle_id: int,
        confidence: float,
        speed_kmh: float | None = None,
        snapshot: str,
    ) -> dict:
        """
        Insert a single violation record.

        Returns the saved row as a dict.
        """
        row = Violation(
            plate_number=plate_number,
            violation_type=violation_type,
            vehicle_id=vehicle_id,
            confidence=confidence,
            speed_kmh=speed_kmh,
            snapshot=snapshot,
        )

        async with self._session() as session:
            session.add(row)
            await session.commit()
            await session.refresh(row)

        logger.debug(
            "inserted violation #%d  type=%s  vehicle=%d  plate=%s",
            row.id, violation_type, vehicle_id, plate_number,
        )
        return row.to_dict()

    # ── Fetch ──────────────────────────────────────

    async def fetch_all(
        self,
        *,
        violation_type: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict]:
        """
        Fetch violation records, newest first.

        Parameters
        ----------
        violation_type : optional filter ("helmet", "speed", "line_crossing")
        limit          : max rows to return
        offset         : skip N rows (for pagination)
        """
        async with self._session() as session:
            query = select(Violation).order_by(Violation.id.desc())

            if violation_type:
                query = query.where(Violation.violation_type == violation_type)

            query = query.offset(offset).limit(limit)
            result = await session.execute(query)
            rows = result.scalars().all()

        return [r.to_dict() for r in rows]

    async def fetch_stats(self) -> dict:
        """
        Aggregate violation counts grouped by type.

        Returns::

            {"helmet": 12, "speed": 5, "line_crossing": 3, "total": 20}
        """
        async with self._session() as session:
            query = (
                select(
                    Violation.violation_type,
                    func.count(Violation.id),
                )
                .group_by(Violation.violation_type)
            )
            result = await session.execute(query)
            rows = result.all()

        counts = {vtype: count for vtype, count in rows}
        counts["total"] = sum(counts.values())
        return counts


# ── Module-level convenience (backward compat) ─────
#
# These free functions match the old crud.py signatures so that
# processing/pipeline.py and routes/api.py keep working with
# minimal edits.  They use a module-level default instance that
# is replaced at startup by ``init_db()``.

_default_db: ViolationDB | None = None


async def init_db() -> None:
    """Create the default ViolationDB and initialise the table."""
    global _default_db
    _default_db = ViolationDB()
    await _default_db.init()


async def close_db() -> None:
    """Dispose the default DB engine (call on shutdown)."""
    if _default_db:
        await _default_db.close()


def get_db() -> ViolationDB:
    """Return the default instance — for use in routes / pipeline."""
    if _default_db is None:
        raise RuntimeError("Database not initialised. Call init_db() first.")
    return _default_db


async def save_violation(
    track_id: int,
    violation_type: str,
    plate_text: str | None,
    confidence: float,
    speed_kmh: float | None,
    snapshot: str,
) -> dict:
    """Backward-compatible wrapper around ViolationDB.insert()."""
    return await get_db().insert(
        plate_number=plate_text,
        violation_type=violation_type,
        vehicle_id=track_id,
        confidence=confidence,
        speed_kmh=speed_kmh,
        snapshot=snapshot,
    )


async def get_violations(
    violation_type: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> list[dict]:
    """Backward-compatible wrapper around ViolationDB.fetch_all()."""
    return await get_db().fetch_all(
        violation_type=violation_type,
        limit=limit,
        offset=offset,
    )


async def get_stats() -> dict:
    """Backward-compatible wrapper around ViolationDB.fetch_stats()."""
    return await get_db().fetch_stats()
