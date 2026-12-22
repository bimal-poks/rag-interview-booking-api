from datetime import date, datetime, time, timezone

from sqlalchemy import UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(primary_key=True)
    filename: Mapped[str]
    chunking_strategy: Mapped[str]
    chunk_count: Mapped[int]
    size_bytes: Mapped[int]
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class Booking(Base):
    __tablename__ = "bookings"
    __table_args__ = (UniqueConstraint("email", "date", "time"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[str]
    name: Mapped[str]
    email: Mapped[str]
    date: Mapped[date]
    time: Mapped[time]
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
