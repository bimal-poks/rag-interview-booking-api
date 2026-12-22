from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import ValidationError
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import Booking
from app.schemas import BookingDetails

BOOKING_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "book_interview",
        "description": "Book an interview. Call only after the user has given all four fields.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "email": {"type": "string"},
                "date": {"type": "string", "description": "YYYY-MM-DD"},
                "time": {"type": "string", "description": "HH:MM, 24-hour"},
            },
            "required": ["name", "email", "date", "time"],
        },
    },
}


def create_booking(
    db: Session, session_id: str, arguments: dict[str, Any], timezone: str
) -> tuple[str, BookingDetails | None]:
    """Validate LLM output before storing it. Returns (reply, booking)."""
    try:
        details = BookingDetails.model_validate(arguments)
    except ValidationError as exc:
        fields = ", ".join(sorted({str(e["loc"][0]) for e in exc.errors()}))
        return f"I couldn't book that yet. Please check: {fields}.", None

    now = datetime.now(ZoneInfo(timezone)).replace(tzinfo=None)
    if datetime.combine(details.date, details.time.replace(tzinfo=None)) <= now:
        return "That time is in the past. Please choose a future date and time.", None

    db.add(Booking(session_id=session_id, **details.model_dump()))
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        return "That interview is already booked.", None
    reply = (
        f"Interview booked for {details.name} ({details.email}) on "
        f"{details.date} at {details.time:%H:%M}."
    )
    return reply, details
