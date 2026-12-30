import uuid
from datetime import datetime


def create_ticket(review, severity, topics):

    ticket = {

        "ticket_id": str(uuid.uuid4())[:8].upper(),

        "review": review,

        "severity": severity,

        "topics": topics,

        "status": "Open",

        "created_at": datetime.now().isoformat(
            timespec="seconds"
        )
    }

    return ticket