"""A tapped button or list row, as the text a patient would have typed.

Every option we send is numbered, so a tap and a typed number are the same answer
(the client's design: numbers work everywhere, taps are a convenience). The row or
button id we attach ends in that number ("offer:3"), and the graph, which reads
numbers against the last message we sent, gets exactly what typing would have given
it: one path, not a second one for taps.
"""

from __future__ import annotations

from src.channels.whatsapp import Inbound


def text_for(inbound: Inbound) -> str:
    """The text the graph should read for this inbound message.

    Text is itself. A tap becomes its trailing number, or, for an id we did not number,
    the label the patient saw. A voice note or anything else is empty until it is
    transcribed, and empty reads as "not understood", which asks again.
    """
    if inbound.text is not None and inbound.choice_id is None:
        return inbound.text
    if inbound.choice_id is not None:
        tail = inbound.choice_id.rsplit(":", 1)[-1]
        return tail if tail.isdigit() else (inbound.text or "")
    return ""
