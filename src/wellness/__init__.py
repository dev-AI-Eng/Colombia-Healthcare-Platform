"""Wellness check-ins (M7): scheduled general-wellbeing templates and their replies.

General wellbeing only, explicitly out of medical-advice scope. The check-in is a
pre-approved WhatsApp template (business-initiated), never generated text, and a
patient's reply never goes through the generator/evaluator pipeline (ADR-06):
it is recorded for human staff and answered with at most a fixed acknowledgment
template. See `src.wellness.inbound` for the reply path and `src.wellness.dispatch`
for the scheduled send.
"""
