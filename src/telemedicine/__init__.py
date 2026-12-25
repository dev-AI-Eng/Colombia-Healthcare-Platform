"""Telemedicine (M9): video consultation sessions layered on confirmed appointments.

A channel extension, not a core scheduling change: the context owns its own
`telemedicine_sessions` table and references the appointment. The exit criterion
-- a confirmed telemedicine appointment yields a valid, time-boxed join link on
both sides -- is proven by `service.enable` and `service.join`.
"""
