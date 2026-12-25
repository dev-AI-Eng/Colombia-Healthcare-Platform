"""The clinic protocol knowledge base (M10).

A per-clinic store of the clinic's own protocols and policies, which the
conversation generator may draw on as an additional *verified* source (ADR-02,
extended): the content is clinic-authored, rendered by code into a message, and
gated exactly like every other verified fact. It is never a substitute for the
database facts (date, doctor, site); it is one more thing the clinic itself
said, carried into a reply and traceable to the entry it came from.
"""
