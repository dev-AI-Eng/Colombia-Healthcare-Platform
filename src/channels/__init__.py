"""Channel layer (M4): what arrives from a messaging provider and what may be sent back.

A channel only translates. It turns a provider's payload into an `Inbound` the
conversation graph already understands, and it enforces the one outbound rule
that is the provider's rather than ours: free text only inside the 24-hour
window, an approved template outside it. It never decides what a message means
and never reads the database.
"""
