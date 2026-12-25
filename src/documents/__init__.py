"""Document management (M8): scanned clinical records, OCR, and patient linking.

A clinic's historical paper records, scanned to images, stored encrypted with the
same standard as core patient data (ADR-09/ADR-10). Printed/typed pages are read
by a pluggable OCR engine (`src.documents.ocr`); handwritten pages are kept as
images with staff-entered index fields, since handwriting text extraction is not
promised. A document is linked to a patient only by explicit staff confirmation
(`service.link_to_patient`) -- OCR proposes candidates, it never links -- and
every access to a document is audit-logged.
"""
