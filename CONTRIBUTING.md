# Contributing

Use Python 3.12, install the development extra, then run pytest and Ruff before submitting changes. Add regression tests for behavioral fixes, particularly changes to crossing semantics or evaluation matching.

A result change needs a new run manifest, explicit data split and honest provenance. Never replace a failing result with a hand-edited score. Keep raw videos, models, virtual environments and private footage out of commits.

The project is a local research application. Public service deployment and long-running multi-camera processing require a separate design.
