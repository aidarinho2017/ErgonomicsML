# Contributing to ErgoGuard AI

Thank you for helping improve ErgoGuard. Contributions should keep the project local, readable,
reproducible, and honest about what the model can infer.

## Before opening an issue

- Search existing issues first.
- Use the provided templates for bugs and focused proposals.
- Do not upload identifiable recordings or participant data without documented consent.
- Report security problems privately as described in [SECURITY.md](SECURITY.md).

## Development setup

```bash
git clone https://github.com/aidarinho2017/ErgonomicsML.git
cd ErgonomicsML
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q
```

Run the app with `python src/web_app.py`, then open [http://localhost:8000](http://localhost:8000).

## Pull requests

1. Create a focused branch from `main`.
2. Keep the change small and explain why it is needed.
3. Add or update a test for changed behavior.
4. Run `python -m pytest -q` before submitting.
5. Update documentation when setup, behavior, results, or limitations change.
6. Include actual measurements for model or performance claims.

For model changes, preserve participant-disjoint splitting and report accuracy, precision, recall,
and F1 on the same validation split. Do not select a model using the held-out test set. New datasets
must document source, license, consent basis, label definition, and known limitations.

Accounts, dashboards, cloud AI APIs, tracking, and unrelated product features are intentionally
out of scope. By contributing, you agree that your contribution is licensed under AGPL-3.0.
