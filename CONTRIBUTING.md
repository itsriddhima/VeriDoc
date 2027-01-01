# Contributing to VeriDoc

Thank you for contributing to VeriDoc.

## License & Contributions

VeriDoc's first-party code is licensed under the **GNU Affero General Public License v3.0 only** (`AGPL-3.0-only`). See [LICENSE](LICENSE).

By submitting a pull request, patch, or other contribution to VeriDoc, you agree that:

1. Your contribution is your original work or you have the legal right and permission to submit it.
2. Your contribution will be licensed under **`AGPL-3.0-only`** (same license as the repository) and may be redistributed and hosted under those terms.
3. You have not included proprietary code, restricted datasets, or third-party assets under incompatible licenses.

## Dependencies

Before adding or changing any dependency, review [docs/licensing/DEPENDENCY_POLICY.md](docs/licensing/DEPENDENCY_POLICY.md) and update [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) as needed. Note that `PyMuPDF` is used under its **GNU AGPLv3** license option.

## Engineering & Safety Practices

1. Verify claims against actual code, diffs, tests, and benchmark JSON outputs.
2. Register meaningful failures in [docs/engineering/FAILURE_ANALYSIS.md](docs/engineering/FAILURE_ANALYSIS.md) instead of hiding them.
3. Record material design choices as a new sequential `ADR-NNN` under `docs/architecture/decisions/`.
4. For substantial changes, open an issue describing the problem and proposed approach before submitting a PR.
5. Never commit private PDFs, customer data, `.env` files, secrets, model weights, SQLite databases, or Qdrant runtime data.
6. Run `python -m pip check` and the backend test suite before opening a PR.
