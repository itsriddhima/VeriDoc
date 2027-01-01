# Dependency & Licensing Policy

- **Project license (first-party code):** `AGPL-3.0-only` (GNU Affero General Public License v3.0 only)
- **License text:** [LICENSE](../../LICENSE)
- **Third-party inventory:** [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md)
- **Effective date:** 2027-01-02
- **Decision owner:** Repository owner

---

## 1. Scope

This policy governs runtime, development, and optional dependencies, as well as hosted deployment obligations, for the VeriDoc repository.

First-party VeriDoc code is licensed under `AGPL-3.0-only`. Third-party packages, external services, pretrained models, datasets, and user-provided documents remain governed by their respective licenses.

---

## 2. Approved Licensing Routes

### 2.1 PyMuPDF (Dual-Licensed)

- `PyMuPDF` (`pymupdf`) is dual-licensed by Artifex under **GNU AGPLv3** or an **Artifex Commercial License**.
- VeriDoc explicitly adopts **GNU AGPLv3** for `PyMuPDF` and does **not** purchase or rely on an Artifex commercial license.
- All upstream copyright notices and license files installed with `PyMuPDF` must remain intact.
- Companion transitive compatibility packages pulled in by `pymupdf==2.2` (`pymupdf_layout==2.2`, `pymupdf4llm==2.2`) ship no code and omit license fields, bundled license files, and author metadata in their version `2.2` distributions (and on PyPI `2.2` JSON). They are explicitly classified as **`License: UNVERIFIED — upstream confirmation required.`** in [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md). Do not infer their version `2.2` license from `PyMuPDF` or from prior `1.x` releases; re-check on future upgrades.

### 2.2 General Dependency Categories

| Category | Examples | Status | Requirements |
| --- | --- | --- | --- |
| AGPLv3-compatible permissive | MIT, BSD-2-Clause, BSD-3-Clause, Apache-2.0, 0BSD, Zlib, CC0-1.0, PSF-2.0, MIT-CMU | Approved | Preserve copyright/license notices and update `THIRD_PARTY_NOTICES.md` on version or package changes. |
| Weak copyleft (compatible) | MPL-2.0 (e.g., `certifi`, `tqdm`) | Approved for unmodified use | Do not remove file-level MPL notices; publish source if modifying MPL-covered files. |
| Strong copyleft (AGPL-3.0) | `PyMuPDF` (AGPLv3 route) | Approved when explicitly reviewed | Confirm compatibility with `AGPL-3.0-only`; verify Section 13 source-offer obligations. |
| Incompatible / restricted | GPL-2.0-only, proprietary/closed SDKs, non-commercial-only (`NC`), missing/unknown license | **Blocked by default** | Requires explicit owner review and documented justification before merging. |

---

## 3. Commercial Hosting & Enterprise Compliance

VeriDoc permits commercial hosting, deployment, customization, and enterprise services **subject to full AGPL-3.0-only compliance**.

Operators running VeriDoc (especially modified versions) over a network must:

1. **Satisfy AGPL Section 13:** Prominently offer all users interacting remotely with the service access to the **Corresponding Source** of the exact deployed version (including all modifications) at no charge via a standard public network server.
2. **Configure immutable deployment source metadata:**
   - Local development defaults (`VERIDOC_SOURCE_CODE_URL` pointing to the repository root, `VERIDOC_DEPLOYED_REVISION` unset) keep local startup convenient and are explicitly labeled as development defaults in OpenAPI metadata.
   - Before exposing any hosted or production deployment, operators **must** configure:
     - `VERIDOC_DEPLOYED_REVISION` as the exact full 40-character hexadecimal Git commit SHA of the deployed build (short hashes, labels like `main`/`latest`, and non-hex strings are rejected; valid uppercase hex is normalized to lowercase).
     - `VERIDOC_SOURCE_CODE_URL` as an immutable permalink containing that exact 40-character SHA as a distinct URL path segment (for example, `https://github.com/itsriddhima/VeriDoc/tree/<FULL_COMMIT_SHA>`). Moving branch URLs such as `/tree/main`, different SHAs, and query/fragment-only matches are rejected at settings validation time.
     - Optionally `VERIDOC_LICENSE_URL` if hosting a copy of `LICENSE` on the same immutable revision/host.
   - Both `/legal` and the OpenAPI description reflect these configured values consistently. URL validation rejects non-HTTP(S) schemes and embedded credentials.
   - Merely exposing `/legal` or OpenAPI links does **not** by itself guarantee full AGPL compliance; operators remain responsible for ensuring the linked source is publicly accessible, complete, free of charge, and matches the running build.
3. **Never leak private data:** Corresponding Source covers program source code and build/configuration scripts—never customer data, uploaded PDFs, Qdrant indexes, SQLite databases, API keys, credentials, or `.env` secrets.
4. **Respect third-party terms separately:** Verify separate model, dataset, and external-service licenses (Ollama, Qdrant, Hugging Face models, etc.) for commercial use.

---

## 4. Review Checklist for New or Upgraded Dependencies

Before adding or upgrading a dependency in `backend/requirements.txt` or `backend/requirements-dev.txt`:

1. Inspect actual distribution metadata (`License`, `License-Expression`, classifiers, and bundled `LICENSE`/`COPYING` files) plus transitive dependencies.
2. Confirm compatibility with `AGPL-3.0-only` and with CI's Python version (`3.11`).
3. Pin exact versions (`==`) to match the existing manifest strategy.
4. Update [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md) with any new/changed packages or unresolved metadata gaps.
5. Validate installation in a fresh disposable Python 3.11 virtual environment with `python -m pip check` and run the backend test suite.
