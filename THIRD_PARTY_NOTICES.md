# Third-Party Notices

VeriDoc's first-party source code is licensed under the **GNU Affero General Public License v3.0 only** (`AGPL-3.0-only`). See [LICENSE](LICENSE).

Third-party software packages, external services, machine-learning models, datasets, and user-provided documents remain licensed under their **own respective terms** and are **not** relicensed under VeriDoc's `AGPL-3.0-only` license.

This inventory reflects the exact Python distributions inspected in the backend environment (`backend/.venv`, Python 3.13.17) on 2027-01-02 alongside `backend/requirements.txt` and `backend/requirements-dev.txt`. It is provided for transparency and compliance tracking and is not legal advice.

---

## 1. Copyleft Runtime Dependency (AGPLv3 Option Selected)

| Package | Version | License Selected | Upstream Notes |
| --- | --- | --- | --- |
| `PyMuPDF` (`pymupdf`) | `2.2` | **GNU AGPLv3** *(dual-licensed: GNU AFFERO GPL 3.0 or Artifex Commercial License)* | VeriDoc uses PyMuPDF under the **GNU AGPLv3** option and does **not** hold an Artifex commercial license. Bundled upstream license notices (`COPYING`, `licenses/GNU_AFFERO_GPL_3.0.txt`) are preserved in the installed distribution. |

---

## 2. Companion / Unverified Transitive Packages

Both packages below are pulled in transitively by `PyMuPDF==2.2`. Each must be evaluated independently from `PyMuPDF`; the absence of license metadata on version `2.2` does **not** establish that either package inherits `PyMuPDF`'s license or Artifex's terms.

| Package | Version | Classification | Evidence Examined & Remaining Uncertainty |
| --- | --- | --- | --- |
| `pymupdf_layout` (`pymupdf-layout`) | `2.2` | **License: UNVERIFIED — upstream confirmation required.** | Installed wheel contains no code and only `INSTALLER`, `METADATA`, `RECORD`, `WHEEL` (no `LICENSE`, `COPYING`, or `NOTICE`). Both installed `METADATA` and PyPI `2.2` JSON (`https://pypi.org/pypi/pymupdf-layout/2.2/json`) omit `license`, `license_expression`, `license_files`, `author`, `project_urls`, and `classifiers`. Its `METADATA` text describes it as an empty compatibility package required by `pymupdf-2.x` to avoid a pip upgrade bug from `1.x`. (For historical reference only, prior version `1.28.2` declared `Dual Licensed - GNU AFFERO GPL 3.0 or Artifex Commercial License`, Author `Artifex`, Source `https://github.com/ArtifexSoftware/pymupdf_layout`, and latest `2.3` metadata likewise omits license fields. Prior-version metadata does not verify version `2.2`.) |
| `pymupdf4llm` (`pymupdf4llm`) | `2.2` | **License: UNVERIFIED — upstream confirmation required.** | Installed wheel contains no code and only `INSTALLER`, `METADATA`, `RECORD`, `WHEEL` (no `LICENSE`, `COPYING`, or `NOTICE`). Both installed `METADATA` and PyPI `2.2` JSON (`https://pypi.org/pypi/pymupdf4llm/2.2/json`) omit `license`, `license_expression`, `license_files`, `author`, `project_urls`, and `classifiers`. Its `METADATA` text describes it as an empty compatibility package required by `pymupdf-2.x` to avoid a pip upgrade bug from `1.x`. (For historical reference only, prior version `1.28.2` declared `Dual Licensed - GNU AFFERO GPL 3.0 or Artifex Commercial License`, Author `Artifex`, Source `https://github.com/pymupdf/pymupdf4llm`, and latest `2.3` metadata likewise omits license fields. Prior-version metadata does not verify version `2.2`.) |

Nothing in this section changes `PyMuPDF==2.2`'s explicit selection under GNU AGPLv3 (Section 1).

---

## 3. Declared Runtime Dependencies (`backend/requirements.txt`)

| Package | Version | License (from distribution metadata) |
| --- | --- | --- |
| `alembic` | `1.20.1` | MIT |
| `annotated-doc` | `0.0.7` | MIT |
| `annotated-types` | `0.8.0` | MIT |
| `anyio` | `4.16.0` | MIT |
| `click` | `8.5.1` | BSD-3-Clause |
| `fastapi` | `0.165.0` | MIT |
| `flatbuffers` | `25.12.19` | Apache-2.0 |
| `h11` | `0.16.0` | MIT |
| `httptools` | `0.9.0` | MIT |
| `httpx` | `0.29.0` | BSD-3-Clause |
| `huggingface-hub` | `1.33.0` | Apache-2.0 |
| `idna` | `3.20` | BSD-3-Clause |
| `Mako` | `1.4.3` | MIT |
| `MarkupSafe` | `3.0.4` | BSD-3-Clause |
| `networkx` | `3.6.1` | BSD-3-Clause |
| `numpy` | `2.4.6` | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| `onnxruntime` | `1.32.0` | MIT |
| `opentelemetry-api` | `1.45.2` | Apache-2.0 |
| `packaging` | `26.4` | Apache-2.0 OR BSD-2-Clause |
| `protobuf` | `7.36.2` | BSD-3-Clause |
| `psutil` | `7.2.2` | BSD-3-Clause |
| `pydantic` | `2.14.4` | MIT |
| `pydantic-settings` | `2.16.3` | MIT |
| `pydantic_core` | `2.50.5` | MIT |
| `PyMuPDF` | `2.2` | GNU AGPLv3 *(see Section 1)* |
| `pypdf` | `7.2.0` | BSD-3-Clause |
| `python-dotenv` | `1.2.4` | BSD-3-Clause |
| `python-multipart` | `0.0.34` | Apache-2.0 |
| `PyYAML` | `6.0.4` | MIT |
| `qdrant-client` | `1.20.0` | Apache-2.0 |
| `SQLAlchemy` | `2.1.9` | MIT |
| `starlette` | `1.10.0` | BSD-3-Clause |
| `tabulate` | `0.10.0` | MIT |
| `tokenizers` | `0.23.3` | Apache-2.0 |
| `typing-inspection` | `0.4.5` | MIT |
| `typing_extensions` | `4.16.0` | PSF-2.0 |
| `uvicorn` | `0.55.0` | BSD-3-Clause |
| `watchfiles` | `1.3.0` | MIT |
| `websockets` | `17.4` | BSD-3-Clause |

---

## 4. Declared Development Dependencies (`backend/requirements-dev.txt`)

| Package | Version | License (from distribution metadata) |
| --- | --- | --- |
| `pytest` | `9.2.0` | MIT |

---

## 5. Other Transitive Packages Observed in `backend/.venv`

These packages were installed transitively (not directly listed in `backend/requirements.txt` or `backend/requirements-dev.txt`). Exact sets may vary by platform and Python version.

| Package | Version | License |
| --- | --- | --- |
| `certifi` | `2026.11.20` | MPL-2.0 |
| `charset-normalizer` | `3.5.3` | MIT |
| `colorama` | `0.4.6` | BSD |
| `fastembed` | `0.9.1` | Apache-2.0 |
| `filelock` | `4.3.3` | MIT |
| `fsspec` | `2026.9.0` | BSD-3-Clause |
| `grpcio` | `1.86.0` | Apache-2.0 |
| `h2` | `4.4.1` | MIT |
| `hf-xet` | `1.8.0` | Apache-2.0 |
| `hpack` | `4.2.0` | MIT |
| `httpcore` | `1.0.9` | BSD-3-Clause |
| `hyperframe` | `6.1.0` | MIT |
| `iniconfig` | `2.3.1` | MIT |
| `loguru` | `0.7.3` | MIT |
| `mmh3` | `5.3.2` | MIT |
| `pillow` | `13.0.0` | MIT-CMU |
| `pip` | `26.3` | MIT |
| `pluggy` | `1.7.0` | MIT |
| `portalocker` | `4.4.2` | BSD-3-Clause |
| `py_rust_stemmers` | `0.1.8` | MIT *(per bundled `licenses/LICENSE`: Copyright (c) 2024 qdrant; wheel `METADATA` lacks a `License` field)* |
| `Pygments` | `2.21.0` | BSD-2-Clause |
| `requests` | `2.34.2` | Apache-2.0 |
| `setuptools` | `65.5.0` | MIT |
| `tqdm` | `4.70.1` | MPL-2.0 AND MIT |
| `urllib3` | `2.8.0` | MIT |
| `win32_setctime` | `1.2.1` | MIT *(Windows-only)* |

---

## 6. External Services, Models, Datasets, and User Content

The following components are **not** bundled as VeriDoc first-party source code and remain governed by their own upstream licenses and terms of use:

- **External runtimes/services:** Ollama, Qdrant (consult upstream distributions/docker images for exact license notices).
- **Pretrained ML models:** e.g., `cross-encoder/nli-MiniLM2-L6-H768`, `nomic-embed-text`, and any benchmarked models (consult each model card/repository before redistribution or commercial deployment).
- **Benchmark/reference datasets:** e.g., ANLI (`benchmarks/datasets/raw_metadata/anli_LICENSE.txt`), RAGTruth (`benchmarks/datasets/raw_reference/ragtruth/LICENSE`), and synthetic corpus source documents (each carries its own license; non-commercial or share-alike datasets must not be treated as MIT/AGPL software).
- **User-uploaded PDFs and fetched web pages:** Remain the property of their respective owners/publishers and are never covered by VeriDoc's license or distributed with VeriDoc's source code.
