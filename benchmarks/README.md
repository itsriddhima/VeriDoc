# VeriDoc isolated benchmark pipeline

This tooling is isolated from `backend/` and uses the separate Python 3.11 NLI
environment. It does not change production dependencies or interfaces.

## Candidates and evidence status

No NLI implementation, prior model identifier, or labelled quality dataset was
found in the repository. The candidates are pinned to public Hugging Face model
snapshots so runs do not silently follow a moving `main` branch:

- `cross-encoder/nli-MiniLM2-L6-H768`
  (`b95119ce93d3e065de6214e38cd4a97b0f2f2c6d`)
- `cross-encoder/nli-deberta-v3-small`
  (`fa2804872c3b4bd748f38c0185cc85775361e735`)

These are benchmark defaults, not previously selected VeriDoc production
models. The pipeline loads one candidate per Python process, sequentially, and
uses CPU float32 inference. Each NLI run records loading, warm-up, repeated
single-pair latency, throughput, sampled peak RSS, smoke predictions, and model
revision. Download time is reported separately from deserialization time;
latency includes tokenization plus model inference. Smoke inputs have no gold
labels and are never scored as accuracy.

No labelled NLI dataset is included. `datasets/README.md` documents the
optional local CSV format. When supplied, the pipeline calculates accuracy,
macro-F1, and per-class precision/recall. Without one, quality evaluation is
explicitly marked incomplete.

## Environment

The default interpreter is `C:\Users\Riddhi\venvs\veridoc-nli\Scripts\python.exe`.
Override it with `-PythonPath` if the environment lives elsewhere. The
environment stage checks Python 3.11, imports, package versions, `pip check`,
RAM, CPU threads, and CUDA availability. CUDA being unavailable is expected;
all model inference is forced to CPU.

## Run stages

From the repository root in PowerShell:

```powershell
.\run_benchmarks.ps1
.\run_benchmarks.ps1 -Stage environment
.\run_benchmarks.ps1 -Stage nli-smoke
.\run_benchmarks.ps1 -Stage minilm
.\run_benchmarks.ps1 -Stage deberta
.\run_benchmarks.ps1 -Stage providers
.\run_benchmarks.ps1 -Stage report
.\run_benchmarks.ps1 -Stage tests
```

Pass a labelled dataset without copying it into Git:

```powershell
.\run_benchmarks.ps1 -DatasetPath C:\private-data\veridoc_nli.csv
```

`all` runs diagnostics, each model sequentially (smoke, performance, then
labelled evaluation if a dataset was provided), optional generation-provider
requests, and report generation. Individual stages do not rerun unrelated
model work. A model candidate can download its pinned weights if they are not
cached; it must finish and release its process before the other candidate
starts. No two transformer models are loaded simultaneously.

## Generation-provider checks

The provider harness sends only the small synthetic cases in
`config/provider_cases.json`; it never reads backend documents. Configure
`GROQ_API_KEY` and/or `GEMINI_API_KEY` in the process environment. Before any
request, also set `VERIDOC_BENCHMARK_FREE_TIER_CONFIRMED=1` only after confirming
that the configured account/project is using free-tier access and paid billing
is not enabled. Keys are sent in request headers and are not written to reports. Groq uses
`openai/gpt-oss-120b`; Gemini uses `gemini-4-hydrogen`. Availability and free
quota cannot be verified without credentials. Missing credentials result in a
reported skip; a key without the explicit free-tier confirmation also skips all
calls. HTTP 429 responses are recorded without retrying; the affected
provider is not called again in that run.

The provider harness records response validity and transparent phrase/quote
checks for the synthetic cases. These checks are not a semantic judge:
unsupported novel claims and output consistency require manual review (one
request per case is made to avoid consuming extra quota). They must not be
presented as comprehensive provider-quality scores.

## Outputs

The pipeline writes:

- `results/results.json`
- `results/nli_results.csv`
- `results/provider_results.csv`
- `reports/benchmark_report.md`

Intermediate environment, per-model, and provider records are also written
under `results/`. Generated results/reports and local dataset files are
git-ignored. Reports include statuses and distinguish smoke, measured
performance, labelled quality, provider checks, skipped work, and failures.

The benchmark does not freeze model interfaces or choose a production model.
Review the quality dataset, CPU/RAM results, provider results, and manual
evaluation before making that decision.
