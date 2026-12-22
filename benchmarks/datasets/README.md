# Labelled NLI datasets

No labelled VeriDoc evaluation dataset was present when this benchmark pipeline
was created. Do not treat the synthetic NLI smoke cases under `config/` as a
labelled quality dataset.

To run labelled evaluation, place a legally usable, provenance-documented CSV
in this directory and pass its path with `-DatasetPath`. The required columns
are:

```csv
example_id,premise,hypothesis,label
```

`label` must be one of `entailment`, `contradiction`, or `neutral`. Record the
dataset name, version, source URL, licence, and any preprocessing in the
generated report or a companion metadata file. Dataset files are git-ignored;
do not commit licensed or private data.
