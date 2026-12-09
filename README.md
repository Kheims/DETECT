<h1 align="center">DETECT</h1>

<h3 align="center">
  <b>DE</b>sign defec<b>T</b> <b>E</b>valuation and <b>C</b>lassification <b>T</b>oolkit
</h3>

<div align="center">

[![Paper](https://img.shields.io/badge/Paper-IST%202026-2f6f9f?style=flat&labelColor=gray)](https://doi.org/10.1016/j.infsof.2026.108242)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25023287-2f6f9f?style=flat&labelColor=gray)](https://doi.org/10.5281/zenodo.25023287)
[![Data](https://img.shields.io/badge/Data-MLCQ-2f6f9f?style=flat&labelColor=gray)](https://doi.org/10.5281/zenodo.3666840)
[![Python](https://img.shields.io/badge/Python-3.13%2B-2f6f9f?style=flat&labelColor=gray&logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/github/license/Kheims/DETECT?style=flat&color=2f6f9f&labelColor=gray)](LICENSE)

</div>

---

DETECT trains and evaluates 17 detectors of four code smells (Long Method, Data Class, Blob and Feature Envy) on the MLCQ dataset [1]. Every model goes through the same preprocessing, labels, folds and metrics, and one entry point runs each model from a YAML configuration.

![Pipeline overview](docs/diagrams/pipeline_overview.svg)

## Models

| Family | Input | Models |
|---|---|---|
| Classical ML | 21 OO metrics from DesigniteJava [3] | Random Forest, SVM, XGBoost, Decision Tree, J48, KNN, MLP, Naive Bayes |
| Sequences | 512-token chunks of the code | LSTM, BiLSTM, BiLSTM with attention, GRU, CNN, CodeBERT |
| Graphs | AST of each snippet | GCN, GAT, GraphSAGE |

## Setup

```bash
git clone https://github.com/Kheims/DETECT.git && cd DETECT
uv sync
```

Requires Python 3.13+, Java 17+ (for DesigniteJava) and [uv](https://docs.astral.sh/uv/). The first `java` in `PATH` must be Java 17 or later. The CodeBERT runs download `microsoft/codebert-base` from the Hugging Face Hub at the first run.

## Dataset

MLCQ [1] lists 14,739 reviews of 4,770 Java snippets. It gives the location of each snippet on GitHub and does not hold the code. `data/` holds the original table and two files with the code:

| File | Content |
|---|---|
| `MLCQCodeSmellSamples.csv` | the reviews and the location of each snippet, from Zenodo record [3666840](https://zenodo.org/records/3666840) |
| `MLCQCodeSmellSamples.json` | original dataset: 13,456 reviews of 4,367 snippets, with the code |
| `mlcq_complete/MLCQCodeSmellSamples.json` | complete dataset: 14,739 reviews of 4,770 snippets, with the code |

GitHub no longer serves 403 snippets at the location of the CSV, because their repository was renamed, moved or deleted. We found 343 of them in another GitHub repository that holds the same commit and 60 in the [Software Heritage](https://www.softwareheritage.org) archive. `data/mlcq_complete/missing_samples.csv` maps each original repository to the new one.

Three scripts rebuild the two files with code from the CSV:

```bash
uv run python scripts/data/extract_mlcq_snippets.py
uv run python scripts/data/check_mlcq_availability.py
uv run python scripts/data/build_mlcq_complete.py
```

## Training

Each model is one command. The pipeline caches every stage, so only the first run of a family pays for the preprocessing.

```bash
# classical ML on 21 OO metrics from DesigniteJava
for model in rf svm xgboost dt knn j48 mlp nb; do
  uv run python main.py --config config/experiments/classical_${model}_pipeline.yml
done

# sequence models on 512-token chunks (GPU recommended)
for model in lstm bilstm bilstm_plain gru cnn codebert; do
  uv run python main.py --config config/experiments/sequence_${model}_pipeline.yml
done

# graph neural networks on the AST of each snippet
for model in gcn gat graphsage; do
  uv run python main.py --config config/experiments/gnn_${model}_pipeline.yml
done
```

The 17 models share the same snippets and the same folds (10 seeds x 5 stratified folds). On the validation part, the pipeline picks the grid point of the classical models, stops the training of the neural models and tunes one threshold per smell.

`config/experiments/gnn_ablation.yml` trains 48 graph models (3 architectures x 2 losses x 2 edge sets x 2 node feature sets x Word2Vec tokens or not) on the five folds of seed 42.

### Label rules

The normalization stage turns the reviews of a snippet into one label per smell. DS1 and DS2 are the two rules of Madeyski and Lewowski [2].

| Rule | A smell is present when | Override |
|---|---|---|
| DS1 (default) | the median severity is minor, major or critical | none |
| DS2 | the median severity is major or critical | `--normalization.rule=ds2` |
| majority | more than half of the reviews give minor, major or critical | `--normalization.method=majority` |

### Complete dataset

The configs read the original dataset. Add this override to read the complete dataset:

```bash
--normalization.input_json=data/mlcq_complete/MLCQCodeSmellSamples.json
```

Give each combination of a rule and a dataset its own artifacts folder. For example, DS2 on the complete dataset:

```bash
ROOT=artifacts/ds2_4770
OPTS="--normalization.rule=ds2 --normalization.input_json=data/mlcq_complete/MLCQCodeSmellSamples.json"
for config in config/experiments/{classical,sequence,gnn}_*_pipeline.yml; do
  uv run python main.py --config $config --run.artifacts_root=$ROOT $OPTS
done
```

On a Slurm cluster, `scripts/slurm/submit_benchmark.sh $ROOT $OPTS` submits the 17 models as job arrays. Any other YAML key can be set on the command line as `--<section>.<key>=<value>`, for example `'--ablation.seeds=[42,43]'`.

## Scores

```bash
uv run python scripts/cv/eval_eligible.py --config config/experiments/benchmark.yml --eligible_eval.root=$ROOT \
  --eligible_eval.input_json=$(ls $ROOT/cache/normalization/*/normalized*.json)
uv run python scripts/cv/summarize_cv.py $ROOT/benchmark --folds $(ls $ROOT/cache/folds/*/folds.json)
```

The first script scores each smell on the snippets of its level: methods for Long Method and Feature Envy, classes for Data Class and Blob. The second script gives the mean MCC, F1 and PR-AUC of each model over the 50 runs, with the 95% interval.

## Results

`results/` holds the records of our runs for each label rule and each dataset: the 50 runs of each of the 17 models, the folds and the summary. The summary script reads them without any training:

```bash
uv run python scripts/cv/summarize_cv.py results/ds1_4367/benchmark --folds results/ds1_4367/folds.json
```

A run writes its outputs to its artifacts folder, and `scripts/collect_results.sh` copies the records of that folder to `results/`.

## Pipeline stages

- Normalization: aggregates the reviews of each snippet into one binary label per smell.
- Metric extraction: DesigniteJava [3] computes 21 OO metrics for each snippet.
- Token dataset: a regex tokenizer or the CodeBERT tokenizer reads each snippet as consecutive 512-token chunks.
- AST construction: the ANTLR Java 8 grammar parses each snippet into a syntax tree with 202 node types, converted to PyTorch Geometric graphs.
- Folds: the train, validation and test parts of every seed and fold, built once over the snippets that have an AST.
- Caching: each stage has a SHA-256 fingerprint of its inputs, and the pipeline skips a stage whose inputs did not change.

## Project structure

```
main.py              # entry point
config/              # defaults.yml and one YAML per experiment
mlcq_graphs/         # pipeline, models, training, evaluation
scripts/             # stages run by the pipeline
  data/              # MLCQ extraction
  cv/                # scores and summaries
  slurm/             # cluster job scripts
tools/               # DesigniteJava and the ANTLR Java grammar
data/                # MLCQ table, original and complete datasets
results/             # records, folds and summaries of our runs
```

The branch [`pretraining`](https://github.com/Kheims/DETECT/tree/pretraining) holds the self-supervised pre-training experiments with a GNN encoder.

## References

[1] Madeyski, L. and Lewowski, T. MLCQ: Industry-Relevant Code Smell Data Set. Evaluation and Assessment in Software Engineering (EASE), 342-347 (2020). doi:10.1145/3383219.3383264. Data: doi:10.5281/zenodo.3666840

[2] Madeyski, L. and Lewowski, T. Detecting code smells using industry-relevant data. Information and Software Technology 155, 107112 (2023). doi:10.1016/j.infsof.2022.107112

[3] Sharma, T. DesigniteJava. Zenodo (2018). doi:10.5281/zenodo.2566861. Source: https://github.com/tushartushar/DesigniteJava

## Citation

If you use DETECT, please cite our survey:

```bibtex
@article{mesbah2026survey,
  title={A survey on code smells detection using machine learning techniques},
  author={Mesbah, Djamel and El Madhoun, Nour and Al Agha, Khaldoun and Zouaoui, Anis},
  journal={Information and Software Technology},
  volume={198},
  pages={108242},
  year={2026},
  publisher={Elsevier},
  doi={10.1016/j.infsof.2026.108242}
}
```

If you use the data, please cite MLCQ [1]. The code of each release is archived on Zenodo: doi:[10.5281/zenodo.25023287](https://doi.org/10.5281/zenodo.25023287).

## Licence

MIT, see [LICENSE](LICENSE). `data/` comes from MLCQ [1] (CC BY 4.0), `tools/designite.jar` is DesigniteJava [3] (Apache License 2.0) and `tools/antlr/` holds the Java grammar of [grammars-v4](https://github.com/antlr/grammars-v4) (BSD).
