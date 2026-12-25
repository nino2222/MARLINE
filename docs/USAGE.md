# MARLINE Usage Guide

[README](../README.md) · [Settings](../GSResults.csv) · [Custom data](#use-custom-streams) · [Output files](#output-files) · [Offline setup](#offline-setup)

Install **JDK 21** and open a terminal in the folder containing `Marline.java` and `GSResults.csv`. The demo runs on a CPU.

## First run

```sh
java -version
javac -version
java Marline.java
```

The default command runs setting `122` with seed `1`. The terminal prints the path to the [output files](#output-files). Run `java Marline.java test` to check your installation.

The launcher downloads two pinned JARs from Maven Central on the first run. If the Java download fails, it tries `curl` over HTTPS. It verifies SHA-256 on every run, compiles into a temporary directory and puts the project's classes first on the classpath. This preserves the supplied [DoubleVector](../MARLINE/DoubleVector.java) implementation. The commands `help` and `list` work without downloads.

## Choose a setting

```sh
java Marline.java list
java Marline.java run 122
java Marline.java run 110 122 --runs 30 --jobs 4
```

IDs start at 1 after the header in [GSResults.csv](../GSResults.csv). The file records the selected hyperparameters. The runner uses them directly and keeps the datasets in file order.

| IDs | Code | Target | Training data before the target |
|---|---|---|---|
| 1–36 | `wo` | Synthetic | None |
| 37–72 | `wns` | Synthetic | An additional non-similar source |
| 73–108 | `wss` | Synthetic | `E1_s`, `E2s_s` or `E2i_s1` through `E2i_s6` in order |
| 109–120 | `wo` | London | None |
| 121–132 | `ws` | London | DC weekdays for Holiday and Weekend, DC weekends for Weekday |

You can also use a group name in place of the numeric IDs. Each setting runs with one seed by default.

| Command | Settings |
|---|---|
| `java Marline.java run real` | All 24 bike-sharing settings |
| `java Marline.java run bundled` | All 96 settings that use the included data |
| `java Marline.java run all --non-similar FILE` | All 132 settings, including those that require [an extra file](#additional-source) |

### Options for run and custom

| Option | Default | Effect |
|---|---|---|
| `--seed N` | 1 | First positive integer seed |
| `--runs N` | 1 | Number of consecutive seeds from the first seed |
| `--jobs N` | 1 | Maximum concurrent seeds for the current setting |
| `--out DIR` | New folder under `results/` | Write all three CSVs to a new directory. Existing directories are protected |

The launcher loads the selected input files into memory and shares them across runs. Each seed has its own model. Reduce `--jobs` if memory is limited. Use `--runs 30 --jobs 4` to run seeds 1 through 30 with up to four workers. With one seed, extra workers have no effect.

## Use custom streams

Start with this command to match setting 122. Change one path at a time to try your own streams. Quote paths containing spaces.

```sh
java Marline.java custom --target DataSets/Real/holiday.arff --source DataSets/Real/DCweekday.arff --window 38
```

For two sources, repeat `--source` in training order. This example uses two of the six available E2i sources.

```sh
java Marline.java custom --target DataSets/Artificial/E2i_t50.arff --source DataSets/Artificial/Source/E2i_s1.arff --source DataSets/Artificial/Source/E2i_s2.arff --segment 100
```

Supply dense, labelled ARFF files with one observation per line. Use finite numeric predictors and the same feature order in every stream. The final attribute must declare the class values `{0,1}` in this order. Missing values, sparse rows and unlabelled targets are unsupported. Here is a minimal example of the file format.

```text
@relation example
@attribute temperature numeric
@attribute humidity numeric
@attribute class {0,1}
@data
8,82,0
12,65,1
10,74,0
```

The runner trains on each complete source, then processes the target in order. It hides each target label for prediction, scores the prediction and trains on the labelled example. Omit `--source` for a target-only run. This still allows transfer from earlier target concepts after drift.

| Custom option | Default | Meaning |
|---|---|---|
| `--target FILE` | Required | Labelled target stream |
| `--source FILE` | None | One labelled source per occurrence |
| `--learner bag` or `boost` | `bag` | OzaBag or OzaBoost with Hoeffding trees |
| `--detector hddm` or `ddm` | `hddm` | HDDM-A or DDM |
| `--size K` | 13 | Positive number of trees per ensemble |
| `--theta X` | 0.90 | Forgetting factor in [0, 1] |
| `--sigma X` | 0.60 | Voting threshold in [0, 1] |
| `--window W` | Off | Score the most recent W predictions |
| `--segment L` | Full target | Restart cumulative scoring every L rows |

Select at most one of `--window` and `--segment`. Both lengths must be positive integers. They control scoring only. The drift detector controls model changes.

## Output files

By default, each run creates a new folder under `results/`. To choose a location, pass a new directory with `--out`.

```sh
java Marline.java run 122 --out results/holiday
```

| File | Contents |
|---|---|
| `summary.csv` | One row per setting, including input paths and model parameters |
| `runs.csv` | One row per setting and seed |
| `curve.csv` | One row per setting and target step. Plot `mean_accuracy` against `step` to draw a learning curve |

## Additional source

Settings 37–72 need a source file that was absent from the original release. If you have it, supply its path with `--non-similar FILE`. The runner never substitutes a generated file automatically.

If you do not have the original file, you can generate an approximate source with [this Python 3 script](../tools/generate_source.py). It uses only the standard library. The commands below generate the file, try a single setting and then run all settings.

```sh
python3 tools/generate_source.py
java Marline.java run 37 --non-similar generated/NonSimilar.arff
java Marline.java run all --non-similar generated/NonSimilar.arff
```

The script writes `generated/NonSimilar.arff` and prints its SHA-256 digest. Keep the digest to identify the generated file across runs.

## Offline setup

On a connected computer, download [MOA 2018.6.0](https://repo.maven.apache.org/maven2/nz/ac/waikato/cms/moa/moa/2018.6.0/moa-2018.6.0.jar) and [Weka dev 3.9.2](https://repo.maven.apache.org/maven2/nz/ac/waikato/cms/weka/weka-dev/3.9.2/weka-dev-3.9.2.jar). Copy the two files into the following paths under the repository root, then run `java Marline.java test`.

```text
.marline/lib/moa-2018.6.0.jar
.marline/lib/weka-dev-3.9.2.jar
```

## Troubleshooting

| Symptom | What to check |
|---|---|
| Cannot find `Marline.java` | Open a terminal in the extracted repository folder |
| Missing compiler or unsupported Java version | Check that `java` and `javac` both point to JDK 21 |
| Download or SHA-256 error | Replace the affected JAR with the pinned version above. Check [the expected hashes](../cli/dependencies.sha256) |
| ARFF input error | Check the reported line, field count and final class declaration. Use a separate source and target |
| Output directory exists | Choose a fresh path or omit `--out` |
