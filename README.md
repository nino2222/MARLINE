# MARLINE

**[Usage Guide](docs/USAGE.md)** · [Command options](docs/USAGE.md#options-for-run-and-custom) · [Custom data](docs/USAGE.md#use-custom-streams) · [Paper](https://doi.org/10.1109/ICDM50108.2020.00021)

MARLINE learns from multiple labelled data streams when the relationship between features and classes changes over time. It maps each new target example into the feature spaces of earlier concepts, combines their predictions with the current model’s prediction, then learns from the true label.

## Run the Holiday example

Install **JDK 21** and run these commands in a terminal. If you downloaded the ZIP, open the extracted folder and run just the last command.

```sh
git clone https://github.com/nino2222/MARLINE.git
cd MARLINE
java Marline.java
```

The first run downloads and verifies MOA and Weka. You can also [install the two files offline](docs/USAGE.md#offline-setup). No Maven build or GPU is required.

The default command runs the Holiday example with setting `122` and seed `1`. The terminal prints the path to a new folder under `results/`. Open `summary.csv` for one row per setting, `runs.csv` for individual seeds and `curve.csv` for each step of the target stream.

## Run multiple settings

Use `java Marline.java list` to find setting IDs. Pass one or more IDs after `run`. This example runs settings 110 and 122 with seeds 1–30, up to four seeds at a time.

```sh
java Marline.java run 110 122 --runs 30 --jobs 4
```

## Use your own data

Replace the paths in this working example. Each ARFF file needs numeric features in the same order and a final class attribute `{0,1}`. Repeat `--source` for more streams or omit it to train only on the target.

```sh
java Marline.java custom --target DataSets/Real/holiday.arff --source DataSets/Real/DCweekday.arff --window 38
```

## More commands

| Command | What it does |
|---|---|
| `java Marline.java list` | Print all 132 setting IDs and their parameters |
| `java Marline.java run real` | Run the 24 bike-sharing settings |
| `java Marline.java run bundled` | Run all 96 settings covered by the included data |
| `java Marline.java test` | Run the built-in tests |
| `java Marline.java help` | Show all options |

Each setting uses seed 1 by default. Settings 37–72 require a [non-similar source file](docs/USAGE.md#additional-source). The original file is unavailable. The optional generator produces a documented approximation.

## Citation

Honghui Du, Leandro L. Minku and Huiyu Zhou. [MARLINE: Multi-Source Mapping Transfer Learning for Non-Stationary Environments](https://doi.org/10.1109/ICDM50108.2020.00021). *2020 IEEE International Conference on Data Mining (ICDM)*, pp. 122–131.
