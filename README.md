# Classification Validation, Calibration and Batch Scoring

How much does the validation design change a classifier’s apparent performance? This Python workflow compares four ways to split wildfire observations from 2020–2022. It then applies Platt scaling and saves the classifier and calibrator for batch scoring.

| Holdout | Test observations |
| --- | --- |
| Random | A random subset of rows |
| Temporal | Observations from 2022 |
| Spatial | Observations from a held-out group of spatial blocks |
| Spatial and temporal | Observations from 2022 in the held-out spatial blocks |

The combined split uses training data through 2021 from spatial folds 2–4 and tests on fold 0 in 2022. The model estimates the label in the supplied dataset. Assessing wildfire risk for a new population would require evidence about sampling and label quality.

Dr Zohreh Kaheh designed and supervised the project, taught the methods and contributed to subsequent development. Ruihan Sun wrote the initial implementation as an undergraduate researcher. [Contributor details](ATTRIBUTION.md)

[Run the workflow](#run) · [Verification](VERIFICATION.md) · [Software DOI](https://doi.org/10.5281/zenodo.23312435) · [Reuse terms](LICENSE_STATUS.md)

## Synthetic validation example

![Four holdout designs and score calibration on synthetic observations](examples/validation-design.svg)

The example contains 1,800 artificial observations. On a question about a new area in a future year, the combined design keeps both the area and the year out of training. The test sizes are 360 random, 600 temporal, 360 spatial and 120 combined rows. The plot shows only non-empty bins. Small bins give noisy estimates.

After installing the requirements, run `python -m examples.preview` from the repository root. The [example](examples/preview.py) fits balanced logistic regression on 720 training rows, uses separate blocks for calibration and threshold selection, then compares predictions on the 120 combined holdout rows with the saved-model scoring command. Temporary model files are removed when the example finishes.

The [synthetic CSV](examples/synthetic.csv) is for this small demonstration only. The full workflow below also trains a random forest with a fixed bootstrap sample size of 200,000 and needs at least that many training rows. Artificial labels carry no evidence of real-world wildfire risk.

## Run

Python 3.12 was used for verification. Create an isolated Python environment, install `requirements.txt`, and run from this directory:

```bash
python -m pip install -r requirements.txt
python run_pipeline.py --data /absolute/path/to/input.csv --output outputs
```

The wrapper runs the unit tests, fits and calibrates the models, verifies the outputs and scores the data with the saved models. It stops on a failed check. Set `PORTFOLIO_NUM_THREADS` to change the default of one numerical library thread.

## Input contract

The CSV must contain `latitude`, `longitude`, `datetime`, `Wildfire`, `pr`, `rmax`, `rmin`, `sph`, `srad`, `tmmn`, `tmmx`, `vs`, `bi`, `fm100`, `fm1000`, `erc`, `etr`, `pet`, and `vpd`. Labels must be `Yes` or `No`; `tmmn` and `tmmx` are in kelvin. This workflow expects the 2020–2022 temporal design and enough spatial blocks for five folds. Input data are not distributed.

After training, score a separate compatible CSV:

```bash
python score_new_data.py --input /absolute/path/to/new_rows.csv --model-dir outputs/models --output outputs/new_scores.csv
```

For scoring, supply the same predictors with valid dates and numeric values. You can omit `Wildfire`. Load model files only from a trusted source.

## Scope of the published version

The scoring output contains the calibrated score in `wildfire_probability` and the threshold decision in `wildfire_predicted`. The threshold and the list of predictors come from the saved model metadata. The [verification record](VERIFICATION.md) describes the checks on row counts, score bounds and binary decisions.

## Continuous checks

The [GitHub Actions workflow](.github/workflows/checks.yml) runs four unit tests covering positive-class metrics, expected calibration error, the decision threshold and finite logit values at the probability limits. It also runs the synthetic preview and checks that all 120 saved-model scores and decisions match the in-memory results. The full pipeline requires the input CSV described above.

## Citation

Kaheh, Z., & Sun, R. (2026). *Classification Validation, Calibration and Batch Scoring* (Version snapshot-4bb79b1) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.23312435

[GitHub citation](CITATION.cff) · [BibTeX](CITATION.bib) · [Archive details and checksums](ZENODO_DEPOSIT.md)

Include the commit identifier when citing a later revision. See [reuse terms](LICENSE_STATUS.md) and [contribution requirements](CONTRIBUTOR_RIGHTS.md).

## Questions and corrections

[Report an issue](https://github.com/DR-ZohrehKaheh/classification-validation/issues) with the version, environment, command and a minimal example. Omit private data, credentials and unpublished results.
