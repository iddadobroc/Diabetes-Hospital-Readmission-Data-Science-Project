# Diabetes Hospital Readmission — which patients to follow up first

NOVA IMS, Enterprise Data Science Bootcamp 2026, group project **EDSB26_G19**.

| Student | Number |
|---|---|
| Davide Corbo | 20251702 |
| Luis Alcaide | 20251865 |
| Carlota Camarate | 20251901 |
| Libi Goren | 20250932 |

**Decision.** At discharge, the Director of Care Quality of a hospital network must decide
which diabetic patients get extra follow-up, with capacity for only some of them.
**Answer of the project.** A calibrated model ranks the discharges by their risk of an
inpatient readmission within 30 days: following up the riskiest 10% reaches **442 of
1,698 readmissions** on test patients the model never saw, **161 more than the LACE
clinical score** and 272 more than choosing at random.

| | Link |
|---|---|
| Live demo (Gradio Space) | `https://huggingface.co/spaces/davidecorbo/diabetes-readmission-app` |
| Model repository and card | `https://huggingface.co/davidecorbo/diabetes-readmission-model` · [docs/model_card.md](docs/model_card.md) |
| How to use the demo | [docs/demo_guide.md](docs/demo_guide.md) · [PDF](docs/demo_guide.pdf) (tabs, worklist CSV format, five-minute demo script) |
| Every column of the data | [docs/data_dictionary.md](docs/data_dictionary.md) · [PDF](docs/data_dictionary.pdf) (meaning, values, use in the model) |
| Every methodological decision | [docs/decision_log.md](docs/decision_log.md) (D-001 to D-039) |
| Course brief and project plan | [docs/](docs/) |

## Results

Measured **once** on the test patients (14,902 discharges of 10,484 patients, 15% of the
patients, held out from every fit and choice; decision log D-039):

| Ranking method | PR-AUC | ROC-AUC | Readmissions reached with 10% capacity |
|---|---:|---:|---:|
| **XGBoost, calibrated (final)** | **0.253** | **0.687** | **442** |
| Logistic regression | 0.227 | 0.676 | 411 |
| LACE index (clinical score) | 0.145 | 0.580 | 281 |
| Random order | 0.114 | 0.500 | 170 |

- **Uncertainty:** PR-AUC 0.253, 95% interval by patient 0.229 to 0.281; +0.107 over LACE (0.089 to 0.128).
- **Calibrated:** mean estimated risk 11.5% against 11.4% observed; every risk decile within 1.6 pp.
- **Tiers by capacity:** High = riskiest 10% of discharges (29.0% of them are readmitted, 27% of all readmissions); High + Medium = 30% of discharges, 53% of readmissions.
- **19 of 37 features:** a vote of four feature-selection methods, run again inside every fit, keeps 19 features (D-038); the same recipe on all 37 features scores 0.249 on the same test patients. Over 25 grouped folds of train + validation (`DC_Models/08_repeated_cv_v1_vs_v2`) the two recipes are equivalent: PR-AUC +0.001 (−0.002 to +0.004), readmissions reached with 10% capacity +0.4 per 1,491 calls (−8 to +9). The gain is a simpler model, not a better ranking.
- **Quality gate** fixed before the test was opened: passed on all four lines.
- **Fairness:** calibration holds within 0.7 pp in every race, age and gender group with 500+ test discharges; the High tier reaches 18% (80 and over) to 41% (under 50) of each group's readmissions.
- **Earlier model (v1, D-032):** test PR-AUC 0.238 on a 60/20/20 split whose test set had been opened twice; the whole model selection was therefore run again, blind, on a new 70/15/15 split (D-039). The two test sets hold different patients, so the numbers are not a like-for-like comparison.
- **Limits:** the model ranks risk, it does not prove that follow-up prevents readmissions; 1999-2008 US data; readmissions outside the network are recorded as "no"; the team's choices were informed by the v1 results, so the test is not perfectly blind. See the [model card](docs/model_card.md).

The figures of the report and of the app are in [reports/figures/](reports/figures/), in the IBCS notation.

## How it works

```mermaid
flowchart LR
    A[UCI data<br/>fetched + SHA-256] --> B[clean, prepare_features<br/>src/features.py]
    B --> C[patient-grouped, stratified split<br/>70/15/15, fingerprints]
    C --> D[feature + model selection<br/>DC_Models/05, 06]
    D --> E[final recipe, calibration,<br/>gate, one test<br/>DC_Models/07]
    E --> F[train.py + tests +<br/>check_quality.py<br/>GitHub Actions]
    F -->|tag v*| G[GitHub release]
    F -->|tag v*| H[HF model repo<br/>same tag]
    H --> I[Gradio Space<br/>loads that version]
```

1. **Data audit and cleaning** (`notebooks/`, `src/data_prep.py`, `src/features.py`): `?` is missing, `None` in the lab tests is "not measured" (D-001); death and hospice discharges removed because their outcome cannot be observed (D-004, D-005); diagnoses grouped as in Strack et al. (2014); every rule is a row-by-row function tested in `tests/`.
2. **No leakage by patient**: 71,518 patients have 101,766 encounters, so every split and cross-validation is grouped on `patient_nbr` (D-010, D-017); everything learned from data sits inside a scikit-learn `Pipeline` (D-014). The split is 70/15/15 of the patients, stratified on the target (`split_stratified_by_patient`, seed 2026, D-039).
3. **Model selection** (`DC_Models/06_model_exploration_v2`): linear models, EBM, random forests, four boosting libraries, a survival model (XGBoost AFT), a Keras network and an ensemble, tuned on grouped CV of the training rows and compared on validation (D-015, D-019). Run first on the 60/20/20 split of v1 (`02_model_exploration`), then again, blind, on the new split (D-039): tuned XGBoost stays, as no other model beats it in at least 4 of 5 folds and by at least 0.005 mean PR-AUC.
4. **Feature selection** (`notebooks/04_feature_selection`, `DC_Models/05_feature_selection_v2`): four methods (filter, L1, recursive elimination, random forest) vote on each feature; the model keeps the features with at least 3 votes, voted again inside every fit (D-038). Adopted because it is not worse on validation (PR-AUC +0.005, paired 95% interval -0.002 to +0.014): the deployed model uses 19 of the 37 features.
5. **Final model** (`DC_Models/07_final_model_v2`): tuned XGBoost with the feature selection, isotonic calibration (option chosen on validation before the test), tiers by capacity, baselines, TreeSHAP explanations, fairness audit, then the test set once (D-039). The v1 model is documented in `DC_Models/03_final_model` (D-032).
6. **Challenger** (`DC_Models/04_tabpfn_colab`, Google Colab, L4 GPU): on the validation set of v1, TabPFN-3.5 with the whole train as context ranks better than XGBoost (PR-AUC 0.244 against 0.226; paired patient bootstrap +0.010 to +0.025); XGBoost stays deployed (serving cost, explanations, licence, single test, D-037).
7. **Pipeline** (`.github/workflows/ml-pipeline.yml`, course W9-W10): data tests, `train.py`, model tests, quality gate on every push; a `v*` tag publishes the release, the Hugging Face model and the Space.

## Repository

| Path | What |
|---|---|
| `src/` | Shared code imported by notebooks, `train.py` and the app: `data_prep.py` (loading), `features.py` (cleaning, derived features, split, fingerprints), `preprocessing.py` (pipelines), `models.py` (AFT, CatBoost, Keras wrappers), `evaluation.py` (metrics), `calibration.py` (calibration, capacity cut-offs), `final_model.py` (the final recipe, gate, LACE baseline), `scoring.py` (risk, tiers, reasons for new discharges), `selection.py` (feature selection, D-038), `search.py` (the model families and their search spaces, shared by the model exploration notebooks, D-039), `ibcs.py` (IBCS charts) |
| `notebooks/` | `01_eda_raw`, `02_data_cleaning` (step by step, frozen split), `03_eda_target` (target rates on training rows), `04_feature_selection` (which features are irrelevant, four methods tested one by one, D-038); these use the 60/20/20 split of v1 |
| `DC_Models/` | `01_cleaning_variants` (cleaning alternatives tested), `02_model_exploration` (model families, v1 split), `03_final_model` (the v1 final model and its test evaluation, D-032), `04_tabpfn_colab` (TabPFN foundation model against XGBoost, run on Colab with an L4 GPU, D-037), and the re-run of D-039 on the 70/15/15 split: `05_feature_selection_v2` (the feature vote on the training rows), `06_model_exploration_v2` (model families with and without the feature selection), `07_final_model_v2` (the deployed model: calibration, single test evaluation, figures) |
| `LA_Models/` | The first modelling stream (Luís); its test evaluation of 2026-10-14 is recorded in D-031. `02_nemotron_finetuning`: a language-model challenger, not deployed (D-036); its weights are in `Llama-Nemotron-4B-readmission/` (Built with Llama) |
| `train.py`, `check_quality.py`, `scripts/fetch_data.py` | The pipeline run by GitHub Actions |
| `scripts/make_demo_discharges.py` | Writes the synthetic discharge files of the worklist demo (`space/examples/`) |
| `scripts/docs_to_pdf.py` | Prints the demo guide and the data dictionary to PDF (re-run after editing them) |
| `space/` | The Gradio app (`app.py`), its Space configuration and `examples/` (synthetic discharges for the worklist) |
| `tests/` | `test_src.py` (rules and leakage, no data needed), `test_data.py` (the raw file), `test_model.py` (the trained model) |
| `docs/` | Decision log, model card, demo guide, data dictionary, course brief, project plan |
| `reports/` | Experiment logs (`experiments-readmission*.csv`), `final_test_metrics.json`, figures, the clean profiling report |

The `.py` files next to the notebooks are their Jupytext copies (code and text, no
outputs), for readable diffs.

## Setup

Python 3.13 and a virtual environment in `.venv/`; the full steps for Windows and
macOS are in **[SETUP.md](SETUP.md)**.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt       # everything: notebooks, all model families
python scripts/fetch_data.py          # data/diabetic_data.csv and IDS_mapping.csv, checked by SHA-256
python -m unittest                    # 56 tests (the data and model tests run when the files exist)
```

`requirements.txt` is the full development environment; `requirements-pipeline.txt`
pins the few libraries of the pipeline to the versions that produced every number.

## Reproduce the results

| Step | Command | Time |
|---|---|---|
| Cleaning, step by step | open `notebooks/02_data_cleaning.ipynb`, Run All | ~1 min |
| Feature vote on the training rows | `DC_Models/05_feature_selection_v2.ipynb`, Run All | ~10 min |
| Model families, with and without the feature selection | `DC_Models/06_model_exploration_v2.ipynb`, Run All | ~2 h |
| Final model, figures | `DC_Models/07_final_model_v2.ipynb`, Run All | ~15 min |
| v1 model families and final model (60/20/20 split) | `DC_Models/02_model_exploration.ipynb`, then `DC_Models/03_final_model.ipynb`, Run All | ~45 min, ~3 min |
| TabPFN challenger | `DC_Models/04_tabpfn_colab.ipynb` on Google Colab (L4 GPU, Prior Labs key as the secret `TABPFN_TOKEN`), Run All; Stage 7 runs locally from `DC_Models/tabpfn_validation_predictions.csv` | ~2 h |
| Published model | `python train.py` then `python check_quality.py` | ~10 min |
| The app, locally | `pip install gradio==6.32.0` then `python space/app.py` → http://127.0.0.1:7860 | |

`train.py` must give the same test metrics as `07_final_model_v2` (checked by
`tests/test_model.py`). The split is identical on every computer: the fingerprints of
the three sets are printed and asserted (train `c777804ad82c`, validation
`c29157a6a96a`, test `30cfe90f8af5`).

After changing a notebook, regenerate its `.py` copy:

```powershell
python -m jupytext --to py:percent --opt notebook_metadata_filter=-all --opt cell_metadata_filter=-all DC_Models/07_final_model_v2.ipynb
```

## Deployment

The schema of the course (W10): **one tag, one version everywhere**. The GitHub
release, the Hugging Face model tag and the version the Space loads are the same.

One-time setup:

1. On Hugging Face, create the Space `diabetes-readmission-app` by hand: SDK **Gradio**, template **Blank**, hardware **ZeroGPU** (free tier; the app declares the @spaces.GPU marker the runtime requires, and predictions run on CPU without using the GPU quota).
2. Create a Hugging Face token with **Write** access and store it in GitHub: *Settings → Secrets and variables → Actions → New repository secret*, name `HF_TOKEN`.

Release:

```powershell
git tag v1.0
git push origin v1.0
```

The workflow then tests, trains, checks the gate, creates the GitHub release, uploads
the model and its card to `davidecorbo/diabetes-readmission-model` with tag `v1.0`, and
uploads `space/` (with the shared modules of `src/` and the figures) to the Space. A tag
cannot be reused: after a failure, fix and push `v1.1`.

## Responsible use

- **Of the model:** an educational prototype, not a medical device. It ranks risk for
  follow-up with a clinician reviewing every list; it must not be used to deny care or
  decide without review (model card: intended and excluded uses).
- **Of AI assistants in this project:** Claude Code (Anthropic) helped write and review
  code, documentation and checks. Every number in the report, the slides and the app was
  produced by the code of this repository and checked against its output files
  (`reports/final_test_metrics.json`, `models/metrics.json`); every methodological
  choice is recorded with its evidence in the decision log, and the team reviewed and
  is accountable for all of it.

## Next steps

From the open entries of the decision log: statistical comparison of models with
patient-level bootstrap (D-020), nested grouped CV (D-021), decision curve analysis
(D-022), ranking objectives tuned on the capacity (D-023), comorbidity features
(D-024), the three-level outcome (D-025), conformal risk intervals (D-027), fairness
by intersections of groups (D-028), implementing the monitoring plan of D-035
(model card, Monitoring), and scoring the TabPFN challenger on the new validation set, then its calibration with a rule written before the test (D-037, D-039).
