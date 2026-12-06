# Diabetes Hospital Readmission: which patients to follow up first

NOVA IMS, Enterprise Data Science Bootcamp 2026, group project.


Davide Corbo | Luis Alcaide | Carlota Camarate | Libi Goren 

### ▶ Live demo: [huggingface.co/spaces/davidecorbo/diabetes-readmission-app](https://huggingface.co/spaces/davidecorbo/diabetes-readmission-app)

Model repository and card: [huggingface.co/davidecorbo/diabetes-readmission-model](https://huggingface.co/davidecorbo/diabetes-readmission-model) · How to use the demo: [docs/demo_guide.md](docs/demo_guide.md)

## The problem

At discharge, the Director of Care Quality of a hospital network must decide which
diabetic patients get extra follow-up, with capacity for only some of them. We estimate,
for every discharge, the risk of an inpatient readmission within 30 days
(`readmitted == "<30"`) and rank the discharges so that the follow-up capacity goes to
the riskiest ones. 

Data: UCI Diabetes 130-US Hospitals, 1999-2008 (101,766 encounters, 71,518 patients).

**Answer.** Following up the riskiest 10% of discharges reaches **442 of 1,698
readmissions** on test patients the model never saw: **161 more than the LACE clinical
score** and 272 more than choosing at random.

## Results

Measured **once** on the test patients (14,902 discharges of 10,484 patients, 15% of the
patients, held out from every fit and choice):

| Ranking method | PR-AUC | ROC-AUC | Readmissions reached with 10% capacity |
|---|---:|---:|---:|
| **XGBoost, calibrated (final)** | **0.253** | **0.687** | **442** |
| Logistic regression | 0.227 | 0.676 | 411 |
| LACE index (clinical score) | 0.145 | 0.580 | 281 |
| Random order | 0.114 | 0.500 | 170 |

- **Uncertainty:** PR-AUC 95% interval by patient 0.229 to 0.281; +0.107 over LACE (0.089 to 0.128).
- **Calibrated:** mean estimated risk 11.5% against 11.4% observed; every risk decile within 1.6 pp.
- **Tiers by capacity:** High = riskiest 10% of discharges (29% of them are readmitted, 27% of all readmissions); High + Medium = 30% of discharges, 53% of readmissions.
- **Fairness:** calibration holds within 0.7 pp in every race, age and gender group with 500+ test discharges.
- **Limits:** the model ranks risk, it does not prove that follow-up prevents readmissions. See the [model card](docs/model_card.md).

Figures: [reports/figures/](reports/figures/).

## What we did

1. **Data audit and cleaning** ([notebooks/](notebooks/), [src/features.py](src/features.py)): `?` is missing, `None` in the lab tests means "not measured"; death and hospice discharges are removed because they cannot be readmitted; diagnoses grouped as in Strack et al. (2014). Every rule is a tested function.
2. **No leakage by patient:** patients have several encounters, so the 70/15/15 split and every cross-validation are grouped on `patient_nbr`; everything learned from the data (encoding, scaling, feature selection) sits inside a scikit-learn `Pipeline`.
3. **Feature selection** ([DC_Models/05_feature_selection_v2](DC_Models/05_feature_selection_v2.ipynb)): four methods vote on each feature; the model keeps 19 of 37 features, voted again inside every fit.
4. **Model selection** ([DC_Models/06_model_exploration_v2](DC_Models/06_model_exploration_v2.ipynb)): linear models, EBM, random forest, four boosting libraries, a survival model, a Keras network and an ensemble, tuned on grouped CV and compared on validation. Tuned XGBoost wins.
5. **Final model** ([DC_Models/07_final_model_v2](DC_Models/07_final_model_v2.ipynb)): isotonic calibration, capacity tiers, LACE and random baselines, SHAP explanations, fairness audit, quality gate fixed in advance, then the test set opened once.
6. **Challengers, not deployed:** TabPFN foundation model ([DC_Models/04_tabpfn_colab](DC_Models/04_tabpfn_colab.ipynb)) and a fine-tuned Llama-Nemotron 4B language model ([LA_Models/02_nemotron_finetuning](LA_Models/02_nemotron_finetuning.ipynb)).
7. **Pipeline and app** ([.github/workflows/ml-pipeline.yml](.github/workflows/ml-pipeline.yml), [space/](space/)): every push runs the data tests, `train.py`, the model tests and the quality gate; a `v*` tag publishes the GitHub release, the Hugging Face model and the Gradio Space with the same version.

An earlier version (v1, 60/20/20 split, `DC_Models/02` and `03`) was replaced by a blind
re-run on a new split after its test set had been opened twice. Every choice, with its
evidence, is in the [decision log](docs/decision_log.md) (D-001 to D-040).

## Repository

```
src/            shared code: loading, cleaning, pipelines, models, evaluation, calibration, scoring, IBCS charts
notebooks/      01-04: EDA, step-by-step cleaning, target analysis, feature selection
DC_Models/      01-08: cleaning variants, model exploration, final model (v1 and v2), TabPFN, repeated CV
LA_Models/      first modelling stream and the Llama-Nemotron challenger (with its adapter weights)
space/          the Gradio app (app.py) and its example discharge files
tests/          rules and leakage (test_src), raw data (test_data), trained model (test_model)
docs/           decision log, model card, data dictionary, demo guide
reports/        experiment logs, test metrics, figures, data profiling report
presentation/   final slides (PDF and PPTX)
train.py, check_quality.py, scripts/   the pipeline run by GitHub Actions
```

The `.py` files next to the notebooks are their Jupytext copies (same code, no outputs).

## How to run

Python 3.13 and a virtual environment; detailed steps for Windows and macOS in [SETUP.md](SETUP.md).

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt   # full environment: notebooks and all model families
python scripts/fetch_data.py      # downloads the two CSV files into data/, checked by SHA-256
python -m unittest                # tests (data and model tests run when the files exist)
```

| To reproduce | Run | Time |
|---|---|---|
| Cleaning, step by step | `notebooks/02_data_cleaning.ipynb` | ~1 min |
| Feature vote | `DC_Models/05_feature_selection_v2.ipynb` | ~10 min |
| Model families | `DC_Models/06_model_exploration_v2.ipynb` | ~2 h |
| Final model and figures | `DC_Models/07_final_model_v2.ipynb` | ~15 min |
| Published model | `python train.py` then `python check_quality.py` | ~10 min |
| The app, locally | `pip install gradio==6.32.0` then `python space/app.py` → http://127.0.0.1:7860 | |

`requirements-pipeline.txt` pins the libraries used by the pipeline; `requirements-llm.txt`
is only for the language-model notebook (Apple Silicon). The split is identical on every
computer: its fingerprints are asserted (train `c777804ad82c`, validation `c29157a6a96a`,
test `30cfe90f8af5`), and `train.py` must reproduce the test metrics of `07_final_model_v2`.

## Deployment

One tag, one version everywhere: `git tag v2.1 && git push origin v2.1` tests and trains
the model, checks the quality gate, creates the GitHub release, uploads the model to
Hugging Face with the same tag and updates the Space. It needs a Hugging Face write token
stored as the GitHub secret `HF_TOKEN`.

A change to the interface only (`space/`) does not need a new model version: the folder
is uploaded to the Space as the "Update the app" step of the workflow does, with the
same `model_version.txt`, so the app keeps loading the published model. The v2 redesign
of the interface was published this way on model v2.0.

## Responsible use

- **The model** is an educational prototype, not a medical device: it ranks risk for
  follow-up with a clinician reviewing every list.
- **AI assistants:** Claude Code helped write and review code and documentation.
  Every number in the slides and the app comes from the code of this repository and its
  output files (`reports/final_test_metrics.json`); every choice is recorded in the
  decision log, and the team reviewed and is accountable for all of it.

## References

- Data: [UCI Diabetes 130-US Hospitals for Years 1999-2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)
- Strack B. et al. (2014). *Impact of HbA1c Measurement on Hospital Readmission Rates.* BioMed Research International. [doi:10.1155/2014/781670](https://doi.org/10.1155/2014/781670)
- Documentation: [decision log](docs/decision_log.md) · [model card](docs/model_card.md) · [data dictionary](docs/data_dictionary.md) · [demo guide](docs/demo_guide.md)
