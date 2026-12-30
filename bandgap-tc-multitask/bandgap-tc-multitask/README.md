# Band gaps and superconducting critical temperatures: a multi-task learning study

Code, figures and results for *An Explainable Data Science Study of Multi-Task Learning for Electronic Band Gaps and Superconducting Critical Temperatures* (manuscript in preparation).

**Question.** Does a neural network predict band gaps (Eg) and superconducting critical temperatures (Tc) better when it learns both together?

**Answer.** Not reliably. The same network does gain from other partner properties, such as formation energy, so the result concerns this pair of properties and not the network.

## Main results

Errors are for chemical systems that were held out of training (grouped five-fold validation).

| Model | Eg MAE (eV) | Tc MAE (K) |
|---|---|---|
| Extremely randomized trees, tuned | 0.384 | 6.66 |
| LightGBM, tuned | 0.368 | 6.53 |
| Single-task network, tuned | 0.384 | 7.30 |
| Multi-task network, tuned | 0.395 | 8.04 |
| CrabNet | 0.427 | 6.91 |
| Average of the four single-task models | 0.363 | 6.25 |

![Change in error when a partner property is added](figures/fig7_controls.png)

## Contents

| Folder | What it holds |
|---|---|
| `scripts/` | The pipeline, numbered in running order |
| `notebooks/` | Record of the original runs, with their outputs |
| `figures/` | Figures of the paper (`fig1`, `fig2`, `fig4` and `fig7` are Figures 1 to 4) and of the supplement (`fig3`, `fig5` and `fig6` are Figures S1 to S3) |
| `results/` | Control experiment, list of doubtful band gap labels, and the predictions of every model |

`results/doubtful_zero_gap_labels.csv` lists 218 zero band gap labels that look wrong. The rule or the Materials Project comparison that selected them is a screen, not proof. The verdict columns are empty until a specialist has checked them.

## Data

The input data are not copied here. Download them into `data/`:

```bash
mkdir -p data
git clone https://github.com/anthony-wang/CrabNet data/CrabNet
git clone https://github.com/vstanev1/Supercon data/Supercon
git clone https://github.com/lfoppiano/supercon data/SuperCon2
git -C data/CrabNet checkout 457b4d4835737ecbe4dd33e53174bd818bd82143
git -C data/Supercon checkout 6e56e577b2239ebb6bebdcaeefc9ba470a3d5ce5
git -C data/SuperCon2 checkout abcdce74e793d161a7947c925db07bf87f645541
```

- Band gaps: Matbench experimental gap task (Zhuo et al. 2018; Dunn et al. 2020), from the CrabNet repository.
- Critical temperatures: SuperCon extract released with Stanev et al. 2018.
- External test: SuperCon2 (Foppiano et al. 2023).
- Partner properties: Matbench and AFLOW tables in the CrabNet repository.

Please cite the original sources when you use these data.

## Check the numbers without training

Python 3.13 was used. The commands below are for Linux or macOS and run from the top folder of this repository.

```bash
pip install -r requirements.txt
export CC=$PWD/work DATA=$PWD/data
python scripts/01_prepare_data.py
python scripts/10_reproduce_tables.py
```

## Repeat the training

Run step 1 above first, then:

```bash
cp scripts/core.py $CC/
python scripts/02_networks.py                      # start several copies to share the work
python scripts/03_trees.py
python scripts/04_networks_doping.py
python scripts/05_tuning_and_label_sensitivity.py
python scripts/06_prepare_controls.py
python scripts/07_control_experiment.py            # several copies can run
python scripts/08_external_and_clean_labels.py     # several copies can run
```

CrabNet needs three files from its own repository:

```bash
mkdir -p $CC/crab/out $CC/crab/data/element_properties
cp scripts/crabnet/*.py $CC/crab/
cp data/CrabNet/crabnet/kingcrab.py $CC/crab/
cp data/CrabNet/utils/optim.py $CC/crab/crab_optim.py
cp data/CrabNet/data/element_properties/mat2vec.csv $CC/crab/data/element_properties/
for s in 0 1 2; do (cd $CC/crab && python run.py cv $s); done
```

Then `python scripts/09_collect_predictions.py` rebuilds `results/predictions/`.

Training ran on two CPU cores and took many hours in total. Results can differ slightly on other hardware or library versions.

The simple baselines (median, nearest neighbour, ridge regression, pooled trees), the Shapley analysis and the figure code are in the notebooks. The notebooks are a record: they contain paths and helper files of the original environment and will not run unchanged.

## Use of AI

The code was written and run with Claude (Anthropic). See the paper for details.

## Third-party code

`scripts/crabnet/` adapts code from [CrabNet](https://github.com/anthony-wang/CrabNet). Its license is in that folder.
