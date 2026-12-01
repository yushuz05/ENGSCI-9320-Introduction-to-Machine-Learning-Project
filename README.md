# Smartphone activity recognition in unseen participants

How well does a model recognize walking, sitting, or climbing stairs when the person wearing the phone was absent from training? This project compares logistic regression on engineered smartphone features with supervised, self-supervised, and randomly initialized 1-D convolutional neural networks (CNNs). The supervised CNN with a logistic regression classifier had the highest validation balanced accuracy (96.89%). The engineered features had the highest historical test balanced accuracy (94.41%).

## Notebooks

| Notebook | Purpose | Run online |
| --- | --- | --- |
| [Learning-rate comparison](notebooks/HAR_Learning_Rate_Comparison.ipynb) | Rebuild the comparison tables and figure from 26 saved model runs. | [Open in Colab](https://colab.research.google.com/drive/14BQhPrtCKlGYGV39y_k77A9fi55cy42V) |
| [Original experiment, Adam 0.001](notebooks/originals/HAR_Adam_0.001.ipynb) | Train and evaluate all five models at the first learning rate. Includes the original outputs. | [Open in Colab](https://colab.research.google.com/drive/1MmuAE4iijL4x4dqqnGqe2dqU0NvL9O2b) |
| [Original experiment, Adam 0.0003](notebooks/originals/HAR_Adam_0.0003.ipynb) | Repeat the experiment at the lower learning rate. Includes the original outputs. | [Open in Colab](https://colab.research.google.com/drive/1NEkYluz3wUPCi3x7EEF_kvLRAB17ETtS) |

**To reproduce the comparison**, open the first notebook and choose **Runtime → Run all**. It reads the measurements embedded in the notebook and writes four CSVs and the validation plot to `har_comparison/`. It runs on CPU and needs no dataset download. The `REFIT` setting in this Colab snapshot has no effect. Use the two original notebooks for training.

**To repeat the training**, download the UCI archive, upload it to the Colab runtime as `/content/UCI HAR Dataset.zip`, and run the original notebook for the desired rate. Both originals read that exact path. Each writes results to its own runtime folder. The final evaluation cell has `RUN_FINAL_TEST = True` by default. [Download the dataset from UCI](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones).

## Experiment design

The dataset contains 10,299 sensor windows from 30 participants performing six activities. The split keeps each participant in one group. Training uses 5,551 windows from 16 people, validation uses 1,801 windows from 5 people, and testing uses the 2,947 windows from the 9 official test participants. [Participant IDs](data/split.json).

The trainable CNNs use Adam for 20 epochs with a batch size of 128 and seeds 42, 43, and 44. The self-supervised encoder learns from unlabeled training windows, then a logistic regression classifier learns the activity labels. The randomly initialized encoder provides a control for how much the pretraining contributes.

## Results

Balanced accuracy gives each activity equal weight. The comparison selects a learning rate for each trained model using mean validation balanced accuracy across the three seeds. All three selected 0.0003. The table counts the engineered-feature and random-encoder controls once because neither uses Adam. Both original notebooks had already displayed test scores.

| Model | Validation balanced accuracy (%) | Historical test balanced accuracy (%) |
| --- | ---: | ---: |
| Engineered features + logistic regression | 95.61 | **94.41** |
| Supervised CNN | 95.97 ± 0.67 | 87.77 ± 0.58 |
| Supervised CNN + logistic regression | **96.89 ± 0.95** | 89.04 ± 0.84 |
| Self-supervised CNN + logistic regression | 96.24 ± 0.36 | 90.85 ± 0.92 |
| Random CNN + logistic regression | 95.47 ± 0.76 | 90.77 ± 0.84 |

Values after ± are sample standard deviations across seeds. The deterministic engineered-feature baseline ran once. Self-supervised pretraining improved the mean over the random encoder by 0.77 percentage points on validation and 0.08 points on the historical test set.

![Mean validation balanced accuracy for the three trained CNN models at both Adam learning rates, with error bars showing the sample standard deviation across seeds.](figures/validation_by_rate.png)

The repository includes the [26 source measurements](results/historical_runs.csv), [validation comparison by rate](results/archived_rate_comparison.csv), [13 selected runs](results/archived_selected_runs.csv), [summary metrics and CPU timings](results/archived_main_table.csv), and [per-activity validation results for the seed-42 self-supervised model](results/archived_seed42_per_class.csv).

## Data and attribution

The UCI Human Activity Recognition Using Smartphones dataset is distributed under CC BY 4.0. For a local copy, run `python data/download.py` from the repository root. The [requirements file](requirements.txt) lists reference package versions for local use. [Dataset citation and license](https://doi.org/10.24432/C54S4K).

ChatGPT/Codex assisted with consolidating the two original experiments, calculating comparison tables and figures, and preparing the repository and README.
