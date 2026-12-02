# Smartphone activity recognition in unseen participants

How well does a model recognize walking, sitting, or climbing stairs when the person wearing the phone was absent from training? This project compares logistic regression on engineered smartphone features with supervised, self-supervised, and randomly initialized 1-D convolutional neural networks (CNNs). The supervised CNN with a logistic regression classifier had the highest validation balanced accuracy (96.89%). The engineered features had the highest historical test balanced accuracy (94.41%).

## Notebooks

| Notebook | Purpose | Run online |
| --- | --- | --- |
| [Learning-rate comparison](notebooks/HAR_Learning_Rate_Comparison.ipynb) | Download UCI HAR, train both rates, and reproduce the main table from fresh predictions. | [Open in Colab](https://colab.research.google.com/github/yushuz05/ENGSCI-9320-Introduction-to-Machine-Learning-Project/blob/main/notebooks/HAR_Learning_Rate_Comparison.ipynb) |
| [Original experiment, Adam 0.001](notebooks/originals/HAR_Adam_0.001.ipynb) | Train and evaluate all five models at the first learning rate. Includes the original outputs. | [Open in Colab](https://colab.research.google.com/drive/1MmuAE4iijL4x4dqqnGqe2dqU0NvL9O2b) |
| [Original experiment, Adam 0.0003](notebooks/originals/HAR_Adam_0.0003.ipynb) | Repeat the experiment at the lower learning rate. Includes the original outputs. | [Open in Colab](https://colab.research.google.com/drive/1NEkYluz3wUPCi3x7EEF_kvLRAB17ETtS) |

**To reproduce the main table**, open the first notebook in Colab and choose **Runtime → Run all**. A fresh runtime downloads the public UCI archive automatically. The notebook restores the participant split, fits the five model variants, selects an Adam rate for each trained model using validation data, and evaluates the selected models on the official test participants. A CPU runtime matches the device type of the original experiments. Times and scores can vary with hardware and package versions.

The last cell displays the five-row table with mean validation and test balanced accuracy, sample standard deviations across seeds, and mean seconds per run. Each execution writes a new folder under `har_comparison/`. It contains `main_table.csv` (scores as fractions), `selected_validation_test.csv` (13 model/seed rows), the validation sweep, plots, histories, and checkpoints. Download the run folder to keep those files after Colab disconnects.

**To revisit an original experiment**, open the notebook for its learning rate to view the saved outputs. To rerun either original, upload the UCI archive as `/content/UCI HAR Dataset.zip` first. [UCI dataset download](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones).

## Experiment design

The dataset contains 10,299 sensor windows from 30 participants performing six activities. The split keeps each participant in one group. Training uses 5,551 windows from 16 people, validation uses 1,801 windows from 5 people, and testing uses the 2,947 windows from the 9 official test participants. [Participant IDs](data/split.json).

The trainable CNNs use Adam for 20 epochs with a batch size of 128 and seeds 42, 43, and 44. The self-supervised encoder learns from unlabeled training windows, then a logistic regression classifier learns the activity labels. The randomly initialized encoder provides a control for how much the pretraining contributes.

## Original Colab results

Balanced accuracy gives each activity equal weight. The comparison selects a learning rate for each trained model using mean validation balanced accuracy across the three seeds. In the original experiments, all three selected 0.0003. The table counts the engineered-feature and random-encoder controls once because neither uses Adam. Both original notebooks had already displayed test scores.

| Model | Validation balanced accuracy (%) | Historical test balanced accuracy (%) | Mean seconds/run (CPU) |
| --- | ---: | ---: | ---: |
| Engineered features + logistic regression | 95.61 | **94.41** | 16.9 |
| Supervised CNN | 95.97 ± 0.67 | 87.77 ± 0.58 | 55.3 |
| Supervised CNN + logistic regression | **96.89 ± 0.95** | 89.04 ± 0.84 | 67.8 |
| Self-supervised CNN + logistic regression | 96.24 ± 0.36 | 90.85 ± 0.92 | 110.1 |
| Random CNN + logistic regression | 95.47 ± 0.76 | 90.77 ± 0.84 | 12.2 |

Values after ± are sample standard deviations across seeds. The deterministic engineered-feature baseline ran once. Self-supervised pretraining improved the mean over the random encoder by 0.77 percentage points on validation and 0.08 points on the historical test set.

![Mean validation balanced accuracy for the three trained CNN models at both Adam learning rates, with error bars showing the sample standard deviation across seeds.](figures/validation_by_rate.png)

The repository includes the [26 source measurements](results/historical_runs.csv), [validation comparison by rate](results/archived_rate_comparison.csv), [13 selected runs](results/archived_selected_runs.csv), [summary metrics and CPU timings](results/archived_main_table.csv), and [per-activity validation results for the seed-42 self-supervised model](results/archived_seed42_per_class.csv).

### Fresh CPU reproduction

A clean run on an Apple Silicon CPU downloaded the dataset and executed every comparison notebook cell in 14.1 minutes with the reference packages. The highest validation mean was 96.71% for the supervised CNN with logistic regression. The engineered-feature baseline again had the highest test mean (94.41%). All five validation means were within 0.18 percentage points of the original table. [Fresh main table](results/cpu_reproduction/main_table.csv) · [Per-seed results](results/cpu_reproduction/selected_validation_test.csv).

For the supervised CNN alone, Adam 0.001 led 0.0003 by 0.09 percentage points on validation in the fresh run. In the original runs, 0.0003 led by 0.03 points. The fresh selection yielded 89.11% mean test balanced accuracy, 1.34 points above the historical 87.77%. Both learned CNN encoders paired with logistic regression again selected 0.0003. [Fresh rate comparison](results/cpu_reproduction/rate_comparison.csv) · [Saved settings and package versions](results/cpu_reproduction/).

### Figures from the original notebooks

Each learning-curve figure shows all three seeds. Each confusion matrix shows the seed-42 self-supervised encoder with logistic regression on the validation participants. The PNGs are the displayed outputs saved in the corresponding notebook.

| Adam learning rate | Training and validation curves | Validation confusion matrix |
| --- | --- | --- |
| 0.001 | [Learning curves](figures/adam_0.001/learning_curves.png) | [Confusion matrix](figures/adam_0.001/validation_confusion_matrix.png) |
| 0.0003 | [Learning curves](figures/adam_0.0003/learning_curves.png) | [Confusion matrix](figures/adam_0.0003/validation_confusion_matrix.png) |

## Data and attribution

The UCI Human Activity Recognition Using Smartphones dataset is distributed under CC BY 4.0. For a local copy, run `python data/download.py` from the repository root. The [requirements file](requirements.txt) lists reference package versions for local use. [Dataset citation and license](https://doi.org/10.24432/C54S4K).

## AI Disclosure
I used ChatGPT to help me brainstorm possible project topics. After that, it assisted with code writing and preparing the repository and README.
