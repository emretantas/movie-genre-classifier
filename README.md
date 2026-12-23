# Movie Genre Classification

Multi-label genre classification from movie titles and plot synopses, comparing a BiLSTM trained from scratch with fine-tuned RoBERTa models. Built for COMP34711 Natural Language Processing (2025/26) at the University of Manchester by Emre Tantas. The notebook template and scoring script were provided by the course.

Each movie has one or more of eight labels: `comedy`, `cult`, `flashback`, `historical`, `revenge`, `romantic`, `scifi` and `violence`.

## Results

Scores are on the 1,031-movie validation set, after tuning a decision threshold for each label.

| Task | Model | Weighted F1 |
|---|---|---|
| 1 | BiLSTM with attention | 0.5192 |
| 2 | RoBERTa-base | 0.6039 |
| 3 | RoBERTa-large | **0.6078** |

F1 by label:

| Label | BiLSTM | RoBERTa-base | RoBERTa-large |
|---|---|---|---|
| comedy | 0.391 | 0.536 | **0.543** |
| cult | 0.438 | 0.512 | **0.553** |
| flashback | 0.488 | **0.598** | 0.577 |
| historical | 0.196 | 0.324 | **0.500** |
| revenge | 0.436 | **0.548** | 0.537 |
| romantic | 0.600 | 0.634 | **0.640** |
| scifi | 0.292 | 0.384 | **0.395** |
| violence | 0.659 | **0.723** | 0.721 |

Pre-training accounts for most of the improvement. RoBERTa-large adds little overall, and its clearest gain is on `historical`, which has only 18 positive validation examples.

The thresholds were tuned and scored on the same validation set, so these figures are likely to be optimistic. Test labels were not released.

## Data

| Split | Movies | Labels |
|---|---|---|
| Training | 7,127 | Yes |
| Validation | 1,031 | Yes |
| Test | 1,053 | No |

The classes are imbalanced. In the training set, `violence` applies to 3,032 movies, while `scifi` applies to 207 and `historical` to 191.

The datasets were provided as course material and are not included in this repository. To run the notebooks, create a `data/` folder in the repository root containing:

```
CW2_training_dataset.csv
CW2_validation_dataset.csv
CW2_test_dataset.csv
```

The training and validation files have the columns `ID`, `title`, `plot_synopsis` and one 0/1 column per label. The test file has only the first three.

## Models

| | BiLSTM | RoBERTa-base | RoBERTa-large |
|---|---|---|---|
| Training input | Title + plot | Title + plot | Plot |
| Maximum length | 400 words | 512 subword tokens | 512 subword tokens |
| Loss | BCE with positive-class weights | BCE | BCE |
| Optimiser | Adam | AdamW, linear warm-up | AdamW, linear warm-up |
| Learning rate | 5e-4 | 2e-5 | 2e-5 |
| Batch size | 32 | 8 | 8 |
| Epochs | 12 | 3 | 4 |

- **BiLSTM:** a 20,000-word vocabulary, 200-dimensional embeddings learned from scratch, one bidirectional layer with 384 hidden units per direction, and attention pooling.
- **RoBERTa:** `roberta-base` and `roberta-large` from Hugging Face, each with an eight-output classification head. RoBERTa-large also uses gradient clipping.
- **Thresholds:** for each label, the cut-off between 0.1 and 0.9 (in steps of 0.05) with the best validation F1.

## Repository structure

```
├── Emre_Tantas_task1_code.ipynb       BiLSTM
├── Emre_Tantas_task2_code.ipynb       RoBERTa-base
├── Emre_Tantas_task3_code.ipynb       RoBERTa-large
├── models/
│   └── Emre_Tantas_task2_roberta_base.pt
├── results/
│   ├── Emre_Tantas_task1_results.csv  Test predictions, one file per task
│   ├── Emre_Tantas_task2_results.csv
│   ├── Emre_Tantas_task3_results.csv
│   └── Emre_Tantas_task2_checkpoint_validation_results.csv
└── requirements.txt
```

Each notebook covers training, threshold tuning, evaluation and prediction. The results files have no header: each row is the movie ID, then eight 0/1 values in the label order above.

## Trained model

`models/Emre_Tantas_task2_roberta_base.pt` holds fine-tuned RoBERTa-base weights (499 MB, stored with [Git LFS](https://git-lfs.com)). To download it, install Git LFS before cloning, or run `git lfs pull` afterwards.

It comes from a separate run of the Task 2 setup, which scored 0.6010 weighted F1 on the validation set, against 0.6039 for the run in the notebook. The BiLSTM and RoBERTa-large weights are not included.

```python
import torch
from transformers import RobertaForSequenceClassification

model = RobertaForSequenceClassification.from_pretrained("roberta-base", num_labels=8)
model.load_state_dict(torch.load("models/Emre_Tantas_task2_roberta_base.pt", map_location="cpu"))
model.eval()

# Tuned for this checkpoint, in label order
thresholds = [0.30, 0.25, 0.30, 0.45, 0.30, 0.45, 0.20, 0.35]
```

## Running the notebooks

A GPU is recommended. Task 1 ran on Google Colab, and Tasks 2 and 3 ran on Kaggle.

1. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Add the datasets to `data/` (see [Data](#data)), then check the paths in the Constants cell. Task 1 needs no changes. Tasks 2 and 3 use Kaggle paths, so elsewhere set `DATA_DIR = "./data"` and change `VALIDATION_SET_OUTPUT`, and for Task 3 also `output_path` in the final code cell, to a local path.
3. Run all cells in order. Each notebook trains the model, tunes thresholds, prints the validation score and writes the test predictions.

The Task 2 install cell pins package versions for Kaggle; you can skip it if you installed the dependencies above. No random seeds are set, so scores will vary slightly between runs.

## Known limitations

- Long synopses are truncated, so details late in a plot are lost.
- The BiLSTM attention does not mask padding tokens.
- Task 3 trains on the plot alone but adds the title at test time, so its test inputs differ from its training inputs.
- Task 3 keeps a reference to the best epoch's weights rather than a copy. The reported score and predictions therefore come from epoch 4, although epoch 3 scored higher at a fixed 0.5 threshold (0.5864 against 0.5712).
