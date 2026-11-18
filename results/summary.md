# Results summary

## Evaluation runs

### baseline_random

Model tfidf_logreg, split random. Train windows 5211, test windows 1303.
Accuracy 0.942. Macro F1 over all three labels 0.827.

- legit: precision 0.95, recall 0.95, F1 0.95, support 709
- human_scam: precision 0.92, recall 0.43, F1 0.59, support 28
- ai_scam: precision 0.94, recall 0.96, F1 0.95, support 566

Confusion matrix, rows are true labels and columns are predicted labels:

```
                   legit  human_scam     ai_scam
legit                674           1          34
human_scam            14          12           2
ai_scam               24           0         542
```

### baseline_holdout_bank_fraud

Model tfidf_logreg, split holdout, held out bank_fraud. Train windows 5658, test windows 856.
Accuracy 0.909. Macro F1 over all three labels 0.611.

- legit: precision 0.93, recall 0.96, F1 0.95, support 707
- human_scam: precision 0.33, recall 0.09, F1 0.14, support 11
- ai_scam: precision 0.80, recall 0.70, F1 0.74, support 138

Confusion matrix, rows are true labels and columns are predicted labels:

```
                   legit  human_scam     ai_scam
legit                681           2          24
human_scam            10           1           0
ai_scam               42           0          96
```

### baseline_holdout_prize_lottery

Model tfidf_logreg, split holdout, held out prize_lottery. Train windows 5288, test windows 1226.
Accuracy 0.894. Macro F1 over all three labels 0.656.

- legit: precision 0.88, recall 0.95, F1 0.91, support 707
- human_scam: precision 0.67, recall 0.10, F1 0.17, support 20
- ai_scam: precision 0.93, recall 0.85, F1 0.88, support 499

Confusion matrix, rows are true labels and columns are predicted labels:

```
                   legit  human_scam     ai_scam
legit                672           1          34
human_scam            18           2           0
ai_scam               77           0         422
```

### baseline_holdout_tech_support

Model tfidf_logreg, split holdout, held out tech_support. Train windows 5144, test windows 1370.
Accuracy 0.840. Macro F1 over all three labels 0.720.

- legit: precision 0.78, recall 0.96, F1 0.86, support 707
- human_scam: precision 0.94, recall 0.31, F1 0.46, support 52
- ai_scam: precision 0.94, recall 0.75, F1 0.83, support 611

Confusion matrix, rows are true labels and columns are predicted labels:

```
                   legit  human_scam     ai_scam
legit                677           1          29
human_scam            36          16           0
ai_scam              153           0         458
```

### baseline_source_aixblock_inbound

Model tfidf_logreg, split source, held out aixblock_inbound. Train windows 5915, test windows 599.
Accuracy 0.811. Macro F1 over all three labels 0.299.

- legit: precision 1.00, recall 0.81, F1 0.90, support 599
- human_scam: precision 0.00, recall 0.00, F1 0.00, support 0  (no test examples)
- ai_scam: precision 0.00, recall 0.00, F1 0.00, support 0  (no test examples)

Confusion matrix, rows are true labels and columns are predicted labels:

```
                   legit  human_scam     ai_scam
legit                486         105           8
human_scam             0           0           0
ai_scam                0           0           0
```

### baseline_source_bothbosu_agents

Model tfidf_logreg, split source, held out bothbosu_agents. Train windows 5053, test windows 1461.
Accuracy 0.932. Macro F1 over all three labels 0.620.

- legit: precision 0.88, recall 0.97, F1 0.92, support 599
- human_scam: precision 0.00, recall 0.00, F1 0.00, support 0  (no test examples)
- ai_scam: precision 0.98, recall 0.90, F1 0.94, support 862

Confusion matrix, rows are true labels and columns are predicted labels:

```
                   legit  human_scam     ai_scam
legit                582           0          17
human_scam             0           0           0
ai_scam               82           1         779
```

### baseline_source_llm_generated

Model tfidf_logreg, split source, held out llm_generated. Train windows 4666, test windows 1848.
Accuracy 0.610. Macro F1 over all three labels 0.418.

- legit: precision 0.61, recall 0.83, F1 0.71, support 909
- human_scam: precision 0.00, recall 0.00, F1 0.00, support 0  (no test examples)
- ai_scam: precision 0.90, recall 0.39, F1 0.55, support 939

Confusion matrix, rows are true labels and columns are predicted labels:

```
                   legit  human_scam     ai_scam
legit                759         109          41
human_scam             0           0           0
ai_scam              479          91         369
```

### baseline_source_youtube_conversations

Model tfidf_logreg, split source, held out youtube_conversations. Train windows 6446, test windows 68.
Accuracy 0.265. Macro F1 over all three labels 0.140.

- legit: precision 0.00, recall 0.00, F1 0.00, support 0  (no test examples)
- human_scam: precision 1.00, recall 0.26, F1 0.42, support 68
- ai_scam: precision 0.00, recall 0.00, F1 0.00, support 0  (no test examples)

Confusion matrix, rows are true labels and columns are predicted labels:

```
                   legit  human_scam     ai_scam
legit                  0           0           0
human_scam            44          18           6
ai_scam                0           0           0
```

### baseline_source_youtube_scam_calls

Model tfidf_logreg, split source, held out youtube_scam_calls. Train windows 6441, test windows 73.
Accuracy 0.151. Macro F1 over all three labels 0.087.

- legit: precision 0.00, recall 0.00, F1 0.00, support 0  (no test examples)
- human_scam: precision 1.00, recall 0.15, F1 0.26, support 73
- ai_scam: precision 0.00, recall 0.00, F1 0.00, support 0  (no test examples)

Confusion matrix, rows are true labels and columns are predicted labels:

```
                   legit  human_scam     ai_scam
legit                  0           0           0
human_scam            52          11          10
ai_scam                0           0           0
```

### transformer_random

Model sentence-transformers/all-MiniLM-L6-v2, split random. Train windows 4485, test windows 1122.
Accuracy 0.930. Macro F1 over all three labels 0.741.

- legit: precision 0.98, recall 0.90, F1 0.94, support 526
- human_scam: precision 0.54, recall 0.25, F1 0.34, support 28
- ai_scam: precision 0.90, recall 0.99, F1 0.94, support 568

Confusion matrix, rows are true labels and columns are predicted labels:

```
                   legit  human_scam     ai_scam
legit                473           6          47
human_scam             5           7          16
ai_scam                5           0         563
```

### transformer_holdout_tech_support

Model sentence-transformers/all-MiniLM-L6-v2, split holdout, held out tech_support. Train windows 4409, test windows 1198.
Accuracy 0.867. Macro F1 over all three labels 0.785.

- legit: precision 0.80, recall 0.96, F1 0.88, support 532
- human_scam: precision 0.66, recall 0.55, F1 0.60, support 53
- ai_scam: precision 0.96, recall 0.81, F1 0.88, support 613

Confusion matrix, rows are true labels and columns are predicted labels:

```
                   legit  human_scam     ai_scam
legit                511           7          14
human_scam            19          29           5
ai_scam              106           8         499
```

## Source leakage check

A classifier is trained to guess the source of a window from its text alone, with windows of one call kept together. Chance level is the macro F1 expected from guessing.

- all labels: 8 sources, chance about 0.12. Macro F1 with full text 0.84, style only 0.79, length only 0.17.
  FLAG: Style only features predict the source with macro F1 0.79, at or above 0.7
- within ai scam: 4 sources, chance about 0.25. Macro F1 with full text 0.97, style only 0.94, length only 0.38.
  FLAG: Style only features predict the source with macro F1 0.94, at or above 0.7
- within human scam: 2 sources, chance about 0.50. Macro F1 with full text 0.69, style only 0.67, length only 0.54.
  FLAG: Length only features predict the source with macro F1 0.54, at or above 0.45
- within legit: 6 sources, chance about 0.17. Macro F1 with full text 0.98, style only 0.96, length only 0.32.
  FLAG: Style only features predict the source with macro F1 0.96, at or above 0.7

## Paraphrase robustness

- baseline: accuracy on 100 AI scam windows went from 0.970 to 0.750 after paraphrasing. Predictions before {'legit': 3, 'human_scam': 0, 'ai_scam': 97}, after {'legit': 25, 'human_scam': 0, 'ai_scam': 75}.
