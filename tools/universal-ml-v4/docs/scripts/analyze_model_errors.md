# Model Error Analysis (`analyze_model_errors.py`)

## Philosophy
The goal of this script is to provide a "Consensus Diagnostic" across multiple model checkpoints. By identifying samples that *all* models fail on, we can isolate data quality issues (noise, bad tracking, mislabeling) from architectural weaknesses.

## Column Definitions (`stats_*.csv` and `comparison_report.csv`)

| Column | Definition | Interpretation |
| :--- | :--- | :--- |
| **Gloss** | The ASL word (sign) being analyzed. | |
| **Train_Samples** | Number of occurrences in `train.csv`. | Use this to identify if data volume is the bottleneck for a specific sign. |
| **Test_Samples** | Number of occurrences in `test.csv`. | Included for historical context of the training distribution. |
| **Val_Samples** | Number of occurrences in the **Validation Set**. | A low number here (e.g., < 3) means the accuracy percentage for this sign is highly volatile. |
| **Accuracy** | Percentage of validation samples correctly classified. | If this is 0%, the model has completely failed to generalize for this sign. |
| **Errors** | Absolute number of misclassified validation samples. | `Errors = Val_Samples * (1 - Accuracy)` |
| **TopConfusions** | The top signs the model "thought" it saw instead. | Vital for finding **Synonyms** (e.g., PAIN vs. HURT) or **Visual Ambiguity**. |
| **AvgConfidence** | The average Softmax probability of the predictions. | Low accuracy + High confidence = The model is "stubbornly" wrong (likely label noise). |
| **AvgEntropy** | The Shannon Entropy of the softmax distribution. | High values indicate the model is "confused" and guessing between many similar labels. |

## Statistical Metrics

### 1. Pearson Correlation (Sample Count vs. Acc)
The script calculates the correlation between `(Train_Samples + Test_Samples)` and `Accuracy`.
- **r > 0.6**: **Data Scarcity Bottleneck**. You need more training samples for the hard signs.
- **r < 0.3**: **Ambiguity/Label Noise Bottleneck**. More data won't help as much as cleaner labels or a better model architecture.

### 2. Consensus Errors
Located in `consensus_manifest.csv`. These are unique samples that **every** provided model failed to identify.
*   **Action**: Audit these specific video IDs. If they look "broken" (bad light, truncated signs), they should be removed or repaired in the dataset.

## Example Usage
```powershell
python scripts/analyze_model_errors.py `
  --config config/asl_signnet_v16a_ctr_conformer_best.yaml `
  --checkpoints experiments/v001/best.ckpt experiments/v007/best.ckpt
```
