# datasets

* `political_bias_articles_dataset.csv`: 820 German politicians' posts with linked articles (775 used, see
  `run_batch.load_and_prepare_data`). Description: [DATASET_DOCUMENTATION.md](DATASET_DOCUMENTATION.md).
  Contains account handles of public politicians and post texts.
* `ground_truth/ches_germany_1999-2024.csv`: Chapel Hill Expert Survey party positions (Germany). The thesis uses
  2024 `lrgen` (0-10), rescaled to 1-7 with `1 + x/10*6`.
