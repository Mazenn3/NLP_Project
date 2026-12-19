# Cross-Lingual Code-Switching Analyzer (DSC422 NLP final project, Option 1)

The analyzer reads Egyptian social-media text that mixes Arabic script, Franco/Arabizi and English. For a post such as *"el movie كانت gamda gedan"* it does three things:

1. tags every token as `ar`, `franco`, `en`, `ne` or `other`;
2. normalizes Franco into Arabic script and unifies Arabic spelling variants;
3. predicts the sentiment of the post: negative, neutral or positive.

## SwitchLab interactive application (Option 1 bonus)

On Windows, extract the project and double-click **Start Analyzer.cmd**. Keep the
terminal open while using the app. Press Ctrl+C there to stop it. Python 3.12
was used for testing. If necessary the launcher sets up PyTorch and NumPy in
`%LOCALAPPDATA%\CodeSwitchingAnalyzer\venv` on the first run. That installation
needs internet access. The trained demo runs offline on a CPU.

To use an existing Python environment on any platform, run these commands from
the project root. The regular training environment already includes both packages.

```sh
python -m pip install -r app/requirements.txt
python app.py --open
```

The default URL is <http://127.0.0.1:8765/>. Use `python app.py --port 0 --open`
to choose a free port. No notebook execution, raw data, Hugging Face download
or training is needed for the app. To run the tests in the same environment,
use `python -m unittest discover -s tests -v`. On Windows you can also run
`& ".\Start Analyzer.cmd" --test` in PowerShell to check the launcher's environment.

### Live demonstration

1. Type a post or upload one UTF-8 `.txt` file. Use up to 500 characters and
   64 tokens including punctuation. Choose a model and click **Analyze text**
   or press Ctrl+Enter. Each example button also runs inference.
2. Click **Movie**, then select **gamda**. Inspect the predicted tag and
   normalization method. The switch count groups Arabic script and Franco
   together and skips named entities, shared words and other symbols.
3. Open **Compare models**. The two scratch configurations predict the same five
   language tags for the Movie example but differ on normalized sentiment.
   Switch between **Raw** and **Normalized** to compare the scores. These
   are softmax confidences for one input, not test-set accuracy.
4. Click **Football** to see a disagreement on the tag for "match". Click
   **Service** for a negative example, then try a new post. Copy the normalized
   text or export the original input, predictions, scores, checkpoint names
   and per-token details as JSON.

### Models and data

The browser sends text to a local Python server. It serves only the app assets
and the analysis endpoint. The app does not save posts. Exported JSON includes
the original post, so check its contents before sharing.

| Live mode | Trained checkpoint files in `checkpoints/` |
|---|---|
| Single-task model (Model 1) | `lid_d128_l1.pt` and `sent_lr1e-3.pt` |
| Multitask model (scratch experiment) | `multitask_scratch.pt` |
| Model 2 (optional) | `hf/m2_lid.pt` and `hf/m2_sent.pt` |
| Model 3 (optional) | `hf/m3_multitask.pt` |
| Normalization in all modes | `translit_d128.pt` and the dictionary built from `data/processed/translit_train.jsonl` |

Each mode uses its own predicted tags for normalization. The scratch multitask
variant is distinct from XLM-R Model 3. The demo never reads cached predictions.
The report's controlled normalization study used the same Model 1 tagger for all models.

### Train and enable the optional XLM-R models

1. Open `colab/run_on_colab.ipynb` in Colab, select a T4 GPU and leave
   `BEST_ONLY = True`. Upload `SwitchLab_Training.zip` (or this entire project
   ZIP) when prompted. The training bundle contains code, the six processed LID
   and sentiment splits, and the selection settings.
2. Run through the verification and export cells. Download the resulting ZIP
   from **My Drive / SwitchLab**. Allow about 4 GB for the ZIP. Extract it
   into this project so `checkpoints/hf/` contains three .pt files, the tokenizer
   directory and training summaries. Keep any older weights in a separate copy.
3. Restart **Start Analyzer.cmd**. With the tokenizer present, it prefers the
   project's .venv if Transformers is available, otherwise it sets up the private
   environment. For manual launches, install `python -m pip install "transformers>=4.44"`
   in the app environment. With all three checkpoints, the header shows **4 modes · XLM-R**.
   XLM-R sentiment accepts up to 96 subword pieces.

### Comparing models on a laptop

SwitchLab loads one XLM-R checkpoint at a time and releases it after use.
The first comparison can take a few minutes on a slow disk. Reopening the
Windows launcher reuses the running server on port 8765. To load changed
code or newly extracted files, stop the previous server with Ctrl+C first.

On Windows the server limits its committed memory to 2,816 MiB and checks
available physical and virtual memory before loading XLM-R. If memory is low,
Compare shows the completed results with a warning. Close unused applications
and retry, or select a scratch model. This limit applies to the app only.

For training outside Colab, install the root requirements, then run on a GPU with
enough memory for XLM-R base and AdamW. The first run downloads the base model.

```sh
python scripts/run_all.py --stage hf --best-only
```

This selects the primary Model 2 configurations from `results/model2/selection.json`
and the Model 3 run with the highest average validation macro-F1. The bundled
defaults are 5e-5 for tagging, 3e-5 for sentiment and 3e-5 with LID weight 1.0 for
multitask. The tagger runs up to eight epochs, the others up to four. The best
validation epoch is restored before export. Each checkpoint contains the encoder
and task heads, architecture configuration, label order and run metadata.

The command skips the ablations and synthetic robustness evaluations. It records
fresh dev/test metrics beside the weights, preserving the original results. A
matching checkpoint and tokenizer enable resume even when training is offline.
Cached results alone cannot skip a missing model. Add `--force` to replace all
three checkpoints. Rerun scores may differ from the original study.

## Team

| Name | ID |
|---|---|
| نبيل عادل محمد | 2305371 |
| عمر نبيل ابراهيم | 2305429 |
| ستيفن مايكل عادل | 2305454 |
| مازن محمد حسيب | 2305607 |
| محمد نوح علي | 2305247 |

## Main results (test sets)

| Model | LID macro-F1 | LID accuracy | Sentiment macro-F1 | 100% Franco sentiment, raw → normalized |
|---|---|---|---|---|
| Model 1: Transformer from scratch | 0.850 | 0.916 | 0.528 | 0.381 → 0.502 |
| Model 2: XLM-R, one model per task | 0.913 | 0.956 | 0.579 | 0.466 → 0.534 |
| Model 3: XLM-R multitask | 0.912 | 0.954 | 0.583 | 0.207 → 0.533 |

Details, ablations, robustness curves and error analysis are in `notebooks/06_evaluation_comparison.ipynb` and in the report.

## Folder layout

```
app.py       local HTTP server and launcher
app/         browser interface and minimal runtime requirements
tests/       inference and local server tests
notebooks/   01–06 documented notebooks (run in order; they read results/ and run on CPU)
src/csa/     project package
  inference.py                                         CPU inference for SwitchLab
  text.py, data.py, franco.py, mixed.py, sample.py      preprocessing, datasets, normalization
  scratch/   Model 1: Transformer from scratch (attention, multi-head, masks, encoder, decoder)
  hf_models.py, hf_plan.py                              Models 2 and 3 (XLM-R fine-tuning, multitask)
  metrics.py, train_utils.py, report.py, analysis.py    training loop, metrics, error analysis
scripts/     run_all.py (all training), build_annotation_sample.py, agreement.py
colab/       run_on_colab.ipynb (selected XLM-R runs or the full experiment)
data/        processed/ (splits used by all models), annotation/ (our sample and GUIDELINES.md)
results/     scores, histories and predictions of every run (JSON); figures/
checkpoints/ best weights of the from-scratch models
report/      final report
```

## How to reproduce

1. Install the dependencies:

   ```
   pip install -r requirements.txt
   ```

2. Build the processed data from the raw sources. Skip this step if `data/processed/` is already present.

   ```
   python -c "import sys; sys.path.insert(0,'src'); from csa import data as D, mixed as M; D.build_lid(); D.build_lid_inter(); D.build_sentiment(); D.build_translit(); M.build_mixed_sets()"
   ```

3. To retrain every experiment on a GPU, open `colab/run_on_colab.ipynb`, set `BEST_ONLY = False` and upload the full updated project ZIP. On a local machine, run:

   ```
   python scripts/run_all.py
   ```

   Runs whose result already exists are cached; use `--force` to retrain them.
4. Run the notebooks `01` → `06`.

## Data sources

* **Arabizi code-switching corpus:** HaifaCLG/Arabizi, Shehadi & Wintner (2022), WANLP. Used for token-level language ID.
* **ArSarcasm-v2:** Abu Farha, Zaghouani & Magdy (2021). Used for sentiment, with dialect labels.
* **Arabizi transliteration pairs:** `arbml/Arabizi_Transliteration` on the Hugging Face Hub.
* **MUSE Arabic–English dictionary:** Conneau et al. (2018). Used only to build the synthetic English-switching test sets.
* **Our sample:** 100 Reddit posts selected for likely Egyptian Franco and English mixing. The original CSVs are pre-annotations. Reviewer A's confirmed sentiment review is stored separately. See [labeling guidelines](data/annotation/GUIDELINES.md).

## Dataset release bonus

Run `python scripts/dataset_release.py reviewer_B.json` to reproduce the
[agreement report](output/dataset/08e7665d6749/AGREEMENT.md) and build the
[release ZIP](output/dataset/08e7665d6749/SwitchLab_Sentiment.zip).
The two reviewers agreed on 69 of 100 posts (Cohen's κ = 0.4349).
The archive preserves both ratings and leaves shared sentiment blank on
the remaining 31 posts. See the [release notes](data/annotation/RELEASE.md).

## Declaration of AI assistance

OpenAI Codex helped implement and test SwitchLab, the XLM-R training and export
workflow, and draft the application documentation and report appendix. It also
extracted the confirmed workbook review and helped prepare the offline form,
annotation guide and release scripts.

This project was developed with the help of an AI assistant (Claude, by Anthropic). It helped with:

* writing and debugging the code;
* drafting the notebook explanations and the report;
* pre-annotating the token tags and sentiment of the 100-post sample. The draft CSVs remain unchanged for reproducibility. The sentiment release records the human reviews separately.

The team reviewed, ran and verified all code and results, and is responsible for the submitted work.
