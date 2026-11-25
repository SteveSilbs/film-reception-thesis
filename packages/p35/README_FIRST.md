# DMC — Chapter 2 TF-IDF Stopword Comparison Kit v0.1

This kit reruns the relevant **existing programs from your local** `dmc-film-reception-thesis` repository with (1) unchanged, original `stop_words=None` behavior and (2) English stopwords removed. It then compares matched numeric metrics and logs which vectorizers were actually affected.

**Important:** The original Python program files were not attached to the request. Therefore, the kit discovers them at execution time, and **cannot guarantee** that every prior TF-IDF program is runnable or that all their report formats can be compared. The script inventory, execution logs and vectorizer coverage file make any gaps explicit. Run `Inventory` first; if an important program is absent, share that inventory for a targeted follow-up.

## 1. Put the downloaded ZIP in the thesis root

Use the folder containing `scripts`, `data`, and `reports` (typically `dmc-film-reception-thesis`), not the parent `DMC_Thesis` folder. Open PowerShell there. Run:

```powershell
Expand-Archive -LiteralPath .\DMC_TFIDF_Stopword_Comparison_v01.zip -DestinationPath . -Force
```

This creates `DMC_TFIDF_Stopword_Comparison_v01` under the thesis folder.

## 2. Inventory: check what the kit found

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\DMC_TFIDF_Stopword_Comparison_v01\Run_Stopword_Comparison.ps1 -Batch Inventory
```

The inventory CSV is written in a **new sibling folder** `DMC_Stopword_Comparison_Runs\inventory_...\script_inventory.csv`. `core` means a Chapter 2.2 v0.3–v0.7 script; `extra` means a cross-corpus or word-TFIDF/PCA program. `other` means not automatically scheduled. Inspect that list; discovered scripts can be absent if filenames are atypical.

## 3. Batch 1: rerun core Chapter 2.2 models (both conditions)

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\DMC_TFIDF_Stopword_Comparison_v01\Run_Stopword_Comparison.ps1 -Batch Core
```

This chooses the Chapter 2.2 v0.3–v0.7 scripts, preserving their existing order, experiment splits, CV groups, random seeds, targets, model hyperparameters, and I/O logic. Each run is performed in a **physical copy** of the project, not directly in your thesis root. No original script is edited. The only intended intervention is scikit-learn's stopword processing.

## 4. Batch 2: word-PCA and cross-corpus extras

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\DMC_TFIDF_Stopword_Comparison_v01\Run_Stopword_Comparison.ps1 -Batch Extra
```

The extra batch discovers `Run_Word_TFIDF_PCA.ps1`, `Run_Cross_Corpus_Chapter2_v01.ps1` and similarly named scripts, if present. Original PowerShell launchers may require environment activation or arguments specific to your older installations. A failure is logged rather than silently represented as a successful rerun. You can run `-Batch All` instead of Core+Extra if you want to perform both together.

**If the environment is not detected:** Set `-Python` to an environment with scikit-learn, numpy, scipy, pandas and other original requirements. Example:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\DMC_TFIDF_Stopword_Comparison_v01\Run_Stopword_Comparison.ps1 -Batch Core -Python .\.venv\Scripts\python.exe
```

## 5. Examine the result

New results appear **beside** the original thesis folder, not inside it. Example:

```text
DMC_Thesis\
    dmc-film-reception-thesis\        <-- the originals, preserved
    DMC_Stopword_Comparison_Runs\
        inventory_YYYYMMDD_HHMMSS\
        YYYYMMDD_HHMMSS_core\
            COMPARISON_REPORT.html     <-- open this first
            READ_RESULTS_FIRST.txt
            metrics_comparison.csv     <-- numeric old/new/delta/% changes
            vectorizer_coverage.csv    <-- confirms treatment applied
            scripts_run.csv            <-- PASS/FAILED for each script
            script_inventory.csv       <-- discovered programs
            manifest.json             <-- reproducibility metadata
            logs\                      <-- each program's stdout/stderr
            work\none\reports\        <-- newly run baseline outputs
            work\english\reports\     <-- newly run stopword outputs
```

If a CSV reports `IMPROVED`, that metric improved in the new treatment run; `WORSE` means the opposite; `TIE` means numerically unchanged. `NO_MATCH` means automated matching failed, **not** no change. For MAE and RMSE, smaller is better; for R², larger is better. Consult the metric's split label before drawing a research conclusion.

`HISTORICAL_VS_RERUN_NONE` is a separate comparison to test whether the newly repeated **no-stopword** run reproduces the reports already in your original thesis folder. Any `DRIFT` is a warning to investigate before claiming stopwords caused a performance change. If historical metrics are unavailable or use different formats, historical parity is unverified.

## 6. Optional: make a small ZIP to upload for review

From your thesis root, run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\DMC_TFIDF_Stopword_Comparison_v01\Package_Results.ps1
```

This packages the latest comparison report, metrics, inventories, and logs but **does not** include giant duplicated data caches or working directories. You may upload this results ZIP for analysis.

## How character n-grams are handled

`TfidfVectorizer(stop_words='english', analyzer='char_wb')` does **not** actually remove words in scikit-learn. For any `word` analyzer, this kit filters the built-in `ENGLISH_STOP_WORDS`. For `char` or `char_wb` it removes those **whole words from the preprocessed text before character n-grams are generated**. The preprocessing approach is transparently reported as `ENGLISH_PRECHAR_FILTER`. These are two distinct but closely aligned implementations of the requested stopword-ablation condition.

The patch operates at scikit-learn's `CountVectorizer` methods, so it also covers pipelines using `CountVectorizer` before a `TfidfTransformer`. Custom analyzers, explicit preexisting stopword sets, arbitrary third-party vectorizers, and precomputed sparse TF-IDF matrices may be **unaffected**. Verify `vectorizer_coverage.csv` instead of assuming every script was changed.

## Safety and limitations

* Each baseline and English run needs a full physical copy of the repository (about twice the space of the project). Virtual environments, `.git` and package caches are excluded. Do not delete your original data to free disk space.
* A simple preflight blocks scripts containing apparent hard-coded Windows absolute paths, because they could write outside the copy. Check the flagged file and its log. `-AllowAbsolutePaths` bypasses that safety check **only if you personally verify the code is safe**. Python code imported from external packages or dynamically constructed absolute paths cannot be statically ruled out; the kit is a best-effort isolation tool, not an operating-system sandbox.
* If a PowerShell launcher expects the excluded `.venv` directory to exist *inside* the clone, it may fail. This is logged. The clone runs Python scripts with the original active interpreter to avoid modifying environment dependencies.
* Output matching is automatic for summary `.csv`, `.json` and simple metric `.txt` formats under `reports`. Other or unusually structured outputs require manual matching. A program can pass without producing a comparable numeric metric, so check the metrics rows.
* This is a **retrospective sensitivity experiment**. Even if the re-run scripts inspect 2015–2018 validation results, do not claim the validation results remain independently untouched. The Chapter 2.2 2019–2023 final-test period should remain unscored unless a new, explicitly authorized protocol permits it.
* The model selection protocol (e.g., choosing a different candidate after stopword filtering) is not identical to a fixed-hyperparameter ablation. Interpret which original phase produced each metric accordingly.

See `SCIENCE_AND_COVERAGE.md` for details and `KNOWN_PRIOR_METRICS.csv` for previously reported Chapter 2 reference figures.
