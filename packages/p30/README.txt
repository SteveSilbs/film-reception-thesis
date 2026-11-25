DMC — CRITIC-REVIEW TF-IDF / CROSS-KAGGLE MATCH v0.1
=================================================

WHAT THIS DOES
-------------
The canonical 13,180-film DMC master is from Andrea Villa's 2023
Clapper/Massive Rotten Tomatoes dataset; the existing Andrea critic-review
archive can already be joined exactly on film_id == review CSV id.

The DIFFERENT Stefano Leone Kaggle 2020 snapshot is optional, not necessary
to access critic-written reviews. Its files have separate schemas:
  rotten_tomatoes_movies.csv
    rotten_tomatoes_link, movie_title, original_release_date, ...
  rotten_tomatoes_critic_reviews.csv
    rotten_tomatoes_link, critic_name, review_content, ...

Within Stefano: rotten_tomatoes_link maps review -> Stefano movie.
Across datasets: Stefano rotten_tomatoes_link RT slug -> DMC master film_id,
verified against normalized titles. Conflicting names are held out;
unique title + year candidates are offered for MANUAL adjudication only.
No fuzzy matching, no auto-acceptance of title/year candidates.

Use only nonempty named PROFESSIONAL CRITIC excerpts from these review files.
No audience/user review text, movie-info, plot synopsis or critic consensus
is substituted for critic-authored review text.

Separate sources: Andrea is baseline. Append only unique Stefano excerpts
(by exact normalized review text within the same film). This does NOT detect
all near-duplicates or edited excerpt variants. Output audits quantify coverage,
new review count, duplicate text and unmatched Stefano records.

WINDOWS POWERSHELL COMMANDS
---------------------------
The original DMC project files, original curated export and new GitHub clone
remain untouched. For this experiment, use your ORIGINAL local thesis root:

  $base = "$env:USERPROFILE\OneDrive\Documents\DMC_Thesis"
  $root = "$base\dmc-film-reception-thesis"
  $py = "$root\.venv\Scripts\python.exe"
  $scriptDir = "$env:USERPROFILE\Downloads\DMC_Critic_Review_TFIDF_Bridge_v01"

Unzip this package to $scriptDir, or edit $scriptDir to the location extracted.
Check dependencies:
  & $py -m pip install pandas numpy pyarrow scikit-learn

A. FASTEST BASELINE (no extra Kaggle download needed):
  & $py "$scriptDir\build_critic_review_corpus_v01.py" --root "$root" --output "reports/critic_review_tfidf_andrea_v01"
  & $py "$scriptDir\run_critic_review_tfidf_v01.py" --root "$root" --input "reports/critic_review_tfidf_andrea_v01/critic_review_film_corpus.parquet" --output "reports/critic_review_tfidf_andrea_v01"

B. OPTIONAL: INCORPORATE STEFANO'S OLDER CRITIC REVIEWS
Download Stefano Leone's Kaggle ZIP from:
https://www.kaggle.com/datasets/stefanoleone992/rotten-tomatoes-movies-and-critic-reviews-dataset

Extract the TWO Stefano CSVs to this *separate* directory, not to data/raw:
  $old = "$base\Kaggle_Stefano_2020"
  New-Item -ItemType Directory -Path $old -Force | Out-Null

First, audit film matches without reading millions of reviews:
  & $py "$scriptDir\build_critic_review_corpus_v01.py" --root "$root" --stefano-dir "$old" --output "reports/critic_review_tfidf_merged_v01" --audit-only

Inspect:
  Import-Csv "$root\reports\critic_review_tfidf_merged_v01\stefano_film_matching_audit.csv" | Group-Object match_status | Select-Object Name,Count

Only if the match audit is acceptable, build and run the MERGED model:
  & $py "$scriptDir\build_critic_review_corpus_v01.py" --root "$root" --stefano-dir "$old" --output "reports/critic_review_tfidf_merged_v01"
  & $py "$scriptDir\run_critic_review_tfidf_v01.py" --root "$root" --input "reports/critic_review_tfidf_merged_v01/critic_review_film_corpus.parquet" --output "reports/critic_review_tfidf_merged_v01"

OUTPUTS (inside each experiment directory)
-----------------------------------------
critic_review_film_corpus.parquet  One row per 13,180 films; original labels,
                                   frozen split, concatenated critic excerpts.
film_review_coverage.csv         Film-level review support (no review text).
review_audit.json                Raw/accepted/duplicate/unmatched counts,
                                   input SHA256 and matching summary.
stefano_film_matching_audit.csv  Optional older movie crosswalk statuses.
tfidf_results.txt                Plain text validation metrics, 4 targets.
validation_metrics.csv           Same results as concise table.
tfidf_run_spec.json              Parameters and split protocol.

WHAT DOES 'SUCCESS' MEAN?
------------------------
1) Raw DMC IDs match 13,180 exactly; split counts 9,002 / 2,297 / 1,881.
2) For Stefano, inspect how many AUTO_EXACT_RT_SLUG_AND_TITLE matches exist.
3) Compare 'stefano_incremental_accepted_unique' to unmatched/duplicate counts
   in review_audit.json. If few new reviews or films, older data adds little.
4) Evaluate whether merged review TF-IDF improves validation MAE/R2 over
   Andrea-only, with the same frozen split. NEVER claim causal effect.

STUDY-DESIGN CAUTIONS
---------------------
- Critic review texts were authored after screenings; this is retrospective
  explanatory modeling, not pre-release prediction.
- Critics' RT score partially derives from the reviews being modeled. Higher
  fit to critic_score is NOT an independent discovery.
- Reviewed text may include excerpts, not full reviews; source snapshots differ.
- The canonical film cohort is frozen; older films not in it must NOT be appended
  as additional movie rows; reviews are attached only to matched existing IDs.
- Never randomly split reviews. Split FILMS using the frozen Phase 1C splits.
- Validation scores from this branch are explorative if previously examined;
  never claim the 2019-2023 final-test partition is newly pristine.
- The full critic text in critic_review_film_corpus.parquet is third-party text.
  Keep it PRIVATE and review permissions before uploading or publishing it.
- Do not automatically 'git add .' the original raw archives, merged text,
  proprietary metadata, API secrets or other externally sourced content.
- The Stefano crosswalk uses exact RT slugs and titles only. Title/year
  suggestions require manual adjudication to add; they are NOT accepted by
  this v0.1 script. Larger coverage requires a separate audited revision.
- A current dataset SHA256 must be logged; v0.1 logs every used input.
- Scripts are independent and DO NOT modify the existing TF-IDF Phase 2.2
  plot-text v0.8 results or Phase 6S outputs.

SOURCE LINKS / PROVENANCE
-------------------------
Andrea Villa (April 2023 source family):
https://www.kaggle.com/datasets/andrezaza/clapper-massive-rotten-tomatoes-movies-and-reviews
Stefano Leone (October 2020):
https://www.kaggle.com/datasets/stefanoleone992/rotten-tomatoes-movies-and-critic-reviews-dataset

SOFTWARE REQUIREMENTS
---------------------
Python 3.10+, pandas, numpy, pyarrow, scikit-learn. Scripts have not been run
against your local master or Stefano review CSVs in this environment. The
resulting coverage statistics must be measured, not assumed.
