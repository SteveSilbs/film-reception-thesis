DMC Critic-Review TF-IDF Bridge v0.1.1 — Stefano audit date hotfix
================================================================

ERROR FIXED
-----------
The v0.1 Stefano film matching audit fails with:
  ValueError: cannot convert float NaN to integer
in prepare_stefano_movies when Stefano original_release_date is missing.

CAUSE
-----
A pandas column containing both integer years and missing values is often
represented as float with NaN for missing values. In v0.1, `row.old_year is not
None` mistakenly treats NaN as a valid year and attempts `int(NaN)`.

FIX
---
The movie-matching loop now normalizes `row.old_year` via year_of(), which
returns either an integer or None. A year difference is only calculated when
both sources have valid years. Title/year suggestions also use the normalized
year. Direct matching still requires RT slug and normalized title agreement.
This fix does not loosen matching rules or change the frozen film cohort.

FILES
-----
build_critic_review_corpus_v01.py  v0.1.1 corrected drop-in script
run_critic_review_tfidf_v01.py    unchanged v0.1 modeling script
test_matching_core_v01.py        tests, including missing dates
README.txt                       original package instructions
HOTFIX_v011_README.txt           this file

EXTRACT TO A NEW FOLDER
-----------------------
  $scriptDir = "$env:USERPROFILE\Downloads\DMC_Critic_Review_TFIDF_Bridge_v011"

If your downloaded zip is located in Downloads:
  Expand-Archive -LiteralPath "$env:USERPROFILE\Downloads\DMC_Critic_Review_TFIDF_Bridge_v011.zip" -DestinationPath $scriptDir -Force

YOUR EXISTING VARIABLES
-----------------------
  $root = "$env:USERPROFILE\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis"
  $py = "$root\.venv\Scripts\python.exe"
  $old = "$env:USERPROFILE\OneDrive\Documents\DMC_Thesis\Kaggle_Stefano_2020"

RUN UNIT TESTS (optional):
  & $py -m unittest discover -s $scriptDir -p "test_matching_core_v01.py" -v

RE-RUN THE FAILED AUDIT ONLY:
  & $py "$scriptDir\build_critic_review_corpus_v01.py" `
    --root "$root" `
    --stefano-dir "$old" `
    --output "reports/critic_review_tfidf_merged_v01" `
    --audit-only

CHECK MATCHES:
  Import-Csv "$root\reports\critic_review_tfidf_merged_v01\stefano_film_matching_audit.csv" |
    Group-Object match_status |
    Select-Object Name, Count

If this command succeeds, review match counts before building the merged
review corpus or rerunning TF-IDF. Your existing Andrea-only results do not
need to be rerun.

PRIVACY: Audits may include source titles/links. Full merged critic texts
are copyrighted third-party content; do not commit them to a public repo.
