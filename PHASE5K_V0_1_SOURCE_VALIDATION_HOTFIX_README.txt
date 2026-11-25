Phase 5K v0.1 — Academy source-validation hotfix

Purpose
-------
Replace only scripts/fetch_phase5k_academy_acting_records_v01.py with a hardened
Academy fetcher after a real source snapshot produced duplicate normalized
nominee/film/category/year keys during parsing.

This hotfix does NOT alter:
- Oscar acting categories;
- first-win event definition;
- 1974–2016 primary horizon;
- PRE / washout / POST windows;
- support thresholds;
- control-contamination rules;
- Academy→IMDb identity logic;
- any reception outcome analysis.

Source hardening
----------------
The replacement fetcher:
- creates a browser-like requests.Session and warms it on the Academy home page;
- fetches each award show twice (all records and winners-only);
- rejects Browser Unsupported, access-denied, or CAPTCHA responses;
- rejects HTTP-200 responses that do not contain the requested ceremony marker;
- rejects responses with no acting-category text;
- hashes every accepted HTML page and writes a deterministic source manifest;
- supports both source_page_manifest and source_manifest configuration-key names.

Required clean rerun
--------------------
From the repository root in PowerShell:

  Remove-Item data\raw\phase5k_academy_v01 -Recurse -Force -ErrorAction SilentlyContinue
  Remove-Item reports\phase5k\phase5k_v01_academy_source_manifest.csv -Force -ErrorAction SilentlyContinue
  Remove-Item reports\phase5k\phase5k_v01_academy_source_page_manifest.csv -Force -ErrorAction SilentlyContinue

  python scripts\fetch_phase5k_academy_acting_records_v01.py

Then verify show 46 contains the expected real Academy results rather than a
fallback/error page:

  Select-String -Path data\raw\phase5k_academy_v01\academy_show_046_all.html -Pattern "Marlon Brando"

Then rerun:

  python scripts\build_phase5k_oscar_event_design_freeze_v01.py
  python scripts\verify_phase5k_v01_outputs.py

Expected source-level benchmark from the previously validated Phase 5K run:
- 95 award shows / 190 HTML pages;
- parsed Academy acting registry: 2,475 records.

If the hardened fetcher itself stops, do not bypass the guard. Preserve the
error output because it identifies the specific Academy page that was invalid.
