# Phase 5K v0.1.1 identity-resolution hotfix

This hotfix was introduced after an outcome-blind audit of the Phase 5K v0.1 manual-review queue.
The audit showed systematic under-matching caused by requiring the Academy nominee and nominated film
to already appear as a Phase 1A IMDb `principal_cast` pair. This is especially incomplete for supporting
performers. No Rotten Tomatoes reception outcomes were read or used to motivate or tune this change.

Resolution hierarchy after the hotfix:

1. Preserve the original exact normalized name + title + ±1 year match on a frozen principal acting pair.
2. If that fails, resolve when there is exactly one frozen acting-person identity matching the Academy name
   and exactly one frozen film identity matching the Academy film title and ±1 year, independently. The
   official Academy nomination supplies the person-film relationship.
3. If exact title matching fails, allow punctuation/spacing-only compact-title recovery only when the
   corresponding principal acting pair exists in Phase 1A.
4. Otherwise retain the row for manual review.

Manual overrides now require that the selected person exists in the frozen acting-person universe and the
selected film exists in the frozen metadata backbone; a principal-cast pair is not required. Overrides remain
auditable and cannot introduce a new person or film outside the frozen inputs.

Model V1/V2 are unchanged. Phase 5 model development remains closed. Reception outcomes remain unread.
