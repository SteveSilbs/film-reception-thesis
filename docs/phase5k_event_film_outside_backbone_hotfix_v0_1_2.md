# Phase 5K v0.1.2 event-film-outside-backbone hotfix

Phase 5K v0.1.1 reduced the focal manual-review queue from 60 to 32 and resolved 142/145 first-win events.
The remaining three first-win winners were manually diagnosed as having unambiguous Academy/IMDb person identities
and unambiguous canonical IMDb event-film identities, but those event films do not exist anywhere in the frozen
Phase 1A metadata backbone.

The v0.1.2 hotfix does **not** add those films to Phase 1A, does not alter Model V1/V2, and does not read reception
outcomes. Instead it introduces an auditable exception registry for a narrow condition: a verified Academy nominee
person exists in the frozen acting-person universe, while the canonical IMDb event film is verified to be absent
from the frozen metadata backbone. In that condition Phase 5K retains the resolved person identity, records the
external IMDb event-film ID, leaves internal `film_id` blank, and marks the status
`manual_verified_event_film_outside_backbone`.

This is valid for event-study support counting because the nominated event film is absent from the frozen film
backbone and therefore cannot enter the pre/post acting-film counts. The verifier explicitly checks that no internal
film ID is invented and that the external IMDb event-film ID is not present in frozen Phase 1A metadata.

The same mechanism may be used for later manual closeout rows only after equivalent identity verification.
