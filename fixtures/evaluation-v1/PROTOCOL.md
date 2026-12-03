# Frozen evaluation v1 - XF04

Freeze these files in Git before case inference or tuning. `freeze.json` binds
the UTF-8/LF SHA256 of the corpus and both splits, fixed runtime/model settings
and ten predetermined answer IDs for later manual semantic review.

Development:24 cases, comprising8 answerable,8 unsupported and8 HTTP permission
denials. Held-out:16 cases, comprising8 answerable and8 unsupported. Each split
has2 explicit policy/human handoffs within its unsupported group; report these
separately from factual unsupported questions. Eight denials exercise missing,
invalid and disabled identities, ungranted/revoked/global-disabled chunks,
foreign traces and requester ingestion. A restricted synthetic canary is never
permitted to the normal reader. Only public synthetic content is included.

One pass runs development then held-out, preserving every response, miss and
operational error. Do not adjust prompts, thresholds, labels or corpus after
seeing results in XF04. Later tuning uses development only; replace a contaminated
holdout instead of quietly reusing it. The legacy16-case baseline is unchanged
and remains a separate diagnostic. Retrieval-only runs cannot claim generation
or unsupported-answer quality. Structural citation ID/quote checks cannot prove
semantic support; inspect the ten frozen answer IDs with the source facts.

The questions were authored together on a tiny already-known three-manual corpus.
The split is a procedural holdout, not an independent estimate of generalisation;
hit-at3 with only3 permitted documents is a weak coverage sanity check. Existing
7/8 held-out retrieval/handoff release targets and zero permission leaks remain
targets, not a release claim. Full December acceptance remains separate.
