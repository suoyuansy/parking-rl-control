# Restricted Initial States and Longer Training Plan

Requirements: narrow ego resets while retaining randomized near/side starts, increase the proposed SAC/PPO budget, explain reference budgets accurately, and provide visualized commands. Keep v9 state/action/reward/success contracts and preserve old runs.

- [x] Add failing bounds/heading/default-budget/manifest regressions.
- [x] Replace global starts with near60%/side40%. Target-frame center ranges: near lateral+/-0.25m, longitudinal+/-[1,3.5]m, axis heading+/-10deg; side lateral+/-[3.8,5.2]m, longitudinal+/-[3.8,4.8]m, outward horizontal heading+/-15deg. Speed/steering start0. Existing full-body rejection remains.
- [x] Record the actual sampler specification in fresh training/evaluation manifests; keep v9 model compatibility because observations/rewards/dynamics are unchanged. Old source-version provenance remains valid; resumed runs record the new sampler.
- [x] Set shared default training budget2,000,000 steps, not episodes or PPO epochs. Do not start long training automatically.
- [x] Update README/main and gallery as needed, parameter and technical docs, progress, and compare pinned reference scripts (configured limits, not verified realized budgets).
- [x] Run focused/full tests, SB3check, independent review, commit and push.

Implementation constants go in config.py, not additional EnvConfig JSON fields. The existing43 environment fields remain unchanged. Exact sampler parameters are copied into manifests to make source constants reviewable. User explicitly requests implementation in the current checkout; no new environment or worktree.

Evidence:4 expected failing regressions before implementation;71 focused tests passed. Independent source review found no important issue and100 rotated-layout samples passed. Final fullsuite:163 passed in58.41s,20knownPPOGPUefficiencywarnings;SB3CLIcheckpassed. No longtraining started; existing wide-startv9 run preserved.

Final documentation review caught oldglobal rows and literal newline escapes; removed and audited tables/headers/links. Commit/push are the closing action after verification.

Final independent review: no important issue remains. Both2Mcommands, sampler tables/gallery,43JSONfields, v9 compatibility/provenance and pinned reference budgets verified. Existing535episode/54success wide-start run is historical, not a newrestrictedexperiment. No2M training launched.
