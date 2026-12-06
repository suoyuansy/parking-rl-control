# Centered Parking and Reward Revision Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans with test-driven-development; obtain one final independent review.

**Goal:** Implement the user's centered fixed parking scene, eight rays, broader starts, bidirectional parallel parking success and fused rewards.

**Architecture:** Keep rear-axle bicycle dynamics and SAC/PPO unchanged. Use body-center goal errors in the target frame, an orientation axis modulo pi, and one current-state lidar scan for both observation and rewards. Put reward calculations in a focused rewards module.

**Spec:** This document records the user's current request and engineering defaults below.

## Requirements and defaults

- World remains 20 by 15 m, step 0.1 s; fixed target center (0,0), neighbors (+/-2.8,0). Do not randomize the layout by default.
- Keep physical speed +/-1.2 m/s, acceleration +/-1 m/s2, steering +/-0.6 rad and steering rate +/-0.5 rad/s.
- Eight equal rays cover 360 degrees at 45-degree intervals, range 5 m. Observation has 17 floats: body-relative target-center offset, sin/cos of twice relative heading, speed, steering, elapsed-time feature, hold fraction, eight ranges, last motion direction.
- Success requires full body inside target, center distance <=0.30 m, axis heading error <=10 degrees, |speed|<=0.05 m/s, no failure, for two consecutive steps. Do not require wheel centering. Physical steering limits still apply.
- Reference cost D=sqrt(|e_long|+|e_lateral|+0.1*(1-|cos(alpha)|+|sin(alpha)|)). Target-frame coordinates and body center make this invariant to world pose and nose/tail orientation.
- Preserve PBRS with Phi=-D and weight10; add running pose cost -D*dt. Preserve integrated time cost, reversal20/deadband0.02, and terminal +/-100. Gamma remains0.995.
- Add slot-overlap-weighted normalized speed squared penalty, weight4 per second. Do not add a positive per-step occupancy bonus.
- Penalize any first-hit boundary inside radar range, weight2 per second; risk=max(0.1+0.9*(1-d/range)). Neighbor penalty only when beam clearance from body surface <0.40m, weight2 per second, quadratic risk. Take worst beam, not a sum; no-hit has zero risk.
- Starts mix near30%, side30%, global40% candidates; broaden headings, permit both ends of the slot; initial speed/steering remain zero. Reject full-body collisions, world exits and already-successful starts. Accepted mixture changes under rejection and has no reachability guarantee.
- Bump task identity to v9, reject old models before creating outputs, preserve historical runs. No package installation, environment recreation or long training.
- Update current docs, examples, parameter definitions and two scene PNGs. Preserve historical progress entries.

## Work and checks

- [x] Add behavior regressions and observe expected failures for symmetry, success, rewards, scan size and reset diversity.
- [x] Implement config, body-center errors, sensors/rewards, environment, display and evaluation provenance; update tests whose old task contracts changed.
- [x] Run targeted then full pytest; run Gymnasium/SB3 check and real short SAC/PPO learning/save/reload using full production settings.
- [x] Review reward ranking for stopped/moving-in-slot, boundary detection, close neighbors, both parking directions and frame interruption.
- [x] Update README/TECHNICAL_PLAN/PARAMETERS/PROGRESS and scene illustrations, obtain independent review, commit and push authorized project changes.

## Review focus

- Opposite heading must use the same body center, not the old canonical rear-axle target.
- Post-motion scan must be shared by reward and next observation; eight rays never replace full-body collision checks.
- Zero/no-hit/exact-range boundary returns and close obstacles must not generate spurious rewards.
- Success holding resets on an intervening bad frame; true terminal conditions take priority over truncation.
- New reward components and observation schema must appear in exports; v8 checkpoints must be rejected.

## Execution notes

- Work in the existing clean checkout requested by the user for VS Code; do not create a second project or environment. User has requested direct implementation and previously authorized commits/pushes.
- This is a requested combined task revision, not a single-factor performance experiment. Passing implementation checks does not establish a higher learned success rate.

- Validation:159 passed in103.70s;20 PPO GPU efficiency warnings. SB3 check passed. Full-settings CPU SAC5120/32updates andPPO1024/10epochs saved/reloaded with identical weights/actions. 43config fields and doclinks audited. Independent source review found no important issue; evaluation schema minor fixed with regression. No long training and no oldrun deletions.

- Final source/document review: no important issue. README section3 and both images match the user-requested layout, centered geometry and eight rays. Local verification complete; commit/push executed as the closing step.
