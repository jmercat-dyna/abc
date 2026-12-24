# Simulator task/protocol versions

`abc_sim/VERSION` versions simulator behavior and scoring independently of the
`abc-minimal` package release. Bump the major number for incompatible scoring
or episode termination; bump minor for compatible task features; bump patch
for fixes that preserve protocol semantics. Record this value as `sim_version`
in eval artifacts. Historical unversioned runs must not be mixed with a
versioned protocol.

## 3.3.0

- Sample conveyor belt speeds from 0.05–0.10 m/s, the range recorded in
  the ABC conveyor training demonstrations. Under the same seed the belt
  moves in the same direction at half the previous speed. Object choices,
  spawn poses and scoring are unchanged.
- Give the sweep tabletop a finite collision surface matching its visible
  footprint and top height. Loose objects outside the box can fall or
  collide with the other scene geometry.
- Disable multicontact CCD in the sweep scene. On MuJoCo 3.15, 13 of 30
  training demonstrations reintegrated successfully with the finite table
  and this contact setting, compared with one using the finite table alone.
- Disqualify sweep episodes when both fingers of one gripper maintain direct
  contact with an active paper scrap for at least 100 ms. Brush and dustpan
  contact remain allowed.
- Increase ball-tray sliding friction from 0.08 to 0.20. Rolling and
  torsional friction, perturbations, the countdown, and scoring are unchanged.
- `sort_lego_blocks`: a block counts as sorted when its centre is anywhere
  inside its own bin: inside the inner faces of the walls and no higher than
  the rim. The inside is measured from each bin's collision geometry in the
  compiled model, so it follows the bin style and scale. The old goal box
  (half-size 54 x 50 mm before scaling) stopped about 1 cm short of the
  walls, so a block standing on edge against a wall was not counted. In 460
  saved 3.2.0 episodes, 102 such blocks are now counted, 75 of 117 failed
  episodes become successes, and every previous success stays a success. The
  new inside contains the old box, so nothing the old rule counted is lost.
  Blocks on a rim, leaning on a bin's outside, above the rim or in another
  colour's bin still do not count. Spawn layouts, physics and the time limit
  are unchanged.

## 3.2.1

- Refresh fixed-body geometry in MJWarp after randomization. Live cameras use
  the randomized pose, and parallel worlds use their own pose for collisions.
  A provider built after randomization keeps the geometry it uploaded until
  a body pose changes. Task and scoring rules stay on the 3.2 protocol.

## 3.2.0

- Spread each mug's 0.05 kg over all of its visual meshes at one density.
  The mass used to sit on the first visual mesh only. For `mug_1` that mesh
  is a small fragment: its rotational inertia was 27-254x too small and its
  centre of mass 5.1 cm off the mug, so the stiff mug contact launched it out
  of the scene at the first table contact (seed 20260514 of
  `hang_mug_on_mug_rack`: 35 m away after 2 s; now it settles within 2 cm).
  The other two-mesh variants (`mug_0`, `mug_3`, `mug_14`, `mug_15`,
  `mug_17`, `mug_18`) gain up to 1.5x inertia and move their centre of mass
  by 0.3-0.6 cm. Single-mesh variants are unchanged. This applies to both mug
  tasks.
- `hang_mug_on_mug_rack`: a mug that has left the scene (non-finite pose,
  below z = -0.25 m or more than 5 m from the rack) is dropped from the
  success requirement with a warning, and success is judged on the remaining
  mugs. Losing every mug is never a success. A mug on the table or floor stays
  required. The per-mug hanging test and `reward` (hanging over all mugs) are
  unchanged. New metrics: `mug_vanished`, `num_required_mugs`. This is a
  narrow task change alongside a bug fix, so the minor version is bumped.
- On reset, `MuJoCoYAMEnv` checks each newly compiled model once and logs a
  warning for every free object with a point-like inertia or a centre of mass
  outside its collision box (`abc_sim.mass_properties`). No bundled task
  triggers it.
- Spawn overlaps that ejected objects on the first steps (fixed at the
  placement source; affected seeds get new layouts, all others are unchanged):
  - `inhand_transfer_item_to_other_side`: the object used to spawn with its
    origin at z = 0.82 whatever its size. Cheese graters' collision bottoms
    sit 0.10-0.25 m below their origin, so every grater variant started up to
    10 cm inside the table and was launched 1-10 m; some 1.2x water bottles and
    dish brushes started up to 3 cm inside and hopped. The object is now
    lowered or raised so its lowest collision vertex is 2 mm above the table,
    on reset and on `apply()` replay (a recorded legacy z is re-derived), and
    the recorded `pos` holds that height. Upright graters now rest with their
    origin 0.85-0.93 m high, above the evaluator's 0.85 m resting limit, so an
    upright grater cannot score; scoring is unchanged.
  - `set_up_chess_pieces_on_board`: the tin/board clearance test ignored the
    tin's yaw and under-sized both footprints, and after 100 failed tin
    candidates the last (overlapping) one was used. The test now also checks
    the compiled, yawed collision footprints with 1 cm clearance and resamples
    the setup when no tin pose fits (seeds 20260568, 20260581, 20260590,
    20260599 and 20260602 had the tin 13-31 mm inside the board). Tilted
    pieces in the tin that lean into a wall are pushed back out along the
    contact normal, and a setup with a tin contact deeper than 2 mm is
    rejected. In `knocked_setup`, pieces may no longer start more than 2 mm
    inside each other (seeds 20260517, 20260543, 20260549).
  - `throw_plastic_bottles_in_bin`: table bounds constrain bottle origins only,
    so a lying bottle near the back or a side edge had its cap or neck 1-15 mm
    inside the room wall (13/100 seeds; 4 ejected). Placements whose objects
    start more than 1 mm inside static scene geometry are now resampled.
  - `build_wood_block_tower` (one fixed layout, no randomizer): every block
    spawned with its origin at z = 0.77, but `L_block_1`'s origin is 45 mm
    above its collision bottom, so it started 25 mm inside the table on every
    seed and jumped ~0.4 m. It now spawns at z = 0.797 (body pos and `home`
    keyframe), 2 mm above the table like the other blocks (1.7-2.5 mm). The
    task has no evaluator, so there is no scoring to change.
  - `sort_nuts_and_bolts`: generated bolt slots stand bolts upright on their
    hex head but used the nut slot height (z = 0.75576), so every bolt
    started 16-20 mm inside the table and popped up at ~0.5 m/s. Bolt slots
    now use z = 0.7734, the bolt's own resting height (head flush with the
    table, as for nuts); bolts start where they used to settle. Nut and lego
    slots are unchanged. Seeds 20260558 and 20260574 get new horizontal
    layouts (the raised bolts change which candidates the contact check
    rejects); the other 98/100 only change bolt heights.
  - `sweep_away_paper_scraps_from_table`: scraps get a random roll/pitch and
    the bin a random scale around fixed origin heights, which left every scrap
    6-13 mm and most bins 5-7 mm inside the table. Any bin or active scrap
    whose collision geometry is inside the table is now raised until its
    lowest collision point is 2 mm above it, before the contact check, on
    reset and on `apply()` replay; the recorded `pos` holds that height. The
    brush and dustpan are untouched. Horizontal layouts are unchanged on all
    100 audited seeds.
- Every reset checks the free objects' reset pose and logs a warning for any
  object more than 5 mm inside another collision geom
  (`abc_sim.initial_penetration`), once per object pair and env. Several
  bundled tasks still trigger it with overlaps that settle without ejecting
  anything (see the README).

## 3.1.2

- Preserve the merged MuJoCo 3.15.0 / MuJoCo Warp 3.15.0 / Warp 1.18.0 runtime,
  canonical renderer background, scoring and simulator-error accounting.
- Disable multicontact CCD only in the fixed and flexible chess scenes. This
  retains the task-local collision guard validated against malformed pawn/floor
  contacts on MuJoCo 3.8.1; 3.15 already fixes that historical engine fault.
  Solver, timestep, geometry, masses and friction are unchanged.
- Keep a managed uv MuJoCo 3.15.0 override: the i2rt deployment extra still
  declares MuJoCo 3.3.5 and otherwise makes project resolution fail.
- Add actual-mesh captured-contact, released-support and separation regressions
  for both chess variants. Keep the historical failing reproduction conditional
  on MuJoCo 3.8.1. Version 3.0.2 canonical-runtime rollout evidence is separate
  from validation of this combined latest-runtime source.
- The full latest-runtime bottle comparison remains 32/50 versus 42/50 canonical.
  Retaining the selected newer runtime does not establish policy equivalence.

## 3.1.1

- Explicitly preserve the canonical MJWarp 3.10 background color
  `(0.1, 0.1, 0.2, 1.0)` in both direct rendering and Madrona background
  capture. MJWarp 3.15 defaults to black; inheriting that default changes
  policy observations despite identical scene and camera poses.
- Preserve physics and scoring. This patch restores the intended
  training-compatible appearance; learned-policy validation remains pending.

## 3.1.0

- Adopt the matched MuJoCo 3.15.0, MuJoCo Warp 3.15.0 and Warp 1.18.0
  runtime as the default. Remove the obsolete MuJoCo version override.
- Normalize primitive enum values to Python integers for compatible cylinder
  and capsule detection across MuJoCo/NumPy versions.
- Preserve scoring thresholds and simulator-error accounting. Contact manifolds
  and force allocation can change: 299/300 sampled training pose rescores
  retain their outcome/status, while one mug falls below the unchanged 25%
  peg-load cutoff. Keep new results separate from previous-engine results.
- Retain the task-local nuts midpoint opt-out for compatibility; the new engine
  also remains stable without it in three full-length bounded-control tests.
- Old binary models and packed integration states are not portable across this
  engine change. Rebuild XML and map named state fields for cross-version replay.
- CPU physics, recorded replay and CPU rendering checks passed; CUDA rendering
  and learned-policy evaluations remain unverified pending GPU allocation.

## 3.0.1

- Disable free-body midpoint integration only for the nuts-and-bolts scene
  under the pinned MuJoCo 3.8.1 runtime, using `implicitfast` with the supported
  `invdiscrete` opt-out flag. The previous midpoint update makes nut rotational
  damping add energy: a 0.1 rad/s rotation doubles each 2 ms step and triggers
  BADQACC instead of dissipating energy.
- Preserve mass, inertia, damping, friction, contacts, timestep and scoring.
  The task-specific flag keeps rendering/batching compatible with the pinned
  MuJoCo Warp versions; switching to `implicit` would reject models in the
  upstream 3.8.0.3 backend. No discrete inverse-dynamics caller is used here.
- Retain instability detection and separate simulator-error accounting. This
  numerical fix changes task dynamics and requires separately versioned results.
  It does not claim to fix the independently observed chess solver errors.

## 3.0.0

- Ball-tray balancing now uses the actual scaled, rotated collision floor
  footprint rather than the smaller centering region. A ball center outside
  that footprint or at/below its top plane is latched failure (1 micrometre
  configurable plane tolerance). The sphere radius is read from the model.
- Require both handles and a lifted, table-free tray throughout the sampled
  countdown. Lift means at least 1 mm above the randomized reset height and
  no tray/table contact; the threshold is configurable. Countdown completion
  qualifies success, but native rollout continues until a configurable 30-second
  timeout or failure. Later ball loss revokes success; setting the tray down
  after qualification is allowed if the ball remains on it.
- Change the default minimum threaded-peg load from 50% to 25% of mug weight.
  The user reviewed a released training-demo mug supported about 42% by its
  threaded peg and 56% by the trunk and defined that shared-support pose as
  success. This deliberately changes the scoring criterion and is a major
  protocol version bump.
- Keep the threshold configurable; an explicit `support_weight_fraction=0.5`
  retains the stricter minimum. Empty-handle threading, release and rejection
  of table/gripper/unsupported stack/deep penetration remain unchanged.

- Conveyor pickup records genuine opposing-finger, lifted pickup at every physics
  substep. An object that leaves the belt before pickup or bin placement latches
  terminal failure; pushing an object off the belt cannot count as pickup.
- Grab-from-clutter latches failure immediately when a wrong object enters the
  crate. Released, floor-supported target placement starts a configurable
  three-second settling deadline. Success requires the target to remain inside
  at that deadline. Batched scoring uses each world's actual simulation clock.
- Detect MuJoCo BADQPOS/BADQVEL/BADQACC warnings and time regression at each CPU
  physics step, and stop before recording/scoring an automatic-reset frame.
  Record these episodes as `simulation_error`, with null success, and exclude
  them from model success/reward denominators. Preserve attempted and valid
  trial counts separately. This guard prevents silent continuation; it does
  not establish or repair the numerical trigger of the reported nuts scene.

## 2.0.3

- Search a bounded set of points on the actual peg segment within the
  collision-derived handle x envelope. An enclosed empty handle opening may
  contain the peg tip or an offset portion of the segment rather than the
  vessel-center plane; training replay and closeups confirmed both cases.
- Retain outside-vessel, solid-occupancy, four-ray enclosure, released-contact
  and minimum peg-load requirements. No extrapolation beyond the peg and no
  dense uniform segment sampling are introduced.

## 2.0.2

- Permit shallow non-supporting contact with another rack peg without adding
  that contact's force to the required threaded-handle load.
- Permit shallow mug-to-mug tangency only when both mugs independently have
  released threaded-handle support and the required peg load. Unsupported
  stacks, table/gripper contacts and deep mug/rack penetration still fail.
- Training replay disagreements motivated these incidental-contact fixes;
  they preserve the intended criterion that every mug hangs independently.

## 2.0.1

- Allow shallow incidental trunk/base bracing alongside released, threaded
  handle support. Verified training replays exposed false negatives when mugs
  genuinely hung from a peg but lightly touched other rack collision pieces.
- Retain the configured minimum peg load, empty-handle geometry and rejection
  of table/mug-stack/gripper contact or deep rack penetration. Bracing alone
  never counts as hanging.
- Reuse reset MuJoCo scratch data and memoize per-sample peg geometry checks
  without changing scoring criteria.

## 2.0.0

- Require mug handles to enclose and bear load on a rack peg after release;
  nearby table mugs or stacked mugs no longer count as hanging.
- Put-relative placement tolerances become shared validated configuration for
  sampler/scorer, including task-specific evaluator options.
- Package and report an independent simulator protocol version.

## 1.0.0 — retrospective baseline

Commit `d8e7ad519d70b98d894f4ae7b49c76f384eac7e9` defines this baseline;
that historical commit did not yet contain a version file.

- Held ball-tray countdown completion replaces passive survival success.
- Relative prompts reject already-solved reset geometry and retry transient
  sampling failures.
- Invalid opaque-box insertions terminate failed episodes; exact counts retain
  final-state success, with `ever_correct` as a diagnostic.
