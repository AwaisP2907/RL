# Feeding arm in MuJoCo: PPO against IK + PD

A MuJoCo model of my 5-joint feeding arm, fitted to logs from the real hardware, and a comparison of two reaching controllers on it: closed-form inverse kinematics with the drives' PD loops, and a PPO policy. Both run through the same firmware speed cap, drive loops, current limit, friction and gearbox backlash, and are scored on 200 held-out reaches and on six arms with changed mass and friction.

Everything here is simulation. No learned policy has run on the real arm. The task is reaching: put the fork tip on a point in space with the fork level.

<p>
  <img src="figs/render_reach.png" width="34%" alt="The simulated arm reaching a target">
  <img src="figs/reach_side_by_side.gif" width="62%" alt="IK + PD and PPO reaching the same targets">
</p>

*Left: the model, built from the arm's CAD. Right: IK + PD and PPO on the same five targets, 2× speed.*

## Result

Success rate and median final fork-tip error over 200 held-out reaches. Success means the tip ends within 10 mm of the target with the fork within 10° of level. PPO cells are the mean of three training seeds, with the lowest and highest seed in brackets.

| Arm tested | IK + PD | IK + PD + sag offset | PPO, nominal training | PPO, randomised training |
| --- | --- | --- | --- | --- |
| Nominal | 100 %, 6.5 mm | 100 %, 0.6 mm | 98 % (98–98), 1.2 mm | 98 % (98–98), 1.5 mm |
| Mass −40 % | 100 %, 2.6 mm | 100 %, 7.2 mm | 96 % (94–98), 7.5 mm | 94 % (86–98), 6.3 mm |
| Mass +15 % | 77 %, 6.7 mm | 77 %, 0.7 mm | 82 % (80–82), 1.6 mm | 80 % (77–82), 2.0 mm |
| Friction ×0.25 | 100 %, 6.5 mm | 100 %, 0.6 mm | 76 % (71–81), 5.8 mm | 90 % (86–94), 4.5 mm |
| Friction ×2 | 100 %, 6.5 mm | 100 %, 0.6 mm | 98 % (98–98), 1.2 mm | 98 % (98–98), 1.5 mm |
| Mass −40 %, friction ×0.25 | 100 %, 2.6 mm | 100 %, 7.2 mm | 79 % (74–84), 8.0 mm | 91 % (84–95), 6.6 mm |
| Mass +15 %, friction ×2 | 60 %, 7.0 mm | 60 %, 0.7 mm | 66 % (65–67), 2.1 mm | 65 % (63–66), 2.6 mm |

![Final error and success rate for each controller on each arm](figs/results_comparison.png)

- **PPO is more accurate than the plain baseline, and the reason is backlash.** The gearboxes have 0.8° (shoulder) and 0.45° (elbow) of play, and the encoders sit on the motor side. Gravity rests each link on the low side of its play, so the tip ends 5 to 7 mm from where the encoders say it is. PPO is rewarded on the true tip position in training and learns to aim high. Removing the play from the model takes the baseline from 6.4 mm to 0.6 mm, which confirms the cause.
- **One calibration beats it.** Adding half the play to the shoulder and elbow targets (the "sag offset" column) gets the baseline to 0.6 mm with all 200 reached. PPO also misses the same five edge-of-workspace targets with every seed, where the exact IK does not.
- **A fixed correction, learned or typed in, suits one load.** On the 40 % lighter arm the spring lifts the shoulder to the other side of its play on about half the targets. Both corrected controllers then land about 7 mm off, worse than the plain baseline's 2.6 mm.
- **Reacting to error helps a little when the motors saturate.** At +15 % mass the shoulder cannot push into some poses. The baseline plans once and waits (77 %); PPO makes up some height with the elbow and wrist (80 to 82 %).
- **PPO excites the arm when friction is low.** The drive loops rely on gearbox friction for damping. At a quarter of the friction PPO oscillates on most reaches and succeeds on 76 % (90 % with domain randomisation), against 100 % for the baseline.
- **Time to reach is the same**, about 3.5 s, because the firmware's 10°/s speed cap sets the pace for both.

Domain randomisation bought robustness to low friction and nothing else measurable; it cost about 0.3 mm of accuracy on the nominal arm.

## How the model is checked against the real arm

Three checks, all on motor-side quantities (encoder angle and motor current) logged from the hardware.

**Bare actuator, step response.** Friction and rotor inertia are fitted to one logged 7.3° step; the simulated step then matches it to 0.09° rms. On two other logged steps with different gains, which the fit never saw, it matches to 0.25° and 0.15°.

![A logged step response of the real actuator against the simulation](figs/step_overlay.png)

**Built arm, holding current.** Each brushless joint of the real arm was driven slowly up and back through the same angles. Half the difference between the two currents is friction; their average is the current needed to hold the arm against gravity and the spring. The same sweep is replayed in the simulation by `check_holding_current.py`.

| Shoulder angle (elbow folded) | Real arm (A) | Sim, CAD estimates (A) | Sim, fitted (A) |
| --- | --- | --- | --- |
| 12° | 1.32 | 4.23 | 1.54 |
| 18° | 2.22 | 4.72 | 2.21 |
| 24° | 2.73 | 5.17 | 2.91 |
| 30° | 3.90 | 5.55 | 3.54 |
| 33° | 4.09 | 5.71 | 3.80 |

Over the sweep the shoulder's error went from 2.3 A rms to 0.21 A, and the elbow's from 0.29 A to 0.09 A. The real points scatter by about 0.18 A and 0.10 A around a smooth line.

![Holding current of the real arm against the simulation, before and after fitting](figs/holding_current_fit.png)

**Built arm, friction.** From the same sweeps, the simulation's friction is within 0.10 A rms of the real shoulder's and 0.04 A of the elbow's.

**Not validated:** the shoulder above 33°, any pose with the elbow open, link masses (still CAD estimates), and whole-arm dynamics. That covers most of the reaching workspace, so the controller comparison is a result about this model.

### What the measurements changed

The first version of the model used CAD and catalogue values throughout. After fitting to the real logs, every policy was retrained and everything rescored under the same test conditions. The first model's most striking number did not survive: PPO reaching twice as many targets as the baseline on the heavier arm (33 % against 16 %) came from a model whose shoulder was too heavy for its motors. With the measured holding current it is 80 to 82 % against 77 %. The earlier results and policies are kept in `results/v1_cad_estimates/` and `models/v1_cad_estimates/`, and the full before/after table is `results/before_after.md`.

## The model

- **Geometry** from the arm's CAD assembly: shoulder axis, 200 mm upper arm, 180 mm forearm, wrist and fork. Joint limits are the firmware's soft limits.
- **Mass and inertia** per link from the CAD volume of each printed part at the real slicer settings, plus datasheet masses for motors, servos, bearings and boards.
- **Shoulder balance spring** between its two CAD anchor points, with the catalogue rate and initial tension. One extra term (130 N/m along the same line) is fitted so the holding current matches the measurement. It is outside the spring's tolerance, so it sits on its own line in the parameters file, marked unexplained: the logs cannot yet separate a lighter arm from a spring with more leverage.
- **Brushless joints** (shoulder, elbow): the ODrive's nested position, velocity and current loops with the gains on the real boards, the 8 A current limit (0.90 N·m at the joint), rotor inertia reflected through the 4.91:1 gearbox, load-dependent gearbox friction fitted per joint, and backlash as a free-play joint between motor and link.
- **Servo joints** (yaw, wrist, tool): a spring-damper toward the setpoint with a torque cap.
- **Firmware layer:** setpoints clamped to the soft limits and slewed at 10°/s (drives) or 20°/s (servos) at 100 Hz. The controller above runs at 20 Hz, the rate the real ESP32 reports feedback.

Every number lives in `params/arm_params.yaml` with a status and a source. Of 103 values, 19 are measured on the hardware, 15 are datasheet values, 22 come from the CAD or firmware, and 47 are estimates. `armsim/build_model.py` generates the MJCF from that file.

## Controllers and evaluation

**IK + PD.** Closed-form IK (yaw to face the target, law of cosines for shoulder and elbow, wrist keeps the fork level), solved once per target. The drive loops do the rest.

**PPO** (Stable-Baselines3, two hidden layers of 128 units, 1.5 million steps per policy, three seeds per configuration).
- Observation, 19 values: commanded setpoints, shoulder and elbow encoder angles, target position, and the tip position and fork tilt computed from the encoders. It never sees the true tip.
- Action, 4 values: joint velocity as a fraction of each joint's firmware speed cap.
- Reward: negative true tip-to-target distance, a bonus inside about 2 cm, and costs on fork tilt and speed.
- Domain randomisation, where used: link mass 0.75× to 1.05× and joint friction 0.5× to 1.5× per episode.

**Protocol.** `armsim/tasks.py` fixes the rules: 200 start-and-target pairs from a seed training never uses, the success rule above, final error averaged over the last half second, and six changed-physics arms outside the randomisation range.

PPO has one advantage the baseline does not: its training reward uses the true tip position, which the real arm cannot measure. The sag-offset baseline is there to show how much of the result that accounts for.

## Limitations

- Rigid links: no flex in the printed parts, tower or gear teeth.
- Friction does not depend on speed, and there is no extra stiction from rest.
- No cable drag, encoder noise, communication delay or motor heating.
- The hobby servos' deadband, speed curve and gear play are guesses.
- Gearbox backlash was measured with the link held by hand, so it is approximate; the 6.5 mm baseline error scales with it.
- Three seeds show the results repeat; they are not enough for statistics.

## Run it

From this folder, with the repo's environment (`requirements-lock.txt` at the repo root):

```
python -m armsim.build_model      # rebuild the model after changing a parameter
python sysid_bench.py             # fit friction and inertia to the bench logs
python fit_arm_logs.py            # fit friction, backlash, fork mass and spring to the built-arm logs
python check_holding_current.py   # replay the real sweeps in the simulation
python run_baseline.py --view     # IK + PD on held-out reaches
python run_ppo.py --view          # PPO on the same reaches
python train_ppo.py --dr          # train a policy with domain randomisation
python evaluate.py                # the full comparison
python plot_results.py            # the figures
```

The fitting scripts read the hardware logs, which are not part of this repository; their outputs are in `results/`.

## Layout

| Path | Contents |
| --- | --- |
| `params/` | `arm_params.yaml`, the single source of every model value, and the per-part CAD data |
| `armsim/` | Model builder, drive loops, firmware layer, kinematics, task definition, Gymnasium environment |
| `models/` | Six trained policies: `ppo_nominal_s0..2` and `ppo_dr_s0..2` |
| `results/` | `summary.md`, `results.json`, `episodes.csv` (every reach), the fit outputs and training curves |
| `figs/` | Renders, the side-by-side video, and the plots above |

## Next

1. Repeat the shoulder sweep with the spring unhooked, to separate link mass from spring leverage.
2. Weigh each link assembly and replace the CAD mass estimates.
3. Extend the holding-current sweep above 33° and to open-elbow poses.
4. Measure the real tip sag and add the fixed offset to the arm's IK, the simplest result here to test on hardware.
