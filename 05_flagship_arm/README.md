# Feeding arm in simulation: IK + PD against PPO

A MuJoCo model of the 5-joint feeding arm, a classical controller (inverse kinematics + PD) and a learned one (PPO) doing the same reaching task under the same motor limits, and a comparison of the two on targets and arm physics neither was tuned on.

This is simulation only. Nothing here has been run on the real arm, and nothing here claims the learned policy would work on it. The task is reaching: put the fork tip on a point in space with the fork level. No food, no face, no feeding.

**The result in five lines** (200 held-out reaches, simulation, model updated with the Dec 14 measurements from the real arm):

- On the nominal arm the IK + PD baseline reaches all 200 targets and stops a median 6.5 mm from each. PPO reaches 98 % of them and stops a median 1.2 to 1.5 mm away. Both take about 3.5 s; the firmware's speed cap sets the pace for both.
- PPO's extra accuracy is one thing: it learned to correct for the gearbox play that the motor encoders cannot see. Giving the baseline that correction as two fixed numbers gets it to 0.6 mm with all 200 reached, which is better than PPO.
- That correction, learned or typed in, only suits the load it was made for. On an arm 40 % lighter the spring lifts the shoulder to the other side of its play on about half the targets, and both corrected controllers end about 7 mm off, worse than the plain baseline's 2.6 mm.
- On an arm 15 % heavier the baseline reaches 77 % of the targets and PPO 80 to 82 %. PPO reacts to where the tip ended up and the baseline does not, but the gain is a few targets.
- When friction is made lower, PPO makes the arm wobble on most reaches and misses 10 to 24 % of them. The baseline still reaches all 200.

So neither controller wins outright, and the honest summary is: PPO is more accurate than the untuned baseline, not more accurate than a baseline with one calibration, slightly better when the motors run out of torque, and worse when the arm is underdamped.

The first version of this model used CAD and catalogue estimates throughout. The measurements changed some of these results a lot; the section "Before and after the measurements on the real arm" shows which.

## What is in this folder

| File | What it is |
| --- | --- |
| `params/arm_params.yaml` | **Every number the simulation uses**, each marked `measured`, `datasheet`, `design` or `estimate`, with where it came from. Measured values drop in here and nowhere else. |
| `params/cad_parts.json`, `assets/*.stl` | Volume, centre of mass and shape of each printed part, read from the CAD by `tools/cad_extract.py`. |
| `armsim/build_model.py` | Turns the parameters file into the MuJoCo model `feeding_arm.xml`. |
| `armsim/drive.py` | The ODrive's control loops, in Python. |
| `armsim/sim.py` | The arm plus the firmware layer (speed cap, soft limits). |
| `armsim/kinematics.py` | Forward and inverse kinematics. |
| `armsim/tasks.py` | The task: targets, test set, what counts as success, the changed-physics conditions. |
| `armsim/env.py` | The Gymnasium environment and the two controllers. |
| `sysid_bench.py`, `plot_step_overlay.py` | Fit friction and rotor inertia of the bare actuator to the real bench logs, and plot sim against a real step. |
| `fit_arm_logs.py` | Fit the built arm's friction, gearbox play, fork mass and spring pull to the Dec 14 logs taken on the real arm. |
| `check_holding_current.py` | Repeats the two real slow sweeps inside the simulation and compares motor current, angle by angle. |
| `run_baseline.py`, `run_ppo.py` | Run either controller on held-out reaches (add `--view` to watch). |
| `train_ppo.py` | Train a PPO policy. |
| `evaluate.py`, `plot_results.py` | The comparison and its plots. |
| `check_old_policies.py`, `make_before_after.py` | The policies trained before the Dec 14 measurements, scored on the updated model; and the before/after table. |
| `make_render.py`, `make_video.py` | The pictures and the side-by-side video. |
| `models/` | The six trained policies: `ppo_nominal_s0..2` and `ppo_dr_s0..2` (dr = domain randomisation, s = seed). Each was trained with the default settings of `train_ppo.py` on the model as it is now. `models/v1_cad_estimates/` holds the six trained on the first version of the model. |
| `results/` | All numbers: `results.json` (summary), `episodes.csv` (every reach), `bench_fit.json`, `arm_fit.json`, `holding_current.json`, `before_after.md`, `training/` (learning curves). `results/v1_cad_estimates/` holds the results from before the Dec 14 measurements. |
| `figs/` | Figures, listed at the bottom. |

Each step is one command, run from this folder with the repo's Python environment:

```
python -m armsim.build_model      rebuild the model after changing a parameter
python sysid_bench.py             fit friction and inertia to the bench logs (bare actuator)
python fit_arm_logs.py            fit friction, play, fork mass and spring to the logs from the built arm
python check_holding_current.py   replay the real sweeps in the simulation and compare currents
python run_baseline.py            IK + PD on 10 held-out reaches
python run_ppo.py                 PPO on the same 10 reaches
python train_ppo.py --dr          train a policy (about half an hour alone on this laptop)
python evaluate.py                the full comparison (about 15 minutes)
python plot_results.py            the plots
```

## The model: what it includes

**Geometry from the CAD.** Link lengths and joint axes are read straight from `full_arm_v19_assembly.step`: shoulder axis 179.1 mm above the CAD datum, upper arm 200 mm, forearm 180 mm. The picture you see is the real CAD shapes.

**Five joints, as on the arm.** Yaw (servo), shoulder and elbow (brushless motors through the 4.91:1 printed planetary gearboxes), wrist (servo), tool roll (small servo). Joint limits are the firmware's soft limits.

**Mass of every part.** Printed parts: CAD volume, then the real slicer settings (walls, top and bottom layers, infill percentage) to work out how much plastic is actually in the part, at PETG density. Bought parts (motors, servos, bearings, drive boards): datasheet or weighed values. The model adds them up per link, including where each part sits, so the centre of mass and the rotational inertia come out of the same list. Totals: tower 729 g, upper arm with the whole elbow actuator on its end 692 g, forearm 252 g, wrist 25 g, fork and adapter 31 g. About 1.0 kg hangs off the shoulder. The fork's mass (17 g) is no longer a guess: it is fitted to the current the real elbow needs to hold the forearm.

**The shoulder spring.** A spring element between the same two anchor points as the real one (44 mm behind the shoulder axis on the arm, 128 mm below it on the tower, both from the CAD), with the McMaster-Carr 9433K504 catalogue values: rate 2.37 lbf/in (415 N/m, ±10 %), length 3.25 in, 2 lb of initial tension. On top of that the model carries one extra, clearly labelled term: 130 N/m more pull along the same line. The real shoulder needs less current than the catalogue spring and the CAD masses can explain, and this is the single number that makes the model's holding current match the measured curve (see "How close is the simulation to the real arm?").

**The motors as they really behave.** The shoulder and elbow are not ideal torque sources. Each has:
- the ODrive's three nested loops (position, velocity, current) with the gains typed into the real boards;
- the 8 A current limit, which is 0.90 N·m at the joint;
- the rotor's inertia, counted 4.91² times because it spins 4.91 times faster than the joint;
- gearbox friction measured on the built arm, separately for each joint, and growing with the load the joint is holding: 0.75 to 0.98 A worth at the shoulder, 0.27 to 0.46 A worth at the elbow (the bare actuator on the bench needed 0.52 A);
- gearbox play (backlash) measured on the built arm: 0.8° at the shoulder and 0.45° at the elbow, modelled as a tiny free-play joint between the motor side and the link. The encoder sits on the motor side, so, as on the real arm, the controller cannot see where the link is inside that play.

**The firmware layer.** Setpoints are clamped to the soft limits and walked toward the target at 10°/s (drives) or 20°/s (servos), 100 times a second, exactly as `main.cpp` does. The controller on top runs at 20 Hz, the rate the real ESP32 reports feedback.

**The table**, 65 mm below the CAD datum (see the flags at the end).

## The model: what it leaves out

- **Cables.** The real arm drags a loom of wires. Not modelled.
- **Flex.** Printed PETG links, the tower and the gear teeth all bend a little. The model is rigid except for the backlash.
- **Stiction.** Real friction is higher from rest than when moving (the bench logs suggest about 40 % higher), and on the built arm it came out higher at 3°/s than at 8°/s. The model's friction does not depend on speed.
- **Friction outside the measured loads.** Friction was measured while the shoulder held 1.2 to 4.1 A and the elbow 0.6 to 1.7 A. Outside those loads the model holds friction at the nearest measured value.
- **Sensor imperfections and delay.** No encoder noise, no communication delay between laptop, ESP32 and drives.
- **Servo internals.** The three hobby servos are a spring-and-damper pulling toward the setpoint with a torque cap. Their real deadband, speed curve and gear play are guesses.
- **The yaw servo is dead on the real arm.** The model assumes a working one.
- **Heat.** Holding near the current limit for long would overheat the real motor. The model has no thermal limit.
- **Anything about feeding.** No food, no contact with a person, no camera.

## Which numbers are estimates

The parameters file holds 103 numbers. 19 are measured on the hardware, 15 are datasheet values, 22 come from the CAD or firmware and have not been checked on the built arm, and **47 are estimates**. The estimates that matter most:

| Number | Value used | Why it matters |
| --- | --- | --- |
| Mass of every printed part | from CAD volume and slicer settings | Decides how hard the shoulder motor works. Nothing has been weighed. The holding-current fit could not tell "the arm is lighter than estimated" from "the spring pulls harder than its catalogue rate" (see below). |
| Fork length | 280 mm wrist axle to tip | A long lever on the end of the arm. From a photo. |
| Gear efficiency | 100 % | The 8 A limit gives 0.90 N·m only if no torque is lost in the gears. |
| Sideways offset of the fork | 111 mm | Read from the CAD stack-up, not measured. |
| Height of the arm above the table | CAD datum 65 mm above the table | Estimated from the photo. |
| Servo stiffness, damping, friction | guesses | Decides how much the wrist droops and how the yaw settles. |

What is measured: the drive gains (they are the numbers typed into the boards) and the drive board's mass; three values fitted to the bare-actuator bench logs by `sysid_bench.py` (friction, the absence of speed-dependent friction, rotor inertia); and, from the Dec 14 logs on the built arm, fitted by `fit_arm_logs.py`: friction of each joint and how it grows with load, the play in each gearbox, the fork's mass, and the extra spring pull.

Two of the "measured" values deserve their caveats repeated here. The gearbox play was measured with the link held by hand, so it is rough and probably slightly high. The extra spring pull is a fitted number that makes the curve match; it is not a measurement of the spring.

## How each piece works

**The parameters file.** One YAML file, `params/arm_params.yaml`. Every entry has a value, a unit, a status and a source. To put in a measured value you change the value, set the status to `measured`, and rebuild the model with one command. If you weigh a whole link instead of its parts, there is a place for that too (`measured_link_mass`), and the parts are scaled to match.

**The MuJoCo model.** MuJoCo is a physics simulator: you describe rigid bodies, the joints between them and the forces on them, and it works out the motion in small time steps (0.5 ms here). The description is an XML file. `armsim/build_model.py` writes that file from the parameters, so the model can never drift away from the parameters file. For each link it adds up the parts into one mass, one centre of mass and one inertia.

**The drive loop, and why the baseline is called "PD".** The ODrive runs a position loop that turns position error into a speed demand, and a velocity loop that turns speed error into torque. Written out, that is torque = (position gain × velocity gain) × position error − velocity gain × speed. A term proportional to error plus a term that resists speed is a PD controller. With the real gains that is 40 N·m of push per radian of error and 0.23 N·m of braking per rad/s at the shoulder. The real drive also has a small integrator that slowly adds torque while any error remains, which is what holds the arm up against gravity without sagging. `armsim/drive.py` is those loops in about 40 lines, in the drive's own units so the gains are the same numbers as on the boards.

**The firmware layer.** `armsim/sim.py` copies what the ESP32 does between a command and the drives: clamp to the soft limits, then move each setpoint toward its target no faster than the speed cap. This is why every move in the videos is slow and steady: the speed cap, not the motors, sets the pace.

**Inverse kinematics (the baseline's brain).** Forward kinematics answers "given the joint angles, where is the fork tip?" with trigonometry. Inverse kinematics is the reverse: "which joint angles put the tip here?" For this arm it has a closed-form answer: turn the yaw to face the target, then the shoulder, elbow and target make a triangle whose angles follow from the law of cosines, and the wrist takes whatever angle keeps the fork level. This is the same method as `feeding_vision.py` on the real arm, with one correction (flag 2 at the end). The baseline solves this once per target, sends the four angles, and waits.

**The environment.** Gymnasium is the standard wrapper that lets a learning algorithm talk to a simulation: it gets an *observation*, sends an *action*, and receives a *reward*. Here:
- *Observation* (19 numbers): the setpoints it has sent, the shoulder and elbow encoder angles, the target point, where the tip should be according to those angles, the difference between the two, and the fork tilt according to those angles. Only things the real arm could provide. It does not see the true tip position.
- *Action* (4 numbers between −1 and 1): how fast to move each joint, as a fraction of that joint's speed cap. So the policy can never ask for more speed than the firmware allows, and it goes through the same drives and current limits as the baseline.
- *Reward*, every 50 ms: negative distance from the true tip to the target, a bonus that switches on inside about 2 cm, a cost for tilting the fork, and a small cost for moving fast (so it learns to stop). The true tip position is used here, in training, to score the policy. That is fair for simulation, and it is also the one thing PPO gets that the baseline does not.

**PPO.** Proximal Policy Optimisation is trial and error with a neural network (here two layers of 128 units, about 20,000 adjustable numbers in the part that chooses actions). The network maps observation to action. During training, random wobble is added to its actions; reaches that scored better than expected make those actions more likely, worse ones less likely. "Proximal" means each update is kept small, so one unlucky batch cannot wreck what it has learned. Each policy here trained on 1.5 million steps, which is about 21 hours of simulated arm time. Results from PPO depend on the random starting point, so every configuration was trained three times from different seeds and all three are reported.

**Domain randomisation.** Train on many slightly different arms instead of one. Each training reach gets a link mass between 0.75× and 1.05× and a joint friction between 0.5× and 1.5× of the model's values. The idea is that a policy which works across the range has not memorised one exact arm, and the real arm should fall somewhere in the range. Two kinds of policy were trained, one with this and one without, to see what it buys.

**The comparison.** `armsim/tasks.py` fixes the rules before any policy is scored: 200 start-and-target pairs from a random seed that training never uses; success means the tip ends within 10 mm of the target with the fork within 10° of level; "final error" is the average over the last half second; "time to reach" is when the tip gets inside 10 mm and stays there. Then the same 200 reaches are repeated on six changed arms, with mass and friction values outside the range the randomised policy trained on.

**The bench fit.** The real actuator was logged on the bench doing steps and steady-speed moves. `sysid_bench.py` reads the current the motor drew at steady speed (that is friction) and finds the rotor inertia that makes a simulated step match one logged step. It then checks the result against two other logged steps it did not use.

**The fit to the built arm.** On Dec 14 each brushless joint of the real arm was driven slowly up and back down through the same angles while the motor current was logged. Going up, the motor pays for gravity and for friction; coming down, friction helps it. So at each angle, half the difference between the two currents is friction, and their average is the current needed just to hold the arm there against gravity and the spring. `fit_arm_logs.py` does that arithmetic from the raw logs and then fits three things. Friction: a straight line against the load the joint was holding. Gearbox play: from a second test where the link was held still by hand while the motor crept back and forth, the play is the width of the stretch where the motor pushes on nothing. Weight balance: the elbow's holding current does not involve the spring, so it is fitted first and sets the fork's mass; the shoulder's holding current is then matched by one more number, the extra spring pull. `check_holding_current.py` closes the loop: it runs the same slow sweeps inside the simulation, processes the simulated currents the same way, and prints them next to the real ones.

## Results

All numbers are in `results/results.json`, with a readable version in `results/summary.md` and every single reach in `results/episodes.csv`. The plot is `figs/results_comparison.png`.

Each cell is success rate, then median final error, over 200 held-out reaches. Success means the tip ends within 10 mm of the target with the fork within 10° of level. PPO cells are the mean of three training seeds, with the lowest and highest seed in brackets.

| Arm tested | IK + PD | IK + PD + sag offset | PPO, nominal training | PPO, randomised training |
| --- | --- | --- | --- | --- |
| Nominal | 100 %, 6.5 mm | 100 %, 0.6 mm | 98 % (98–98), 1.2 mm | 98 % (98–98), 1.5 mm |
| Mass −40 % | 100 %, 2.6 mm | 100 %, 7.2 mm | 96 % (94–98), 7.5 mm | 94 % (86–98), 6.3 mm |
| Mass +15 % | 77 %, 6.7 mm | 77 %, 0.7 mm | 82 % (80–82), 1.6 mm | 80 % (77–82), 2.0 mm |
| Friction ×0.25 | 100 %, 6.5 mm | 100 %, 0.6 mm | 76 % (71–81), 5.8 mm | 90 % (86–94), 4.5 mm |
| Friction ×2 | 100 %, 6.5 mm | 100 %, 0.6 mm | 98 % (98–98), 1.2 mm | 98 % (98–98), 1.5 mm |
| Mass −40 %, friction ×0.25 | 100 %, 2.6 mm | 100 %, 7.2 mm | 79 % (74–84), 8.0 mm | 91 % (84–95), 6.6 mm |
| Mass +15 %, friction ×2 | 60 %, 7.0 mm | 60 %, 0.7 mm | 66 % (65–67), 2.1 mm | 65 % (63–66), 2.6 mm |

Other numbers on the nominal arm: median time to reach 3.6 s for the baseline, 3.4 s for PPO trained on the nominal arm, 3.6 s for PPO trained with randomisation. Reaches within 5 mm: 0 % for the baseline, 97 to 98 % for PPO. Worst single reach: 7.1 mm for the baseline, 22 to 30 mm for PPO depending on the seed. Mean fork tilt at the end: 0.7° for the baseline, 0.6 to 1.9° for PPO.

### What the numbers say

**1. The baseline's 6.5 mm is gearbox play.** The shoulder gearbox has about 0.8° of play and the elbow about 0.45°. On the nominal arm gravity pulls each link to the low side of its play, so the shoulder sits 0.4° and the elbow 0.23° lower than their encoders report, and at the end of a 0.66 m arm that is 5 to 7 mm. Removing the play from the model drops the baseline's error from 6.4 mm to 0.6 mm; the rest is the wrist servo drooping slightly under the fork. The baseline is perfectly consistent (every reach lands between 5.2 and 7.1 mm) because it is always the same mistake.

**2. PPO learned that correction.** The policy never sees the true tip, but during training it is scored on it. It learned to aim slightly high. That is the whole of its accuracy advantage, and it is a correction an engineer can make by hand: the "sag offset" column is the baseline asking the shoulder for 0.4° more and the elbow for 0.23° more. Those two numbers get 0.6 mm and never miss.

**3. PPO misses the same few targets every time.** On the nominal arm PPO fails 4 or 5 of the 200 reaches, and they are the same five reaches across all six policies: targets at the edge of the workspace where the correct pose is within a few degrees of a joint limit (shoulder near 70°, or elbow near −100° with the wrist near 90°). There it stops 11 to 30 mm short with the fork tilted 5 to 21°. The baseline solves these exactly because the IK is exact everywhere it has an answer.

**4. A fixed sag correction only suits one load.** This is new with the updated model. Make the arm 40 % lighter and the spring out-pulls it wherever the shoulder is below about 43°. On those targets (about 110 of the 200) the shoulder link now rests on the *upper* side of its play, 0.4° above the encoder instead of below. The plain baseline lands 2.6 mm off there, because the shoulder's and the elbow's errors now partly cancel. The baseline with the fixed offset pushes the wrong way and lands 7 to 9 mm off. PPO carries the same learned offset and does the same: 6 to 8 mm median, and 5 to 28 reaches per policy drift past 10 mm. Nobody fails the task by much, but the ranking on accuracy flips. A correction that depended on the load, for instance on the sign of the motor current, would fix both; neither controller has one.

**5. Mass +15 % is a test of the motors, and PPO copes slightly better.** In the updated model the shoulder uses up to 71 % of its torque limit to hold the nominal arm and 93 % at +15 % mass. It can hold every target, but on 50 of them it cannot push up into the pose against friction. The baseline sends the joint angles and waits; where the shoulder stalls below its target nothing else compensates, and it fails 46 reaches. PPO fails 35 to 46 depending on the policy. It rescues 6 to 16 of the baseline's failures by making up the height with the elbow and wrist, and loses 4 to 7 reaches of its own. The difference between a controller that plans once and one that reacts every 50 ms is real, but here it is worth a few targets, not the factor of two the first model showed (see the before/after table).

**6. Low friction makes the arm wobble, and PPO makes it worse.** With friction at a quarter, the baseline settles into a steady wobble of up to 18 mm on 19 of 200 reaches (the average position is still on target, so they count as successes). PPO wobbles by more than 2 mm on about 165 of 200 reaches when trained on the nominal arm and about 120 when trained with randomisation, typically by 5 to 8 mm, and on its worst reaches by several centimetres. That costs it reaches: 76 % success trained on the nominal arm and 90 % with randomisation, against 100 % for the baseline. The cause is the arm's own loop, which relies on friction for damping; a policy that nudges the setpoint 20 times a second with no sense of speed keeps exciting it.

**7. Extra friction no longer matters on its own.** At friction ×2 every controller scores the same as on the nominal arm, because the motors now have torque to spare. Combined with +15 % mass it bites: the baseline drops to 60 % and PPO to 65 or 66 %.

**8. Domain randomisation helped in one place and cost a little in another.** On the low-friction arms it helped: 90 % against 76 %, and 91 % against 79 % on the light, low-friction arm, with fewer wobbling reaches. That matches what it was trained on (friction down to 0.5×). On the nominal arm it cost a little accuracy (1.5 mm against 1.2 mm). On the heavier arms it made no measurable difference. One of its three seeds is clearly worse than the other two on the light arm (86 % against 98 %).

**9. Time to reach is the same.** About 3.5 s for both. Every joint is speed-capped at 10 or 20°/s by the firmware, so how long a reach takes is set by how far the slowest joint has to turn.

**10. The policies do not depend on the exact model.** The six policies trained on the first version of the model, run unchanged on the updated one, score 97.5 to 99 % with 1.1 to 1.9 mm median error on the nominal arm (`check_old_policies.py`), the same as the retrained ones. This is a simulation-to-simulation check only.

### What the numbers do not say

- They do not say anything about the real arm. Every number is from a model whose masses are still estimates and whose weight balance is fitted to the real arm only between 12 and 33° of shoulder angle with the elbow folded (see "How close is the simulation to the real arm?").
- They do not say PPO is "better at control". Its accuracy edge disappears against a baseline with one calibration, and the play that calibration corrects was measured by hand and is probably slightly high.
- The size of the play error, 6.5 mm, follows directly from the 0.8° and 0.45° of play. If the real gearboxes have less, it is proportionally smaller.
- The light-arm result (finding 4) depends on the spring being as strong as the fit says. In the first model, with the plain catalogue spring, the lightened arm still hung on the low side of its play.
- Three seeds is enough to see that the results are repeatable (the seeds mostly agree), not enough for statistics.
- The seven test arms, the 200 reaches, the success rule and the training ranges are exactly those of the first version, so the before/after comparison is like for like. The mass conditions were originally chosen when the first model's motors could not hold a +30 % arm at all; on the updated model +15 % is a milder test than it was.

## Before and after the measurements on the real arm

The first version of the model (kept in `results/v1_cad_estimates/` and `models/v1_cad_estimates/`) was built from CAD, catalogue values and guesses. On Dec 14 the real arm was logged and the model refitted. All six PPO policies were then retrained from scratch and everything rescored under the same test conditions. The full table is `results/before_after.md`.

What changed in the model:

| | Before | After (fitted to the Dec 14 logs) |
| --- | --- | --- |
| Shoulder friction, in motor current | 0.52 A (bare actuator) | 0.75 to 0.98 A, rising with load |
| Elbow friction | 0.52 A | 0.27 to 0.46 A, rising with load |
| Gearbox play, shoulder / elbow | 0.6° / 0.6° (guess) | 0.8° / 0.45° (hand-held measurement) |
| Fork mass | 30 g (guess) | 17 g (fitted) |
| Spring | catalogue: 415 N/m, 3.25 in, 2 lb | the same catalogue values, confirmed, plus 130 N/m of unexplained extra pull |
| Shoulder holding current, 12 to 33°: model's miss against the real arm (rms) | 2.3 A | 0.21 A |
| Elbow holding current: miss (rms) | 0.29 A | 0.09 A |
| Worst shoulder holding torque on the test targets | 88 % of the limit | 71 % |

What changed in the results (success rate, median final error):

| | IK + PD, before → after | PPO, before → after (mean of 3 seeds, nominal / randomised training) |
| --- | --- | --- |
| Nominal arm | 100 %, 6.3 mm → 100 %, 6.5 mm | 98 %, 1.4 / 1.2 mm → 98 %, 1.2 / 1.5 mm |
| Nominal arm, baseline with sag offset | 100 %, 0.9 mm → 100 %, 0.6 mm | |
| Mass −40 % | 100 %, 5.8 mm → 100 %, 2.6 mm | 98 %, 1.4 mm → 96 / 94 %, 7.5 / 6.3 mm |
| Mass +15 % | 16 % → 77 % | 32 / 33 % → 82 / 80 % |
| Friction ×0.25 | 100 % → 100 % | 98 / 98 % → 76 / 90 % |
| Friction ×2 | 94 % → 100 % | 96 / 96 % → 98 / 98 % |
| Mass −40 %, friction ×0.25 | 100 % → 100 % | 58 / 86 % → 79 / 91 % |
| Mass +15 %, friction ×2 | 15 % → 60 % | 45 / 45 % → 66 / 65 % |

What held up: the nominal result, the reason for it (gearbox play), the fact that one calibration beats PPO on accuracy, PPO's edge-of-workspace misses, and PPO's wobble on a low-friction arm.

What did not: the first model's most striking number, PPO reaching twice as many targets as the baseline on the heavier arm (33 % against 16 %), came from a model whose shoulder was too heavy for its motors. With the measured holding current the gap is 80 to 82 % against 77 %. And two things only show up in the updated model: the fixed sag correction backfiring on a light arm, and low friction now costing PPO reaches, not just smoothness.

## Five questions a professor is likely to ask

**1. How do you know the simulation behaves like your arm?**
In three places I have checked it against real logs, and outside those I do not know. The bare actuator: after fitting friction and rotor inertia to one logged step, the simulation matches two other logged steps to within 0.15 to 0.25° on a 7.3° step. The built arm holding still: I drove the real shoulder and elbow slowly up and down and logged the current. The first model was 2.3 A off at the shoulder. After fitting the fork's mass and one spring term, the simulation repeats that sweep to within 0.21 A (rms) at the shoulder and 0.09 A at the elbow, about the scatter of the data. Friction on each joint matches to within 0.1 A. What is not validated: the shoulder above 33° and any pose with the elbow open, which is most of the reaching workspace; the masses, which are still CAD estimates (the fit needed 31 % more spring pull than the catalogue gives, and I cannot yet say whether that is the spring's leverage or lighter parts); and anything dynamic on the whole arm. The parameters file marks 47 of its 103 numbers as estimates.

**2. Is the comparison fair? What does PPO get that the baseline does not?**
Both controllers send the same thing (four joint targets every 50 ms) into the same firmware speed cap, drive loops, current limit, friction and gearbox play, and both see only what the real arm could provide. They are scored on the same 200 start-and-target pairs, which come from a random seed that training never used, with the success rule fixed in one file. PPO gets one thing the baseline does not: during training its reward is computed from the true fork-tip position, which the real arm cannot measure. That is how it learned the correction for gearbox play. To show how much of the result is just that, I added a baseline with the correction put in by hand. The baseline also has one thing PPO does not: an exact solution, which is why it never misses a corner of the workspace. When the measurements changed the model I retrained every policy and rescored everything under the same conditions, and kept the old results next to the new ones.

**3. Why does PPO beat IK + PD on accuracy, and is that a real advantage?**
It beats the uncalibrated baseline because it learned a systematic error the encoders cannot see: the links rest on the low side of the gearbox play. Removing the play from the model takes the baseline from 6.4 mm to 0.6 mm, which confirms the cause. It is not an advantage over a competent classical setup: an offset of half the play on each geared joint gets the baseline to 0.6 mm, better than PPO's 1.2 to 1.5 mm, with no failures. And both corrections are tuned to one load: on a 40 % lighter arm the spring lifts the shoulder to the other side of its play and both land about 7 mm off, worse than the plain baseline. Where PPO has a small real advantage is when a joint cannot reach its target, such as the shoulder running out of torque. Then a controller that keeps looking at the error does a little better than one that planned once (80 to 82 % against 77 % on the heavier arm). In my first model that gap looked like a factor of two; it shrank once the model's holding current matched the real arm's. A classical controller that fed back on tip position would likely do the same; I have not built that.

**4. What did domain randomisation buy you?**
Robustness to low friction, and only that. On a quarter of the friction it took success from 76 % to 90 %, and on the light, low-friction arm from 79 % to 91 %, with fewer wobbling reaches. That matches the range it trained on (friction down to 0.5×, mass 0.75× to 1.05×). On the nominal arm it cost a little accuracy (1.5 mm against 1.2 mm), and on the heavier arms it made no difference. The mass range is left over from the first model, whose shoulder had no torque to spare above +5 %; the updated model has more room, and widening the range upward is an obvious next experiment that I have not run.

**5. Would this policy work on the real arm?**
I do not claim that and I would not expect it yet. The policy's main learned skill is a correction for gearbox play that I have so far measured only by hand; if the real play is different, or the load changes which side of the play the link rests on, the correction is wrong. The model leaves out cable drag, link flex, stiction and communication delay. The real arm's yaw servo is dead. And the result that worries me most for hardware is the wobble: the policy excites an underdamped loop in simulation as soon as friction is lower than it trained on, and the measured elbow friction turned out lower than my first estimate. Before any hardware test I would finish the measurements (spring-off sweep, weights, the shoulder above 33°), give the policy a short history of observations so it can sense speed, penalise oscillation in the reward, and widen the randomisation to cover the measured uncertainty. The sensible first hardware experiment is the simple one: measure the real sag and add the fixed offset to the existing IK.

## How close is the simulation to the real arm?

Three checks against real measurements. All three compare motor-side quantities (encoder angle, motor current). None of them is a test of a controller on the real arm.

**One actuator on the bench.** `figs/step_overlay.png` shows a real logged 7.3° step of the bare actuator against the simulation. With the first guesses for friction and inertia the simulation was off by 0.97° (rms) over the step. After fitting those two numbers to the logs it is off by 0.09°. On two other logged steps that the fit never saw, with different gains, it is off by 0.25° and 0.15°. The remaining gap is at the end of the slow step: the real actuator stops 0.8° short of the command and the simulation stops 0.6° short, because real friction is higher from rest than when moving and the model's is not. This check was rerun after the Dec 14 update and did not move.

**The built arm holding still.** This was the model's biggest known gap: the first version needed 4.2 to 5.7 A at the shoulder where the real arm needs 1.3 to 4.1 A. After the Dec 14 fit, replaying the real sweep inside the simulation (`check_holding_current.py`, `figs/holding_current_fit.png`) gives:

| Shoulder angle (elbow folded) | Real arm (A) | Sim before (A) | Sim now (A) | Miss now (A) |
| --- | --- | --- | --- | --- |
| 12° | 1.32 | 4.23 | 1.54 | +0.23 |
| 15° | 1.84 | 4.48 | 1.87 | +0.03 |
| 18° | 2.22 | 4.72 | 2.21 | −0.01 |
| 21° | 2.64 | 4.95 | 2.55 | −0.08 |
| 24° | 2.73 | 5.17 | 2.91 | +0.18 |
| 27° | 3.44 | 5.37 | 3.20 | −0.24 |
| 30° | 3.90 | 5.55 | 3.54 | −0.35 |
| 33° | 4.09 | 5.71 | 3.80 | −0.28 |

| Elbow angle as read (shoulder at 10°) | Real arm (A) | Sim before (A) | Sim now (A) | Miss now (A) |
| --- | --- | --- | --- | --- |
| −82° | 0.66 | 1.04 | 0.78 | +0.12 |
| −74° | 1.01 | 1.32 | 1.04 | +0.04 |
| −66° | 1.36 | 1.58 | 1.29 | −0.07 |
| −58° | 1.66 | 1.81 | 1.51 | −0.15 |
| −50° | 1.67 | 2.01 | 1.70 | +0.04 |

The shoulder's miss went from 2.3 A (rms) to 0.21 A, and the elbow's from 0.29 A to 0.09 A. For scale, the real points scatter by about 0.18 A (shoulder) and 0.10 A (elbow) around a smooth line, so the elbow is as close as this data allows and the shoulder is nearly so. Where it still misses: the real shoulder curve climbs more steeply than the model's. The model is 0.2 A high at 12° and 0.3 A low from 27° up, and the gap is still growing at 33°, the top of the sweep. Nothing has been measured above 33° or with the elbow anywhere but folded, and that is most of the range the reaching task uses.

How the fit was made, and what it cannot tell. The elbow curve involves no spring, and it is matched by changing one number: the fork's mass, from the 30 g guess to 17 g. The shoulder curve then needed one more change, and two different ones are possible:

- a lighter upper arm (0.77 × the CAD estimate) with the catalogue spring. This fixes the level but not the slope: 0.38 A rms, up to 0.8 A off.
- the CAD masses with a spring that pulls 31 % harder than its catalogue rate. This fixes the level and most of the slope: 0.24 A rms in the fit, 0.21 A in the replay.

The model uses the second, because it fits better, and records it honestly: the catalogue numbers are kept, and the extra 130 N/m sits on its own line marked as unexplained. A real spring is not 31 % off its catalogue rate (the tolerance is 10 %). More likely an anchor sits further from the shoulder axis than the CAD says, or the arm is lighter than estimated, or both. These logs cannot separate those. One sweep with the spring unhooked would.

Two assumptions sit under these numbers. The elbow read −89.5° at its rest pose that day, where the firmware expects −95°; the fit assumes the arm was in its usual fold and the reading was 5.5° high. If the reading was right instead, the fork comes out at 10 g, and the rest barely moves. And the two older notes (2.8 A at 20°, the 8 A limit near 75°) were taken before the shoulder encoder was re-aligned and without the elbow angle written down, so they are no longer used; the new sweep gives 2.5 A at 20°.

**The built arm moving slowly: friction.** From the same sweeps. The simulation's friction, measured the same way as the real one, is within 0.10 A (rms) at the shoulder and 0.04 A at the elbow.

| | Bare actuator (bench) | Shoulder on the arm | Elbow on the arm |
| --- | --- | --- | --- |
| Friction, in motor current | 0.52 A | 0.87 A average (0.75 at the lightest load to 0.98 at the heaviest) | 0.39 A average (0.27 to 0.46) |
| Does it grow with load? | not tested | suggested, not established: +0.08 A per amp held, 1.8 standard errors | yes: +0.18 A per amp held, 4.0 standard errors, same at both speeds |
| Does it grow with speed? | no | no (lower at 8°/s than at 3°/s) | no (lower at 8°/s than at 3°/s) |

The shoulder's load trend is clear in the 3°/s sweep and inside the noise in the 8°/s one. It is in the model anyway, at its best-estimate size, because the elbow shows the same effect clearly and the two gearboxes are the same design; over the measured range it changes the shoulder's friction by about ±13 %. In this test load and angle rise together, so the logs cannot say which of the two friction really follows.

**Gearbox play.** Shoulder about 0.8° (0.6 to 1.0 between passes), elbow about 0.45° (0.3 to 0.6). The link was held by hand, not clamped, so these are rough and probably slightly high. The first version of the model assumed 0.6° for both, which is the total play: the link sags by half of it, 0.3°, below what the encoder reports. The measured numbers compare with that 0.6°.

What this means for the results: the control loops, the bare actuator, the friction and the weight balance over the measured range now agree with real logs. The masses themselves are still estimates, the upper two thirds of the shoulder's range are unmeasured, and no controller has been run on the real arm. The conclusions about which controller is better are conclusions about this model.

## Things found on the way that are worth knowing

1. **"Shoulder 179 mm above the table" is really above the CAD datum**, which is the top of the base stack. From the photo and the rest pose the shoulder axis is more like 245 mm above the desk. The firmware and the IK both use 179, so they agree with each other, but any target measured from the real table would be about 65 mm off in height.
2. **The fork is not in line with the base.** The links are stacked sideways, so the fork's centreline sits about 111 mm to the left of the yaw axis. `feeding_vision.py` solves the IK as if it were in line. With a working yaw joint the real arm would miss sideways by up to that much. The simulated baseline corrects for it.
3. **The arm's weight and the spring do not add up yet.** Adding the CAD volumes at the real slicer settings to the bought parts gives an actuator of about 0.46 kg bare and 0.58 kg with the electronics can and drive board, against a 335 g design figure. With those masses and the catalogue spring, the model needed 2 to 3 A more than the real shoulder draws. Either the arm is lighter than this estimate or the spring has more leverage than the CAD says. A kitchen scale and one sweep with the spring off would settle it.
4. **The arm's own gains depend on friction for damping.** With the real gains and the arm's inertia, the shoulder and elbow loops on their own are very lightly damped; gearbox friction is what stops them ringing. The elbow's measured friction on the arm (0.27 to 0.46 A) is lower than the bare-actuator figure the first model used (0.52 A).
5. **The elbow's zero may have moved.** It read −89.5° at the rest pose on Dec 14, where the firmware expects −95°. If the encoder zero is off by 5.5°, every elbow angle the IK commands is off by that much, which at the fork tip is several centimetres.
6. **The bearing retainer is not fitted on the real arm**, so it is left out of the masses.

## What to measure next

Done on Dec 14: friction with the arm attached, the holding current from 12 to 33° with the elbow folded, and a first, hand-held measurement of the gearbox play. In order of how much each remaining item would improve the model:

1. **The shoulder sweep again with the spring unhooked**, at angles where the motor can still hold (same `friction.py` script). This is the one test that separates "the arm is lighter than estimated" from "the spring pulls harder than its catalogue rate", which the current fit cannot.
2. **Weigh things on a kitchen scale:** the fork, one bare actuator, and each link assembly (upper arm with elbow actuator, forearm with wrist servo, wrist link with small servo). They go in under `measured_link_mass`.
3. **Extend the shoulder sweep upward**, to 50° and 65° if the current allows, and repeat it with the elbow at about −45° instead of folded. Everything above 33° and every pose with the elbow open is currently the model's extrapolation, and that is where the reaching task spends most of its time.
4. **The two spring anchors on the built arm, with calipers:** distance from the shoulder axis to the post on the arm (CAD says 44 mm) and to the pin on the tower (128 mm). A few millimetres on the first of these changes the spring's effect a lot.
5. **The elbow's true angle at the rest pose**, with a phone inclinometer on the forearm, to settle whether the −89.5° reading or the −95° nominal is right.
6. **Gearbox play with the link clamped** to the bench instead of held by hand (same `backlash.py` script).
7. **Lengths with calipers or a ruler:** wrist axle to fork tip, shoulder axis to table, and the sideways distance from the yaw axis to the fork.
8. **Torque test on one actuator:** a known weight on a known lever arm, raise the current limit until it lifts. Gives the real torque per amp, which is the gear efficiency. Every current in this document is turned into torque with the datasheet value.

## Figures

All in `figs/`.

| File | What it shows |
| --- | --- |
| `render_rest.png` | The model on a plain background, same pose and side as the photo of the built arm (shoulder 5°, elbow −95°, stub only). |
| `render_reach.png` | The model reaching to a target, three-quarter view. |
| `reach_side_by_side.mp4`, `.gif` | Baseline (left) and PPO (right) reaching the same five targets from the same start, at 2× speed, with the live distance to target. |
| `results_comparison.png` | The main result: final error and success rate for all three controllers on all seven arms. |
| `error_vs_time.png` | Distance to target against time on the nominal arm. |
| `training_curves.png` | The six PPO training runs. |
| `step_overlay.png` | A real logged step response of the actuator against the simulation, before and after fitting. |
| `holding_current_fit.png` | Current needed to hold the real arm at each shoulder and elbow angle (points), against the simulation before and after the Dec 14 fit (lines). |
| `results.json` | A copy of the summary numbers. |
