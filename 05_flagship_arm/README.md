# Feeding arm in simulation: IK + PD against PPO

A MuJoCo model of the 5-joint feeding arm, a classical controller (inverse kinematics + PD) and a learned one (PPO) doing the same reaching task under the same motor limits, and a comparison of the two on targets and arm physics neither was tuned on.

This is simulation only. Nothing here has been run on the real arm, and nothing here claims the learned policy would work on it. The task is reaching: put the fork tip on a point in space with the fork level. No food, no face, no feeding.

**The result in four lines** (200 held-out reaches, simulation):

- On the nominal arm the IK + PD baseline reaches all 200 targets and stops a median 6.3 mm from each. PPO reaches 98 % of them and stops a median 1.2 to 1.4 mm away. Both take about 3.5 s; the firmware's speed cap sets the pace for both.
- PPO's extra accuracy is one thing: it learned to correct for the gearbox backlash that the motor encoders cannot see. Giving the baseline that correction as one fixed number gets it to 0.9 mm with all 200 reached, which is better than PPO.
- When the arm is made heavier than the motors can hold, PPO reaches about twice as many targets as the baseline (33 % against 16 %), because it reacts to where the tip ended up and the baseline does not.
- When friction is made lower, PPO makes the arm wobble on most reaches, and on a light, low-friction arm it reaches fewer targets than the baseline (58 % or 86 %, against 100 %).

So neither controller wins outright, and the honest summary is: PPO is more accurate than the untuned baseline, not more accurate than a baseline with one calibration, better when the motors run out of torque, worse when the arm is underdamped.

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
| `sysid_bench.py`, `plot_step_overlay.py` | Fit friction and rotor inertia to the real bench logs, and plot sim against a real step. |
| `check_holding_current.py` | Model against the two holding currents measured on the real arm. |
| `run_baseline.py`, `run_ppo.py` | Run either controller on held-out reaches (add `--view` to watch). |
| `train_ppo.py` | Train a PPO policy. |
| `evaluate.py`, `plot_results.py` | The comparison and its plots. |
| `make_render.py`, `make_video.py` | The pictures and the side-by-side video. |
| `models/` | The six trained policies: `ppo_nominal_s0..2` and `ppo_dr_s0..2` (dr = domain randomisation, s = seed). Each was trained with the default settings of `train_ppo.py`. |
| `results/` | All numbers: `results.json` (summary), `episodes.csv` (every reach), `bench_fit.json`, `holding_current.json`, `training/` (learning curves). |
| `figs/` | Figures, listed at the bottom. |

Each step is one command, run from this folder with the repo's Python environment:

```
python -m armsim.build_model      rebuild the model after changing a parameter
python sysid_bench.py             fit friction and inertia to the bench logs
python run_baseline.py            IK + PD on 10 held-out reaches
python run_ppo.py                 PPO on the same 10 reaches
python train_ppo.py --dr          train a policy (about half an hour alone on this laptop)
python evaluate.py                the full comparison (about 15 minutes)
python plot_results.py            the plots
```

## The model: what it includes

**Geometry from the CAD.** Link lengths and joint axes are read straight from `full_arm_v19_assembly.step`: shoulder axis 179.1 mm above the CAD datum, upper arm 200 mm, forearm 180 mm. The picture you see is the real CAD shapes.

**Five joints, as on the arm.** Yaw (servo), shoulder and elbow (brushless motors through the 4.91:1 printed planetary gearboxes), wrist (servo), tool roll (small servo). Joint limits are the firmware's soft limits.

**Mass of every part.** Printed parts: CAD volume, then the real slicer settings (walls, top and bottom layers, infill percentage) to work out how much plastic is actually in the part, at PETG density. Bought parts (motors, servos, bearings, drive boards): datasheet or weighed values. The model adds them up per link, including where each part sits, so the centre of mass and the rotational inertia come out of the same list. Totals: tower 729 g, upper arm with the whole elbow actuator on its end 692 g, forearm 252 g, wrist 25 g, fork and adapter 44 g. About 1.0 kg hangs off the shoulder.

**The shoulder spring.** A spring element between the same two anchor points as the real one (44 mm behind the shoulder axis on the arm, 128 mm below it on the tower), with the McMaster datasheet rate, free length and initial tension.

**The motors as they really behave.** The shoulder and elbow are not ideal torque sources. Each has:
- the ODrive's three nested loops (position, velocity, current) with the gains typed into the real boards;
- the 8 A current limit, which is 0.90 N·m at the joint;
- the rotor's inertia, counted 4.91² times because it spins 4.91 times faster than the joint;
- gearbox friction, fitted to the real bench logs;
- 0.6° of backlash, modelled as a tiny free-play joint between the motor side and the link. The encoder sits on the motor side, so, as on the real arm, the controller cannot see where the link is inside that play.

**The firmware layer.** Setpoints are clamped to the soft limits and walked toward the target at 10°/s (drives) or 20°/s (servos), 100 times a second, exactly as `main.cpp` does. The controller on top runs at 20 Hz, the rate the real ESP32 reports feedback.

**The table**, 65 mm below the CAD datum (see the flags at the end).

## The model: what it leaves out

- **Cables.** The real arm drags a loom of wires. Not modelled.
- **Flex.** Printed PETG links, the tower and the gear teeth all bend a little. The model is rigid except for the backlash.
- **Stiction.** Real friction is higher from rest than when moving (the bench logs suggest about 40 % higher). The model uses one friction value.
- **Friction under load.** The friction value was measured on one actuator with nothing attached. Loaded gears have more.
- **Sensor imperfections and delay.** No encoder noise, no communication delay between laptop, ESP32 and drives.
- **Servo internals.** The three hobby servos are a spring-and-damper pulling toward the setpoint with a torque cap. Their real deadband, speed curve and gear play are guesses.
- **The yaw servo is dead on the real arm.** The model assumes a working one.
- **Heat.** Holding near the current limit for long would overheat the real motor. The model has no thermal limit.
- **Anything about feeding.** No food, no contact with a person, no camera.

## Which numbers are estimates

The parameters file holds 94 numbers. 8 are measured on the hardware, 15 are datasheet values, 22 come from the CAD or firmware and have not been checked on the built arm, and **49 are estimates**. The estimates that matter most:

| Number | Value used | Why it matters |
| --- | --- | --- |
| Mass of every printed part | from CAD volume and slicer settings | Decides how hard the shoulder motor works. The model's actuator comes out near 0.58 kg with board and can, against the 335 g design figure. |
| Fork mass and length | 30 g, 280 mm wrist axle to tip | A long lever on the end of the arm. Neither has been measured. |
| Backlash | 0.6° per gearbox | Sets the baseline's position error almost by itself (see results). From printed test gears, not from the assembled actuator. |
| Gear efficiency | 100 % | The 8 A limit gives 0.90 N·m only if no torque is lost in the gears. |
| Sideways offset of the fork | 111 mm | Read from the CAD stack-up, not measured. |
| Height of the arm above the table | CAD datum 65 mm above the table | Estimated from the photo. |
| Servo stiffness, damping, friction | guesses | Decides how much the wrist droops and how the yaw settles. |

What is measured: the drive gains (they are the numbers typed into the boards), the drive board's mass, and three values fitted to the bench logs by `sysid_bench.py`: gearbox friction, the absence of speed-dependent friction, and the rotor's inertia.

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

## Results

All numbers are in `results/results.json`, with a readable version in `results/summary.md` and every single reach in `results/episodes.csv`. The plot is `figs/results_comparison.png`.

Each cell is success rate, then median final error, over 200 held-out reaches. Success means the tip ends within 10 mm of the target with the fork within 10° of level. PPO cells are the mean of three training seeds, with the lowest and highest seed in brackets.

| Arm tested | IK + PD | IK + PD + sag offset | PPO, nominal training | PPO, randomised training |
| --- | --- | --- | --- | --- |
| Nominal | 100 %, 6.3 mm | 100 %, 0.9 mm | 98 % (98–99), 1.4 mm | 98 % (98–98), 1.2 mm |
| Mass −40 % | 100 %, 5.8 mm | 100 %, 0.6 mm | 98 % (98–98), 1.4 mm | 98 % (98–98), 1.4 mm |
| Mass +15 % | 16 %, 188 mm | 16 %, 188 mm | 32 % (25–38), 21 mm | 33 % (32–34), 21 mm |
| Friction ×0.25 | 100 %, 6.3 mm | 100 %, 0.9 mm | 98 % (98–99), 3.6 mm | 98 % (98–98), 3.0 mm |
| Friction ×2 | 94 %, 6.3 mm | 95 %, 0.9 mm | 96 % (94–97), 1.5 mm | 96 % (94–98), 1.3 mm |
| Mass −40 %, friction ×0.25 | 100 %, 5.8 mm | 100 %, 0.6 mm | 58 % (53–66), 6.6 mm | 86 % (83–88), 1.8 mm |
| Mass +15 %, friction ×2 | 15 %, 96 mm | 18 %, 91 mm | 45 % (40–49), 12 mm | 45 % (44–46), 13 mm |

Other numbers on the nominal arm: median time to reach 3.6 s for the baseline, 3.3 s for PPO trained on the nominal arm, 3.5 s for PPO trained with randomisation. Reaches within 5 mm: 0 % for the baseline, 98 % for PPO. Worst single reach: 6.8 mm for the baseline, 16 to 35 mm for PPO depending on the seed. Mean fork tilt at the end: 0.8° for the baseline, 0.6 to 1.4° for PPO.

### What the numbers say

**1. The baseline's 6 mm is backlash.** Each printed gearbox has 0.6° of play. Gravity pulls each link to the low side of that play, so the shoulder and the elbow each sit 0.3° lower than their encoders report, and at the end of a 0.66 m arm that is 5 to 6 mm. Removing the backlash from the model drops the baseline's error from 6.2 mm to 0.9 mm; the rest is the wrist servo drooping slightly under the fork. The baseline is perfectly consistent (every reach lands between 5.1 and 6.8 mm) because it is always the same mistake.

**2. PPO learned that correction.** The policy never sees the true tip, but during training it is scored on it. It learned to aim slightly high. That is the whole of its accuracy advantage, and it is a correction an engineer can make by hand: the "sag offset" column is the baseline asking each geared joint for 0.3° more. That one line gets 0.9 mm and never misses.

**3. PPO misses the same few targets every time.** On the nominal arm PPO fails 2 to 5 of the 200 reaches, and they are the same reaches across all six policies: targets at the edge of the workspace where the correct pose is within a few degrees of a joint limit (shoulder near 70°, or elbow near −100° with the wrist near 90°). There it stops 11 to 35 mm short with the fork tilted 7 to 22°. The baseline solves these exactly because the IK is exact everywhere it has an answer.

**4. Mass +15 % is a test of the motors, and PPO copes better.** In this model the shoulder already uses up to 88 % of its torque limit to hold the nominal arm. At +15 % mass the shoulder cannot hold 126 of the 200 targets in the level-fork pose at all. The baseline sends the joint angles and waits; the shoulder stalls below its target and nothing else compensates, so it succeeds on 31 targets, close to the 34 it can still lift into against friction. PPO succeeds on about 65. Looking at those reaches, the shoulder is stalled at its torque limit in both cases, but PPO sees from the encoder that the tip is low and makes up the height with the elbow and wrist, ending a few degrees off level but within tolerance. This is the real difference between the two: the baseline plans once and never looks again, PPO reacts every 50 ms.

**5. Low friction makes the arm wobble, and PPO makes it worse.** With friction at a quarter, the baseline settles into a steady 5 Hz wobble of up to 13 mm on 21 of 200 reaches (the average position is still on target, so they count as successes). PPO wobbles by more than 2 mm on about 195 of 200 reaches when trained on the nominal arm and about 155 when trained with randomisation, typically by 4 mm. On the light, low-friction arm the wobble grows enough that PPO trained on the nominal arm succeeds on only 58 % of reaches, against 100 % for the baseline. The cause is the arm's own loop, which relies on friction for damping; a policy that nudges the setpoint 20 times a second with no sense of speed keeps exciting it.

**6. Domain randomisation helped in one place.** On the nominal arm and on the heavier arms it made no measurable difference. On the low-friction arms it helped: 86 % against 58 % on the light, low-friction arm, and fewer wobbling reaches. That matches what it was trained on (friction down to 0.5×). It did not help with extra mass, which it could not train on, because the model arm has no torque to spare for it.

**7. Time to reach is the same.** About 3.5 s for both. Every joint is speed-capped at 10 or 20°/s by the firmware, so how long a reach takes is set by how far the slowest joint has to turn.

### What the numbers do not say

- They do not say anything about the real arm. Every number is from a model whose masses are estimates and whose weight balance disagrees with the one measurement available (next section).
- They do not say PPO is "better at control". Its accuracy edge disappears against a baseline with one calibration number, and that number (backlash) is itself an estimate in the model.
- The size of the backlash error, 6 mm, is a direct consequence of the 0.6° backlash estimate. If the real gearboxes have 0.3°, it is 3 mm.
- Three seeds is enough to see that the results are repeatable (the seeds agree closely), not enough for statistics.
- The mass conditions were chosen after scoring the baseline, when it became clear that the original +30 % test could not be held by the motors at all. No PPO policy had been scored at that point. The level-fork rule was added to PPO's reward at the same time, so that both controllers have the same task.

## Five questions a professor is likely to ask

**1. How do you know the simulation behaves like your arm?**
Partly. The bare actuator is checked against real logs: after fitting friction and rotor inertia to one logged step, the simulation matches two other logged steps to within 0.15 to 0.25° on a 7.3° step. The whole arm is not validated. The link masses come from CAD volume and slicer settings, not a scale, and the one whole-arm measurement I have disagrees with the model: the real shoulder holds at 20° with 2.8 A where the model needs 4.5 to 6.6 A. So I trust the model for how the drive loops and gearbox behave, and I do not trust it yet for how heavy the arm is. The parameters file marks 49 of its 94 numbers as estimates, and the next step is to replace the mass and spring estimates with measurements.

**2. Is the comparison fair? What does PPO get that the baseline does not?**
Both controllers send the same thing (four joint targets every 50 ms) into the same firmware speed cap, drive loops, current limit, friction and backlash, and both see only what the real arm could provide. They are scored on the same 200 start-and-target pairs, which come from a random seed that training never used, with the success rule fixed in one file. PPO gets one thing the baseline does not: during training its reward is computed from the true fork-tip position, which the real arm cannot measure. That is how it learned the backlash correction. To show how much of the result is just that, I added a baseline with the correction put in by hand. The baseline also has one thing PPO does not: an exact solution, which is why it never misses a corner of the workspace.

**3. Why does PPO beat IK + PD on accuracy, and is that a real advantage?**
It beats the uncalibrated baseline because it learned a systematic error the encoders cannot see: the links rest on the low side of the gearbox backlash. Removing backlash from the model takes the baseline from 6.2 mm to 0.9 mm, which confirms the cause. It is not an advantage over a competent classical setup: one offset of 0.3° per geared joint gets the baseline to 0.9 mm, better than PPO's 1.2 to 1.4 mm, with no failures. Where PPO has a real advantage is when something stops a joint reaching its target, such as the shoulder running out of torque. Then a controller that keeps looking at the error does better than one that planned once (33 % against 16 % on the heavier arm). A classical controller that fed back on tip position would likely do the same; I have not built that.

**4. What did domain randomisation buy you?**
Less than I expected, and only where the training range pointed. On the nominal arm, nothing. On low friction, a clear gain: 86 % against 58 % on the light, low-friction arm. On extra mass, nothing, and that is a limit of the arm, not of the method: the model's shoulder is at 88 % of its torque limit holding the nominal arm, so I could only randomise mass up to +5 % before the task became impossible. The test at +15 % is outside anything either policy trained on, and both PPO policies behave the same there.

**5. Would this policy work on the real arm?**
I do not claim that and I would not expect it yet. The policy's main learned skill is a correction for a backlash value I estimated; if the real backlash is different, the correction is wrong. The model leaves out cable drag, link flex, stiction and communication delay. The real arm's yaw servo is dead. And the result that worries me most for hardware is the wobble: the policy excites an underdamped loop in simulation as soon as friction is lower than it trained on. Before any hardware test I would measure the masses, spring and backlash, re-fit the model against a holding-current sweep, give the policy a short history of observations so it can sense speed, penalise oscillation in the reward, and widen the randomisation to cover the measured uncertainty. The sensible first hardware experiment is the simple one: measure the real sag and add the fixed offset to the existing IK.

## How close is the simulation to the real arm?

Two checks against real measurements. One is good, one is not.

**One actuator on the bench: good.** `figs/step_overlay.png` shows a real logged 7.3° step of the bare actuator against the simulation. With the first guesses for friction and inertia the simulation was off by 0.97° (rms) over the step. After fitting those two numbers to the logs it is off by 0.09°. On two other logged steps that the fit never saw, with different gains, it is off by 0.25° and 0.15°. The remaining gap is at the end of the slow step: the real actuator stops 0.8° short of the command and the simulation stops 0.6° short, because real friction is higher from rest than when moving and the model has only one friction value.

**The whole arm holding still: not good.** The real shoulder drew about 2.8 A to hold the arm at 20°, and hit the 8 A limit near 75°. The model (`check_holding_current.py`) says 4.5 to 6.6 A at 20° depending on the elbow angle, and only 3 to 5 A at 75°. So the model's arm is too heavy in the middle of the range, or its spring is too weak there, and something real that the model lacks is loading the motor at the top (the spring pulling past the balance point, a cable, or a part touching). This is the biggest known gap, and it comes from the estimated masses and the unmeasured spring. It matters for the results: in the model the shoulder works at up to 88 % of its torque limit just holding the nominal arm, so the model arm has almost nothing to spare. The real arm, at least at 20°, has more.

What this means for everything below: the control loops and the bare actuator are modelled well, the arm's weight balance is not yet, and the conclusions about which controller is better are conclusions about this model.

## Things found on the way that are worth knowing

1. **"Shoulder 179 mm above the table" is really above the CAD datum**, which is the top of the base stack. From the photo and the rest pose the shoulder axis is more like 245 mm above the desk. The firmware and the IK both use 179, so they agree with each other, but any target measured from the real table would be about 65 mm off in height.
2. **The fork is not in line with the base.** The links are stacked sideways, so the fork's centreline sits about 111 mm to the left of the yaw axis. `feeding_vision.py` solves the IK as if it were in line. With a working yaw joint the real arm would miss sideways by up to that much. The simulated baseline corrects for it.
3. **The actuator is probably heavier than the 335 g design figure.** Adding up the CAD volumes at the real slicer settings plus the bought parts gives about 0.46 kg bare and 0.58 kg with the electronics can and drive board. The design figure used a 26 g bearing (the 6810 is 52 g) and left out the planet bearings, pins and screws.
4. **The arm's own gains depend on friction for damping.** With the real gains and the arm's inertia, the shoulder loop on its own is very lightly damped; gearbox friction is what stops it ringing. On a low-friction version of the model arm the baseline settles into a steady 5 Hz wobble on about one reach in ten.
5. **The bearing retainer is not fitted on the real arm**, so it is left out of the masses.

## What to measure next

In order of how much each would improve the model:

1. **Weigh each link assembly** on a kitchen scale: tower with shoulder actuator, upper arm with elbow actuator, forearm with wrist servo, wrist link with small servo, fork with adapter. Five numbers, entered under `measured_link_mass`.
2. **Weigh one bare actuator and the fork** separately. Settles flag 3 and the 30 g fork guess.
3. **Holding current against shoulder angle.** Hold the shoulder at 5, 20, 35, 50, 65 and 75° with the elbow at a known angle, and note the current at each. Then the same with the spring unhooked, at angles where the motor can still hold. This separates "arm too heavy" from "spring wrong" and is the single most useful test.
4. **The spring:** free length, and the pull at two known stretches (hang two known weights). Then the two anchor positions on the built arm, with calipers.
5. **Backlash at the output of an assembled actuator:** hold the motor still, rock the link by hand against a dial gauge or a ruler at a known radius.
6. **Lengths with calipers or a ruler:** wrist axle to fork tip, shoulder axis to table, and the sideways distance from the yaw axis to the fork.
7. **Friction with the arm attached:** the same slow steady-speed move that gave the bench friction, repeated on the assembled shoulder going up and going down. Half the difference in current is friction.
8. **Torque test on one actuator:** a known weight on a known lever arm, raise the current limit until it lifts. Gives the real torque per amp, which is the gear efficiency.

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
| `results.json` | A copy of the summary numbers. |
