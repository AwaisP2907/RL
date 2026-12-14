# Chapter 5 — Flagship Arm

**Dates:** Dec 27–Jan 10

> The final project moves to its own repo, `feeding-arm-rl`.

## Objective

Train a PPO policy for my feeding arm in MuJoCo and compare it fairly against a classical IK+PD baseline.

## Gate

- PPO policy compared fairly against an IK+PD baseline.
- Robustness test on held-out mass/friction values.

## Plan

### Topics

- MJCF model of my feeding arm
- IK+PD baseline
- Custom Gymnasium environment
- PPO training
- Domain randomization comparison

### Resources

- [MuJoCo XML reference](https://mujoco.readthedocs.io/en/stable/XMLreference.html)
- [Lilian Weng — Domain Randomization for Sim2Real Transfer](https://lilianweng.github.io/posts/2019-05-05-domain-randomization/)

### Build

- MJCF of the feeding arm.
- IK+PD baseline controller.
- Custom Gymnasium env.
- PPO training, with and without domain randomization.

## Log

<!-- Copy this template for each session, newest at the bottom.

### YYYY-MM-DD
- **Did:**
- **Broke:**
- **Learned:**
- **Next:**
-->

### 2026-12-14 (first build)
- **Did:** Built the MuJoCo model of the 5-joint feeding arm from the CAD, with every number in one file (`params/arm_params.yaml`) marked measured, datasheet, design or estimate. Wrote the ODrive position/velocity loops and the firmware speed cap in Python so the simulated arm takes the same commands as the real one. Built the IK + PD baseline, a Gymnasium reaching environment, and trained PPO with and without domain randomisation (3 seeds each, 1.5 million steps). Fixed the test before scoring anything: 200 held-out reaches, success = tip within 10 mm with the fork within 10° of level, seven test arms with changed mass and friction. Fitted actuator friction and rotor inertia to real bench logs (step overlay: 0.97° rms off with first guesses, 0.09° after fitting, 0.15 to 0.25° on two logs the fit never saw).
- **Broke:** The first heavy-arm test (+30 % mass) could not be held by the model's motors at all, so the mass tests became −40 % and +15 %; this was decided after scoring the baseline and before scoring any PPO policy. PPO's reward at first had no level-fork term, so the two controllers were not doing the same task; added it. The model's shoulder needed 4.5 to 6.6 A to hold at 20° where the real arm had been seen holding with 2.8 A, so the arm's weight balance was known to be wrong.
- **Learned:** On the nominal arm the baseline reached 100 % of targets at 6.3 mm median error and PPO 98 % at 1.2 to 1.4 mm. PPO's whole accuracy edge was a correction for gearbox play that the encoders cannot see; one fixed offset on the baseline gave 0.9 mm and beat it. PPO made a low-friction arm wobble. Domain randomisation only helped where its training range pointed (low friction). All of this is in simulation.
- **Next:** Measure the real arm (friction with the arm attached, holding current against angle, gearbox play) and replace the estimates.

### 2026-12-14 (update with measurements from the real arm)
- **Did:** Took the four bench logs from the built arm (slow up/down sweeps of shoulder and elbow, and a hand-held gearbox play test) and refitted the model from the raw CSVs with `fit_arm_logs.py`. Friction is now per joint and grows with the load held: shoulder 0.75 to 0.98 A, elbow 0.27 to 0.46 A (bare actuator: 0.52 A). Gearbox play: shoulder 0.8°, elbow 0.45°, both rough because the link was held by hand. Looked up the spring (McMaster-Carr 9433K504: 2.37 lbf/in, 3.25 in long, 2 lb initial tension); the model already had those values. Fitted the fork's mass from the elbow curve (30 g guess → 17 g) and one extra spring term from the shoulder curve. `check_holding_current.py` now replays the real sweeps in the simulation: the shoulder's holding current went from 2.3 A off (rms) to 0.21 A off, worst 0.35 A at 30°; the elbow's from 0.29 A to 0.09 A. Reran the bench step overlay (unchanged). Retrained all six policies and rescored everything under the same test conditions; old results kept in `results/v1_cad_estimates/`.
- **Broke:** A joint fit of all masses at once gave nonsense (upper arm at half its CAD mass, forearm at 1.6×) because the unknowns trade off against each other; fitting the elbow curve first, then the shoulder, fixed it. The simulated friction first read 0.2 A low against the real sweep; the cause was sampling the motor current once per 50 ms instead of averaging it. The catalogue spring cannot explain the shoulder curve: the fit needs 31 % more pull than the catalogue rate, which is outside the spring's 10 % tolerance. It is in the parameters file as a separate, labelled "unexplained" term.
- **Learned:** Load-dependent friction is clear on the elbow (4 standard errors) and only suggested on the shoulder (1.8). The nominal result held: baseline 100 % at 6.5 mm, PPO 98 % at 1.2 to 1.5 mm, baseline with a fixed sag offset 0.6 mm. The first model's most striking number did not hold: on the +15 % arm PPO had reached 33 % of targets against the baseline's 16 %; with the measured holding current the motors can hold every target and it is 80 to 82 % against 77 %. Two new effects: on a 40 % lighter arm the spring lifts the shoulder to the other side of its play, so any fixed sag correction (typed in or learned) points the wrong way and lands about 7 mm off; and low friction now costs PPO reaches (76 to 90 % against 100 %), not just smoothness. The old policies, run unchanged on the new model, still scored 97.5 to 99 %. All of this is in simulation.
- **Next:** One shoulder sweep with the spring unhooked (separates "lighter arm" from "stronger spring"). Weigh the fork, an actuator and each link. Sweep the shoulder above 33° and with the elbow open. Check the elbow's zero (it read −89.5° at rest, not −95°). Repeat the play test with the link clamped.

## Open Questions

