# notes

Personal study notes, derivations, and references.
## 2026-11-21
- Did: env setup (venv, MuJoCo, PyTorch CPU, SB3, WSL2), repo pushed to GitHub. NumPy basics + numpy-100 #1–20, #22, 24, 25, 37, 44, 45, 47, 52. 3Blue1Brown NN Ch 1–4.
- Broke: np.random.random needs a tuple shape; argmax without () returns the function; v = arr[mask] is a copy, so edits didn't hit arr; impossible mask condition (arr<3)&(arr>8).
- Learned: normalize = (x-mean)/std vs unit-vector normalize; @ vs *; boolean masks write in place via arr[mask] *= -1; arctan2 for angles; broadcasting with [:,None]/[None,:] builds all-pairs grids (Cauchy matrix, pairwise distances) — no loops. NN = layered matmuls + nonlinearity; learning = gradient descent on cost; backprop = chain rule backwards through layers. PyTorch = NumPy + autograd + GPU.
- Project direction: feeding arm in MuJoCo — RL policy reaching a moving mouth target with a "don't spill" (ball-in-spoon/level spoon) task vs IK+PD baseline; stretch = scoop spheres from bowl; real arm + MediaPipe head tracking after Jan.
- Next: Karpathy micrograd session 1 (~2h, code along), then PyTorch Learn the Basics → train_mlp.py.

## 2026-11-22 → 11-27
- Did: Karpathy micrograd in full (micrograd.ipynb) — Value class + autograd, Neuron/Layer/MLP, training loop.
- Broke: forgot to zero grads between steps → gradients accumulated, updates went wrong.
- Learned: backward() uses += on .grad because a variable used twice (f = a + a) must sum both contributions — which is exactly why grads must be reset before each backward pass.

## 2026-11-27/28 — Week 1 gate DONE
- Did: PyTorch basics (toTorch.ipynb) → 01_numpy_pytorch/train_mlp.py. Noisy sin(x), 1000 pts, shuffled 80/20 train/val split, MLP 1→64→64→1 (Tanh), MSE + Adam lr 1e-3, 2000 full-batch epochs. Final: train 0.0093, val 0.0099. Plots in 01_numpy_pytorch/figs/.
- Broke: (1) shape (N,1) − (N,) silently broadcasts to (N,N) → keep x and y both (N,1). (2) validated with training preds vs y_val (wrong set + shape mismatch) → must run model(x_val). (3) val block was outside the loop. (4) hist += tuple flattens; use hist.append(tuple). (5) tried y.randperm — randperm is torch.randperm(n), returns indices; use one idx for both x and y.
- Learned:
  - Tensors: torch.rand is [0,1) → scale and shift for other ranges; unsqueeze(1) / reshape(-1,1) to make (N,1).
  - nn.Module: __init__ creates the layers (the weights), forward is the recipe; model(x) calls forward. nn.Linear(in, out) = one layer of `out` neurons; layer sizes must chain. 4353 params total. No activation on the last layer for regression (tanh would cap output at ±1).
  - Loop: zero_grad → backward (chain rule fills .grad = ∂loss/∂param for every weight) → step (optimizer moves weights). Epoch = one full pass over the training data.
  - Validation: eval() + no_grad (just measuring, so no gradient bookkeeping). Val ≈ train AND both low = generalizes. Train low/val high = overfitting. Both high = underfitting.
  - Noise floor: a perfect model's error is just the noise, so MSE ≈ mean(noise²) = 0.1² = 0.01. Verified: true sin on val ≈ 0.01. Can't beat the noise.
- Next (Week 2): rotation matrices + homogeneous transforms → transforms.py; 2-link arm FK/Jacobian/IK → two_link_arm.py; PID + MuJoCo PD controller, Kp/Kd sweep (gate). C++/Eigen port moved to January.

## 2026-11-28/29 — Week 2: rotations + homogeneous transforms
- Did: 02_robotics_math/transforms.py — rot_x/rot_y/rot_z, make_T(R, p), transform_point(T, point), invert_T(T) via [[Rᵀ, −Rᵀp],[0,1]]. Checks: rot_z(90)@rot_x(90) ≠ rot_x(90)@rot_z(90); point [1,0,0] in B → [1,3,0]; chained T_02 = T_01 @ T_12 → tip [1,4,0]; T @ invert_T(T) = I; invert_T(T_02) maps tip back to [0,0,0].
- Broke: missing ) in np.cos(theta, ...); np.array(row, row, row) needs one outer list; typed Python into PowerShell (run the file instead); `>>>` prompt didn't know np; T @ np.append(p,1)[:3] — [:3] binds before @, needs parentheses; rot_x first written as rot_z(−θ).
- Learned: a frame = a body's own axes. Columns of R_ab = B's x/y/z axes (arrows) written in A — 3 arrows × 3 numbers, orthonormal + right-handed (RᵀR = I, det = +1). R @ [a,b,c] = a·col0 + b·col1 + c·col2. R_ba = R_abᵀ. Composition: second rotation is about the already-moved axes, so order matters. T = pose of B in A (R = facing, p = origin); appending a 1 lets one matmul rotate + shift. Chaining Ts = FK. Sanity-check rotation signs with θ=0 and θ=90°.
- Next: two_link_arm.py — planar FK (geometric vs chained T, must match), plot arm + workspace; then Jacobian + IK. Watch Sodemann rotation matrices / 3B1B LA Ch 3–4 for 3D intuition.

## 2026-12-01/02 — Week 2: closed-form IK
- Did: ik_closed_form(x, y, L1, L2, elbow_up=True) in 02_robotics_math/two_link_arm.py — law of cosines for θ2, atan2 for θ1, reach check. Test FK(IK(1.2, 0.8)) ≈ target for both elbows: up θ1=59.80°, θ2=−65.08°; down θ1=7.58°, θ2=+65.08°. Both allclose True.
- Broke: np.arcos typo; sign-flip `if np.sin(theta2) < 0` never fired (arccos ∈ [0, π] → sin ≥ 0) and `*= 1` did nothing; elbow_up used but not in the signature (NameError).
- Learned: interior elbow angle = π − θ2 → cos θ2 = (x²+y²−L1²−L2²)/(2·L1·L2). |cos θ2| > 1 = outside the 0.3–1.7 ring → raise before arccos (else silent nan). θ1 = α − β: α = atan2(y, x) to the base→tip line; β = angle of the tip seen in link 1's frame = atan2(L2·sin θ2, L1 + L2·cos θ2). atan2 carries the sign, so the only real choice is which elbow (caller picks via default arg). Float noise (0.7999…) → compare with allclose.
- Next: ik_numerical (θ += J⁻¹(target − FK(θ))), verify vs closed form on ~5 targets, note which elbow it lands on. Wed: MuJoCo pendulum.

## 2026-12-02 — Week 2: numerical IK
- Did: ik_numerical(x, y, L1, L2, theta0, tol, max_iter, max_step) — Newton iteration θ += J⁻¹·e via np.linalg.solve, step clipped to 0.2 rad, angles wrapped to (−π, π]. Verified vs ik_closed_form(elbow_up=False) from θ0=(0, 0.5) on 5 targets: all match angles + tip. Iters 6/11/26/5/17.
- Broke: full Newton steps (no clip) → (0.5,1.0) and (−1.0,0.6) jumped to elbow-up, θ1 wrapped to 545.7°, (0.3,−0.9) never converged. Also: list − tuple TypeError (use np.array), fk_geometry name typo, mutating caller's theta0, checking error after the step.
- Learned: J is only the local linear model of FK → big steps overshoot and can hop to the other solution basin. "Sign of θ0's θ2 picks the elbow" only holds when starting near the answer (fine in a controller that re-solves from the current pose each step). Singular start (θ2=0) → solve fails. Step clipping trades a few more iterations for reliability. Always cap iterations and raise on non-convergence.
- Next: Wed plan — MuJoCo pendulum (MjModel/MjData, mj_step, qpos/qvel, plot). Thu PD. Gate Dec 5–6.

## 2026-12-02 (late) — Underactuated Ch 2 (simple pendulum) skim
- Did: read Ch 2 + Drake notebook (MeshCat torque slider).
- Learned: I·θ̈ + b·θ̇ + mgl·sin θ = u is a torque balance; mj_step integrates θ̈ = (u − bθ̇ − mgl sin θ)/I. Gravity torque max at horizontal (9.81 N·m for m=l=1), 0 at top/bottom. Fixed points: down = stable, up = unstable (needs feedback). With constant u=5 N·m: hold at 30.6° (stable) and 149.4° (unstable) — nudge test. Phase portrait (θ, θ̇) = state = RL observation: no damping → closed loop, damping → inward spiral, enough energy → spins over. Weak motor → pump energy over swings (swing-up = Pendulum-v1).
- Next: MuJoCo pendulum (MjModel/MjData, mj_step, qpos/qvel, angle vs time, damped vs undamped). Then PD. Gate Dec 5–6.
## 2026-12-04
- Did: 03_mujoco_control/pendulum.xml + pendulum_sim.py. simulate(damping) → (t, θ); undamped vs b=0.5 plot → figs/pendulum_damping.png.
- Broke: stored degrees inside sim + rad2deg in plot → peaks at 3440. Fix: keep radians internally, convert only for display. int(5/0.002)=2499 → use round().
- Learned: mj_step overwrites data.qpos/qvel in place; record into your own arrays. Model = fixed params, Data = changing state. Period ≈1.77 s vs 1.64 s small-angle (60° isn't small).
- Next: PD controller (Thu item), then Kp/Kd sweep gate.
## 2026-12-04 (cont.)
- Did: 03_mujoco_control/pd_control.py — pd_torque() + simulate_pd() (sense → compute → qfrc_applied → mj_step). figs/pd_basic.png.
- Broke: qrfc typo; kp/Kp name mismatch with test.
- Learned: qpos[0] = joint index, i = time index. Pure PD has steady-state error under gravity: holds where Kp·e = mgl·sinθ (90°→76.3°, 45°→36.6°, matches hand calc). Fixes: higher Kp, gravity feedforward, or I term. kp=20/kd=2 overshoots ~10°.
- Next: gate — Kp/Kd sweep grid → figs/.


## 2026-12-14
- Did: GATE — 03_mujoco_control/pd_sweep.py. overshoot(), settling_time(), 4×4 Kp×Kd sweep → figs/pd_sweep.png.
- Broke: settling_time returned index not time (fixed: t[idx]); test block was inside the function after return.
- Learned: final angle set only by Kp (sag: Kp=10→14.4°, Kp=100→1.9°); Kd only shapes the transient. ζ≥0.9 → ≤1% OS; ζ<0.5 rings. Best: Kp=100, Kd=10 (OS 0.5%, ts 0.24 s). Too much Kd = sluggish (ζ=2.7 → 2.6 s). Kd=0.5 runs unsettled at 5 s → metrics rough.
- Next: RL theory (return, policy, value/advantage, PPO) → PPO on Pendulum-v1.

## 2026-12-14 (cont.)
- Did: 04_rl_basics/train_ppo_pendulum.py (SB3 PPO, RL Zoo-style settings, 1 env, 200k steps, 3 seeds) + eval_ppo_pendulum.py (deterministic, 20 fixed starts). Running lr 3e-4 comparison.
- Result (lr 1e-3): all 3 seeds learn swing-up (−1250 → ~−300 by ~45k). Eval: seed0 −300±177, seed1 −271±130, seed2 −387±396 (fails 2/20 starts at −1494; others never fail). Returns cluster in ~−130 steps = number of pump swings needed.
- Broke: eval reset env inside the step loop → would reset every step + infinite loop (TimeLimit never reached).
- Learned: training instability visible in diagnostics — approx_kl 1.8–6.0 (healthy <0.05), clip_fraction ~0.45, std collapsed to 0.019; seeds 0/2 dip to ~−550 mid-training. Eval ≠ training score; per-episode returns explain the ± spread.
- Next: compare lr 3e-4; plot_curves.py → figs/ppo_pendulum_curves.png; push.
- lr 3e-4 vs 1e-3 (one change): slower early (−400 at ~75k vs ~40k) but no mid-training collapses. Eval: −180/−181/−251 vs −300/−271/−387. Seeds 0,1 solved (< −200); seed 2 fails 1/20 starts (−1500). Most starts now need 1 swing (~−135). Smaller lr = smaller updates = stable. figs/ppo_pendulum_curves.png.