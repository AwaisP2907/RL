"""
Do the policies trained BEFORE the Dec 14 measurements still work on the updated arm model?

    python check_old_policies.py

The six policies in models/v1_cad_estimates/ were trained on the first version of the
model (CAD mass estimates, 30 g fork guess, one friction value, 0.6 deg of play in both
gearboxes). This runs them, unchanged, on the same 200 held-out reaches on the model as
it is now. It is a small sim-to-sim test: a policy that only works on the exact model
it was trained on would fail here.

Writes results/old_policies_on_new_model.json.
"""
import glob
import json
import os
from multiprocessing import Pool

from armsim import tasks
from armsim.params import ROOT
from evaluate import MODELS, RESULTS, run_job, summarise

OLD = "v1_cad_estimates"


def main():
    names = sorted(OLD + "/" + os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(MODELS, OLD, "ppo_*.zip")))
    nominal = tasks.CONDITIONS[0]
    with Pool(min(len(names), max(1, (os.cpu_count() or 4) - 2))) as pool:
        done = pool.map(run_job, [(n, nominal) for n in names])
    from armsim.env import ReachEnv
    dt = ReachEnv().sim.ctrl_dt
    out = {"what": "Policies trained on the first model, scored on the updated model, nominal arm, 200 held-out reaches."}
    print(f"{'policy (trained on the old model)':40s} success   median error   still wobbling")
    for name, _, traces, tilts in done:
        s, _ = summarise(traces, tilts, dt)
        out[name] = s
        print(f"{name:40s} {s['success_rate'] * 100:5.1f} %   {s['final_error_mm']['median']:6.2f} mm   {s['still_wobbling']['reaches_over_2mm']:4d} of {tasks.N_TEST}")
    with open(os.path.join(RESULTS, "old_policies_on_new_model.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote results/old_policies_on_new_model.json")


if __name__ == "__main__":
    main()
