"""Re-run of the n_tr=20 hardware point at 50 shots/pair (was 128), same seeds,
data generation, circuits, allocator and evaluation as online_aqka_gp_hardware_fixed.py.
Additionally stores per-pair shots and counts for every submission."""
import os, sys, time, json
import numpy as np
import online_aqka_gp_hardware_fixed as M
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2, Session
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

LOG = []
_orig = M.submit_pubs
def _logged(sampler, circs_t, adds, label=""):
    c = _orig(sampler, circs_t, adds, label=label)
    LOG.append(dict(label=label, shots=np.asarray(adds).astype(int).tolist(),
                    counts=np.asarray(c).astype(float).tolist()))
    return c
M.submit_pubs = _logged

def main():
    token = os.environ.get("QISKIT_IBM_TOKEN") or sys.exit("set QISKIT_IBM_TOKEN")
    backend_name = os.environ.get("AQKA_BACKEND", "ibm_kawasaki")
    svc = QiskitRuntimeService(channel="ibm_quantum_platform", token=token,
                               instance=os.environ.get("AQKA_INSTANCE", "<INSTANCE>"))
    backend = svc.backend(backend_name)
    print(f"{backend_name} queue={backend.status().pending_jobs}", flush=True)
    n_train = n_test = 20; n_anchors = 5
    n_pairs = n_train * (n_train + 1) // 2
    mult = 50; B_total = mult * n_pairs
    seeds = [500, 501, 502]; warm_frac, floor_frac = 0.1, 0.5
    arms = [("uniform", None), ("aqka_alpha", M.gp_alpha_weights), ("aqka_marg", M.gp_marg_weights)]
    out = []; t0 = time.time()
    for seed in seeds:
        rng = np.random.default_rng(seed)
        X = rng.uniform(0, np.pi, size=(n_train + n_test, M.N_QUBITS))
        Xtr, Xte = X[:n_train], X[n_train:]
        Ktr, Kte = M.oracle_K(Xtr, Xtr), M.oracle_K(Xte, Xtr)
        anchor_idx = rng.choice(n_train, size=n_anchors, replace=False)
        c_pl = np.zeros(n_train); c_pl[anchor_idx] = rng.standard_normal(n_anchors)
        ytr = Ktr @ c_pl + M.SIGMA_N * rng.standard_normal(n_train)
        yte = Kte @ c_pl + M.SIGMA_N * rng.standard_normal(n_test)
        pairs = [(i, j) for i in range(n_train) for j in range(i, n_train)]
        pm = generate_preset_pass_manager(optimization_level=1, backend=backend)
        circs_t = pm.run([M.build_meas_circ(Xtr[i], Xtr[j]) for (i, j) in pairs])
        with Session(backend=backend) as session:
            sampler = SamplerV2(mode=session)
            for arm, fn in arms:
                LOG.clear()
                K, used = M.run_arm_fixed(arm, sampler, circs_t, pairs, n_train, ytr,
                                          B_total, warm_frac, floor_frac, fn)
                rmse, nll = M.gp_evaluate(K, Ktr, Kte, ytr, yte)
                print(f"seed {seed} {arm:11s} shots={used} RMSE={rmse:.3f} NLL={nll:.3f} ({time.time()-t0:.0f}s)", flush=True)
                out.append(dict(seed=seed, mult=mult, B=B_total, arm=arm, backend=backend_name,
                                used=used, rmse=rmse, nll=nll, submissions=list(LOG),
                                K_hat=np.asarray(K).tolist(), K_train_oracle=Ktr.tolist(),
                                K_test_oracle=Kte.tolist(), ytr=ytr.tolist(), yte=yte.tolist(),
                                pairs=pairs))
                with open("gp_hw_n20_mult50_partial.json", "w") as f:
                    json.dump(out, f)
    with open("gp_hw_n20_mult50_final.json", "w") as f:
        json.dump(out, f)
    print(f"done {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
