"""Compare class-conditioned initial states and simple stochastic Type III inference."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "type3_followup"
sys.path.insert(0, str(OLD))
from frozen_dynamics import FrozenTypeIII
from reproduce import SCHEDULES, SEEDS, TAU, mode_assignment, name

DT = .02
KICK = .1
BUDGET = 60
VAL_N = 18
TEST_N = 96
LOCATIONS = ("input", "latent", "both")
SIGMAS = (.5, 1.5, 3.)
NOISE = [(style, loc, sigma) for style in ("fixed", "linear", "exp") for loc in LOCATIONS for sigma in SIGMAS]
OFF = ("off", "none", 0.)


def json_file(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def make_starts(net, n, rng):
    ids = np.repeat(np.arange(3), n)
    scale = np.tile(np.resize([1., 2., 3.], n), 3)
    v = rng.normal(size=(len(ids), net.size))*scale[:, None]
    e = rng.normal(size=v.shape)*scale[:, None]
    v[:, net.y] = np.eye(3)[ids]
    return v, e, ids


def residual(net, v):
    source = v.copy()
    source[:, net.z] = np.tanh(v[:, net.z])
    return v-source@net.prediction.T-net.bias


def endpoint_stats(net, v, e):
    dv, de = net.rhs(v, e, net.tag_only)
    speed = np.sqrt((np.square(dv).sum(1)+np.square(de).sum(1))/(2*net.size-3))/TAU
    energy = .5*np.square(residual(net, v)).sum(1)
    return speed, energy


def integrate(net, value, error, spec, seconds, noise_seed):
    """RK4 deterministic substeps, independent Gaussian value kicks every 0.1 s."""
    v, e = value.copy(), error.copy()
    steps, stride = round(seconds/DT), round(KICK/DT)
    h = DT/TAU
    previous = v.copy()
    rng = np.random.default_rng(noise_seed)
    style, location, sigma = spec
    columns = {"input": np.arange(20), "latent": np.arange(23, 28), "both": np.r_[0:20, 23:28],
               "none": np.array([], dtype=int)}[location]
    for step in range(steps):
        if step == steps-round(5/DT):
            previous = v.copy()
        a, b = net.rhs(v, e, net.tag_only)
        c, d = net.rhs(v+h/2*a, e+h/2*b, net.tag_only)
        f, g = net.rhs(v+h/2*c, e+h/2*d, net.tag_only)
        i, j = net.rhs(v+h*f, e+h*g, net.tag_only)
        v += h/6*(a+2*c+2*f+i)
        e += h/6*(b+2*d+2*g+j)
        if sigma and (step+1)%stride == 0:
            t = (step+1)*DT
            ratio = t/40
            if style == "fixed":
                factor = 1.
            elif ratio >= 1:
                factor = 0.
            elif style == "linear":
                factor = 1-ratio
            else:
                factor = np.exp(-3*ratio)
            if factor:
                v[:, columns] += sigma*np.sqrt(KICK)*factor*rng.standard_normal((len(v), len(columns)))
    assert np.array_equal(v[:, net.y], value[:, net.y])
    speed, energy = endpoint_stats(net, v, e)
    drift = np.sqrt(np.mean((v-previous)**2, axis=1))
    if not (np.isfinite(v).all() and np.isfinite(e).all()):
        raise FloatingPointError(f"Nonfinite trajectory: {spec}")
    return v, e, speed, energy, drift


def log_likelihood(x, params):
    weight, mu, cov = params
    terms = []
    for p, center, mat in zip(weight, mu, cov):
        chol = np.linalg.cholesky(mat)
        whitened = np.linalg.solve(chol, (x-center).T)
        terms.append(np.log(p)-np.log(np.diag(chol)).sum()-.5*(x.shape[1]*np.log(2*np.pi) + (whitened**2).sum(0)))
    return np.array(terms).T


def fit_mixture(x, components, seed):
    d = x.shape[1]
    floor = max(1e-5, 1e-3*np.var(x, axis=0).mean())
    regularizer = floor*np.eye(d)
    base_cov = (x-x.mean(0)).T @ (x-x.mean(0))/len(x)+regularizer
    if components == 1:
        return np.array([1.]), x.mean(0, keepdims=True), base_cov[None]
    rng = np.random.default_rng(seed)
    best_score, best = -np.inf, None
    for _ in range(3):
        model = (np.ones(components)/components, x[rng.choice(len(x), components, replace=False)],
                 np.repeat(base_cov[None], components, axis=0))
        last = -np.inf
        for _ in range(100):
            logits = log_likelihood(x, model)
            log_p = np.logaddexp.reduce(logits, axis=1)
            score = log_p.sum()
            if score > best_score:
                best_score, best = score, model
            if abs(score-last) < 1e-6:
                break
            last = score
            responsible = np.exp(logits-log_p[:, None])
            count = responsible.sum(axis=0)
            if np.any(count < 1):
                break
            centers = responsible.T @ x/count[:, None]
            delta = x[None]-centers[:, None]
            cov = np.einsum("nk,kni,knj->kij", responsible, delta, delta)/count[:, None, None]+regularizer
            model = (count/len(x), centers, cov)
    return best


def sampled_prior(model, draws, rng):
    weight, mu, cov = model
    selected = rng.choice(len(mu), size=draws, p=weight)
    return mu[selected]+np.einsum("nij,nj->ni", np.linalg.cholesky(cov[selected]), rng.normal(size=(draws, mu.shape[1])))


def split_real(data):
    valid = np.concatenate([np.flatnonzero(data["fresh_mode"]==m)[:80] for m in range(6)])
    test = np.concatenate([np.flatnonzero(data["fresh_mode"]==m)[80:] for m in range(6)])
    return valid, test


def priors(net, data, validation, seed):
    train, mode, class_of = (data[k] for k in ("train", "train_mode", "class_of"))
    yn, vy = class_of[mode], class_of[data["fresh_mode"][validation]]
    x = np.concatenate([train, data["fresh_x"][validation]])
    v = np.zeros((len(x), net.size))
    v[:, net.x], v[:, net.y] = x, np.eye(3)[np.r_[yn, vy]]
    fixed = net.tag_only.copy()
    fixed[net.x] = True
    start = perf_counter()
    fitted = net.integrate(v, np.zeros_like(v), fixed, DT, (6,))[6][0][:, net.z]
    bank, validation_codes = fitted[:len(train)], fitted[len(train):]
    single, mixtures, choices = [], [], []
    for c in range(3):
        candidates = [fit_mixture(bank[yn==c], k, seed+5100+10*c+k) for k in range(1, 5)]
        ll = [float(np.logaddexp.reduce(log_likelihood(validation_codes[vy==c], p), axis=1).mean()) for p in candidates]
        best = int(np.argmax(ll))
        single.append(candidates[0])
        mixtures.append(candidates[best])
        choices.append(dict(tag=c, k=best+1, heldout_mean_log_likelihood=ll))
    return single, mixtures, bank, choices, perf_counter()-start


def quantile_distance(a, b, directions):
    if len(a) == 0 or len(b) == 0:
        return None
    q = (np.arange(96)+.5)/96
    dx = np.quantile(a@directions, q, axis=0)-np.quantile(b@directions, q, axis=0)
    return float(np.sqrt(np.mean(dx*dx)))


def score(x, labels, context, convergence=None, network=None):
    ref, ref_mode, centers, class_of, radius, directions = context
    modes, _ = mode_assignment(x, centers, radius)
    rows = []
    for c in range(3):
        take = labels==c
        modes_c = modes[take]
        sites = np.flatnonzero(class_of==c)
        counts = [int(np.sum(modes_c==k)) for k in sites]
        wrong = int(np.sum((modes_c>=0)&(class_of[modes_c.clip(0)]!=c)))
        outside = int(np.sum(modes_c==-1))
        nonfinite = int(np.sum(modes_c==-2))
        n = int(take.sum())
        sample = x[take]
        row = dict(tag=c, n=n, modes=sites.tolist(), counts=counts, correct=sum(counts), wrong=wrong, outside=outside,
                   nonfinite=nonfinite, whole_sliced_w2=quantile_distance(sample[np.isfinite(sample).all(1)],
                                        ref[class_of[ref_mode]==c], directions), within=[])
        for k in sites:
            inside = sample[modes_c==k]
            truth = ref[ref_mode==k]
            row["within"].append(dict(mode=int(k), n=len(inside), sliced_w2=quantile_distance(inside, truth, directions),
                mean_delta=float(np.linalg.norm(inside.mean(0)-truth.mean(0))) if len(inside) else None,
                spread_ratio=float(np.sqrt(np.var(inside, axis=0).mean()/np.var(truth, axis=0).mean())) if len(inside)>=2 else None))
        if convergence is not None:
            speed, energy, drift = (x[take] for x in convergence)
            row.update(energy_mean=float(energy.mean()), speed_median=float(np.median(speed)),
                       last_5s_drift_median=float(np.median(drift)), stationary=int(np.sum((speed<1e-3)&(drift<.02))))
        if network is not None:
            predicted = (sample@network.prediction[network.y, network.x].T+network.bias[network.y]).argmax(axis=1)
            row["forward_retains_tag"] = int(np.sum(predicted==c))
        rows.append(row)
    return rows


def context_for(data, indices, seed):
    centers, class_of, x, mode = (data[k] for k in ("centers", "class_of", "fresh_x", "fresh_mode"))
    rng = np.random.default_rng(seed+9420)
    directions = rng.normal(size=(20, 64))
    directions /= np.linalg.norm(directions, axis=0)
    validation, _ = split_real(data)
    radius = float(np.quantile(np.linalg.norm(x[validation]-centers[mode[validation]], axis=1), .95))
    return x[indices], mode[indices], centers, class_of, radius, directions


def direct(net, z, labels, least_squares=False):
    predicted = np.tanh(z) @ net.prediction[net.x, net.z].T + net.bias[net.x]
    if not least_squares:
        return predicted
    to_tag = net.prediction[net.y, net.x]
    to_latent = net.prediction[net.z, net.x]
    target_z = z-np.tanh(z)@net.prediction[net.z, net.z].T-net.bias[net.z]
    target_y = np.eye(3)[labels]-net.bias[net.y]
    matrix = np.eye(20)+to_tag.T@to_tag+to_latent.T@to_latent
    return np.linalg.solve(matrix, (predicted+target_y@to_tag+target_z@to_latent).T).T


def make_latent(labels, prior, train_labels, seed):
    single, mixture, bank = prior[:3]
    rng_e, rng_f, rng_g = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    groups = {k: np.empty((len(labels), 5)) for k in "EFG"}
    memory_indices = np.full(len(labels), -1)
    for c in range(3):
        take = np.flatnonzero(labels==c)
        groups["E"][take] = sampled_prior(single[c], len(take), rng_e)
        groups["F"][take] = sampled_prior(mixture[c], len(take), rng_f)
        options = np.flatnonzero(train_labels==c)
        selected = rng_g.choice(options, len(take))
        memory_indices[take] = selected
        groups["G"][take] = bank[selected]
    return groups, memory_indices


def draw_oracle(labels, bank, train_modes, class_of, seed):
    rng = np.random.default_rng(seed)
    values = np.empty((len(labels), 5))
    oracle_mode = np.full(len(labels), -1)
    memory_indices = np.full(len(labels), -1)
    for c in range(3):
        take = np.flatnonzero(labels==c)
        true_modes = np.flatnonzero(class_of==c)
        oracle_mode[take] = np.resize(true_modes, len(take))
        for m in true_modes:
            chosen = take[oracle_mode[take]==m]
            selected = rng.choice(np.flatnonzero(train_modes==m), len(chosen))
            memory_indices[chosen] = selected
            values[chosen] = bank[selected]
    return values, oracle_mode, memory_indices


def record(saved, method, rows, net, label, pack=None, x=None, elapsed=0., evaluations=0):
    if pack is not None:
        v, e, speed, energy, drift = pack
        saved[f"{method}_v"] = v
        saved[f"{method}_e"] = e
        saved[f"{method}_convergence"] = np.stack([speed, energy, drift], axis=1)
        x = v[:, net.x]
    else:
        speed = energy = drift = None
    saved[f"{method}_x"] = x
    stats = score(x, label, rows, None if pack is None else (speed, energy, drift), net)
    return dict(method=method, wall_seconds=elapsed, rhs_per_output=evaluations, by_tag=stats)


def run_validation(case, out, cache):
    schedule, seed, data, net = case
    val, test = split_real(data)
    ctx = context_for(data, val, seed)
    prior = priors(net, data, val, seed)
    v, e, labels = make_starts(net, VAL_N, np.random.default_rng(seed+21320))
    latent = make_latent(labels, prior, data["train_classes"], seed+21520)[0]["F"]
    warm = v.copy()
    warm[:, net.z] = latent
    warm[:, net.x] = direct(net, latent, labels)
    saved = dict(start_v=v, start_e=e, tag=labels, validation=val, test=test, reference_x=ctx[0], reference_mode=ctx[1],
                 scoring_radius=ctx[4])
    rows = []
    specs = [("A", OFF, v, e), ("F_warm", OFF, warm, np.zeros_like(e))]
    specs += [(f"{style}_{loc}_{s}", (style, loc, s), v, e) for style, loc, s in NOISE]
    tag = name(schedule, seed)
    if cache:
        older = json.loads((cache/"validation.json").read_text(encoding="utf-8"))[tag]
        with np.load(cache/f"validation_{tag}.npz") as previous:
            for k in ("start_v", "start_e", "tag", "reference_x", "reference_mode", "scoring_radius"):
                np.testing.assert_array_equal(saved[k], previous[k])
            saved.update({k:previous[k] for k in previous.files if k not in saved and not k.startswith("F_warm_")})
        rows.extend(r for r in older if r["method"]!="F_warm")
        specs = [s for s in specs if s[0]=="F_warm"]
    for method, spec, initial_v, initial_e in specs:
        t = perf_counter()
        result = integrate(net, initial_v, initial_e, spec, BUDGET, seed+22020)
        row = record(saved, method, ctx, net, labels, pack=result, elapsed=perf_counter()-t, evaluations=12000)
        rows.append(dict(**row, spec=spec))
    np.savez_compressed(out/f"validation_{tag}.npz", **saved)
    print("Validation", tag, "complete", flush=True)
    return rows, prior


def rank_validation(rows):
    return sum(r["correct"] for r in rows)/sum(r["n"] for r in rows), float(np.mean([r["whole_sliced_w2"] for r in rows]))


def select_configs(entries):
    result = {}
    for schedule in SCHEDULES:
        grouped = [v[0] for (s, _), v in entries.items() if s==schedule]
        by_method = {r["method"]: dict(spec=r["spec"], score=rank_validation([
            s for run in grouped for item in run if item["method"]==r["method"] for s in item["by_tag"]])) for r in grouped[0]}
        ordered = sorted(by_method.items(), key=lambda p: (-p[1]["score"][0], p[1]["score"][1]))
        c = next(p for p in ordered if p[1]["spec"][0]=="fixed")
        d = next(p for p in ordered if p[1]["spec"][0] in ("linear", "exp"))
        base = by_method["A"]["score"]
        f = by_method["F_warm"]["score"]
        best = min((c,d), key=lambda p: (-p[1]["score"][0], p[1]["score"][1]))
        combine = min(best[1]["score"][0],f[0]) >= base[0]+.02 and max(best[1]["score"][1],f[1])<base[1]
        result[schedule] = dict(C=c[1]["spec"], D=d[1]["spec"], combo=best[1]["spec"] if combine else None,
                               aggregate_validation=by_method)
    return result


def test_restart(net, v, e, labels, ctx, seed, saved):
    rng = np.random.default_rng(seed+3500)
    candidates = [(v,e)]+[make_starts(net, TEST_N, rng)[:2] for _ in range(3)]
    stacked_v = np.concatenate([s[0] for s in candidates])
    stacked_e = np.concatenate([s[1] for s in candidates])
    t0 = perf_counter()
    output = integrate(net, stacked_v, stacked_e, OFF, BUDGET/4, seed)
    length = len(v)
    energies = output[3].reshape(4, length)
    chosen = energies.argmin(axis=0)
    indices = np.arange(length)+length*chosen
    final = tuple(a[indices] for a in output)
    saved.update(B_candidates_v=output[0], B_candidates_e=output[1], B_candidates_energy=energies,
                 B_chosen=chosen, B_candidates_init_v=stacked_v, B_candidates_init_e=stacked_e,
                 B_candidates_speed=output[2], B_candidates_drift=output[4])
    m, _ = mode_assignment(output[0][:, net.x], ctx[2], ctx[4])
    correct = ((m>=0)&(ctx[3][m.clip(0)]==np.tile(labels,4))).reshape(4,length)
    mixed = correct.any(0)&~correct.all(0)
    audit = dict(any_correct_diagnostic=int(correct.any(0).sum()), first_candidate_correct=int(correct[0].sum()),
                 selected_correct=int(correct[chosen,np.arange(length)].sum()), mixed_pools=int(mixed.sum()),
                 selected_correct_in_mixed=int((correct[chosen,np.arange(length)]&mixed).sum()), n=length)
    return final, perf_counter()-t0, audit


def run_test(case, selected, prior, out):
    schedule, seed, data, net = case
    _, test = split_real(data)
    context = context_for(data, test, seed)
    v, e, labels = make_starts(net, TEST_N, np.random.default_rng(seed+31320))
    latent, memory_indices = make_latent(labels, prior, data["train_classes"], seed+31520)
    latent["H"], targets, oracle_indices = draw_oracle(labels, prior[2], data["train_mode"], data["class_of"], seed+41752)
    saved = dict(start_v=v, start_e=e, labels=labels, oracle_modes=targets, memory_indices=memory_indices,
                 oracle_indices=oracle_indices,
                 reference_x=context[0], reference_mode=context[1], radius=context[4], directions=context[5])
    rows = []

    def run(label, initial_v, initial_e, spec=OFF):
        t0 = perf_counter()
        out_state = integrate(net, initial_v, initial_e, spec, BUDGET, seed+32020)
        rows.append(record(saved, label, context, net, labels, pack=out_state, elapsed=perf_counter()-t0, evaluations=12000))

    run("A", v, e)
    run("A_zero_errors", v, np.zeros_like(e))
    restart, seconds, audit = test_restart(net, v, e, labels, context, seed, saved)
    rows.append(record(saved, "B", context, net, labels, pack=restart, elapsed=seconds, evaluations=12000))
    run("C", v, e, selected["C"])
    run("D", v, e, selected["D"])
    for initial, z in latent.items():
        saved[f"latent_{initial}"] = z
        common = v.copy()
        common[:, net.z] = z
        run(f"{initial}_random_input", common, np.zeros_like(e))
        for method in ("direct", "conditional_ls"):
            start = perf_counter()
            x = direct(net, z, labels, method=="conditional_ls")
            rows.append(record(saved, f"{initial}_{method}", context, net, labels, x=x, elapsed=perf_counter()-start))
        common[:, net.x] = saved[f"{initial}_direct_x"]
        run(f"{initial}_warm", common, np.zeros_like(e))
        if initial=="F" and selected["combo"] is not None:
            run("F_warm_plus_noise", common, np.zeros_like(e), selected["combo"])
    for row in rows:
        if row["method"].startswith("H_"):
            assigned, _ = mode_assignment(saved[f"{row['method']}_x"], context[2], context[4])
            for by_tag in row["by_tag"]:
                chosen = labels==by_tag["tag"]
                by_tag["oracle_target_hits"] = int(np.sum(assigned[chosen]==targets[chosen]))
    physical_x, physical_mode = data["fresh_x"][test], data["fresh_mode"][test]
    prediction = (physical_x @ net.prediction[net.y, net.x].T + net.bias[net.y]).argmax(1)
    historical = (data["test"] @ net.prediction[net.y, net.x].T + net.bias[net.y]).argmax(1)
    assert np.array_equal(data["test_pred"], historical)
    rids = np.concatenate([np.flatnonzero(context[1]==m)[:60] for m in range(6)])
    sids = np.concatenate([np.flatnonzero(context[1]==m)[60:] for m in range(6)])
    real_reference = score(context[0][rids], context[3][context[1][rids]],
        (context[0][sids], context[1][sids], *context[2:]), network=net)
    key = name(schedule, seed)
    np.savez_compressed(out/f"test_{key}.npz", **saved)
    return dict(schedule=schedule, seed=seed, rows=rows, restart=audit, real_reference=real_reference,
                forward_true_accuracy=float(np.mean(prediction==data["class_of"][physical_mode])),
                gmm=prior[3], prior_fit_seconds=prior[4],
                storage=dict(E=sum(a.nbytes for p in prior[0] for a in p), F=sum(a.nbytes for p in prior[1] for a in p),
                             G=prior[2].nbytes+data["train_mode"].nbytes, H=prior[2].nbytes+data["train_mode"].nbytes))


def previous_count():
    rows = json.loads((OLD/"diagnosis"/"metrics.json").read_text(encoding="utf-8"))
    sums = dict(n=0, correct=0, outside=0, wrong=0, nonfinite=0)
    wrong_by_cluster = {}
    for r in rows:
        g = next(x for x in r["groups"] if x["condition"]=="A_random" and x["cohort"]=="all" and x["time"]==60)
        for k in sums:
            sums[k] += g["valid" if k=="correct" else k]
        import csv
        with (OLD/"diagnosis"/f"endpoints_{name(r['schedule'],r['seed'])}.csv").open() as f:
            for outcome in csv.DictReader(f):
                m = int(outcome["mode"])
                if outcome["condition"]=="A_random" and m in (1,3,4,5):
                    wrong_by_cluster[m] = wrong_by_cluster.get(m, 0)+1
    return dict(**sums, wrong_by_cluster=wrong_by_cluster)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reuse-noise-validation", type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    assert out.is_relative_to(HERE)
    out.mkdir(parents=True, exist_ok=False)
    config = dict(command=sys.argv, training="reuse frozen six checkpoints", seeds=SEEDS, dt=DT, budget=BUDGET,
                  noise_kick=KICK, selected_noise_by_validation="max correct, then minimum mean sliced W2",
                  noise_grid=NOISE, latent_fit_time=6, train_modes_used_only_for_oracle=True,
                  restart_candidates=4, restart_selection="minimum unweighted sum of squared residuals",
                  validation_real_per_mode=80, test_real_per_mode=120, independent_real_seed_offset=89120,
                  validation_draws_per_tag=VAL_N,
                  test_draws_per_tag=TEST_N, cached_nonlatent_validation=str(args.reuse_noise_validation), directions=64)
    json_file(out/"config.json", config)
    json_file(out/"previous_count.json", previous_count())
    cases, hashes = [], {}
    for schedule in SCHEDULES:
        for seed in SEEDS:
            key = name(schedule, seed)
            path = OLD/"reproduction"/f"model_{key}.npz"
            hashes[path] = hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path) as arrays:
                net = FrozenTypeIII(arrays, TAU)
            with np.load(OLD/"reproduction"/f"data_{key}.npz") as arrays:
                data = {k: arrays[k] for k in arrays.files}
            rng = np.random.default_rng(seed+89120)
            data["fresh_mode"] = np.repeat(np.arange(6), 200)
            data["fresh_x"] = data["centers"][data["fresh_mode"]]+rng.normal(0,.3,(1200,20))
            data["train_classes"] = data["class_of"][data["train_mode"]]
            cases.append((schedule, seed, data, net))
    entries = {(case[0],case[1]): run_validation(case,out,args.reuse_noise_validation) for case in cases}
    selected = select_configs(entries)
    json_file(out/"selection.json", selected)
    json_file(out/"validation.json", {name(s,k): val[0] for (s,k),val in entries.items()})
    result = []
    for case in cases:
        schedule, seed = case[:2]
        prior = entries[schedule,seed][1]
        arrays = {"latent_bank":prior[2]}
        for tag, (one,many) in enumerate(zip(prior[0],prior[1])):
            for family, params in (("E",one),("F",many)):
                for key, val in zip(("weights","means","covariances"),params):
                    arrays[f"{family}_{tag}_{key}"] = val
        np.savez_compressed(out/f"priors_{name(schedule,seed)}.npz", **arrays)
        t0 = perf_counter()
        part = run_test(case, selected[schedule], prior, out)
        json_file(out/f"metrics_{name(schedule,seed)}.json", part)
        result.append(part)
        print("Test", name(schedule, seed), f"complete in {perf_counter()-t0:.1f} s", flush=True)
    assert all(hashlib.sha256(path.read_bytes()).hexdigest()==h for path,h in hashes.items())
    json_file(out/"frozen_checkpoint_sha256.json", {p.name:h for p,h in hashes.items()})
    json_file(out/"metrics.json", result)


if __name__ == "__main__":
    main()
