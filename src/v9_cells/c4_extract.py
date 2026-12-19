# Patch embedding with a foundation encoder: parallel patch loading, GPU embedding in the main thread,
# checkpoints every CKPT_EVERY patients, and a clean stop at EXTRACT_STOP_H (resume on the next run).
_crop224 = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])   # as in v8 15.3a

def _to_uint8_224(arr):
    return np.asarray(_crop224(Image.fromarray(arr)), dtype=np.uint8)

_ENC = {}
def get_encoder(name):
    if name not in _ENC:
        enc, (mean, std) = load_foundation_encoder(name)
        enc = enc.to(DEVICE).eval()
        use_amp = DEVICE.type == "cuda"
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            dim = int(enc(torch.zeros(1, 3, 224, 224, device=DEVICE)).shape[-1])
        if torch.cuda.device_count() > 1:
            enc = nn.DataParallel(enc)
        m = torch.tensor(mean, device=DEVICE).view(1, 3, 1, 1)
        s = torch.tensor(std, device=DEVICE).view(1, 3, 1, 1)
        _ENC[name] = (enc, dim, m, s, use_amp)
    return _ENC[name]

def embed_uint8(name, x_uint8, batch=128):
    """x_uint8: (n, 224, 224, 3) -> (n, D) float16. Same arithmetic as ToTensor + Normalize."""
    enc, dim, m, s, use_amp = get_encoder(name)
    out = []
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
        for b in range(0, len(x_uint8), batch):
            x = torch.from_numpy(x_uint8[b:b + batch]).to(DEVICE).permute(0, 3, 1, 2).float().div_(255.0)
            out.append(enc((x - m) / s).float().cpu().numpy())
    return np.concatenate(out).astype(np.float16)

def run_extraction(tag, n_patients, load_fn, max_patches, enc_name=FM_NAME, workers=8, pids=None):
    """load_fn(i) -> (list of uint8 RGB patches, info dict). Returns bags (float16), mask, has_wsi, log, complete."""
    final = os.path.join(RESULTS_DIR, f"v9_bags_{tag}.npz")
    if os.path.exists(final):
        with np.load(final, allow_pickle=False) as d:
            out = d["bags"], d["mask"], d["has_wsi"]
        print(f"Loaded cached features {final}")
        log = pd.read_csv(final.replace(".npz", "_log.csv")) if os.path.exists(final.replace(".npz", "_log.csv")) else None
        return (*out, log, True)
    ck, ckj = os.path.join(RESULTS_DIR, f"v9_ckpt_{tag}.npz"), os.path.join(RESULTS_DIR, f"v9_ckpt_{tag}.json")
    _, dim, _, _, _ = get_encoder(enc_name)
    if os.path.exists(ck):
        with np.load(ck) as d:
            bags, mask, has, done = d["bags"], d["mask"], d["has_wsi"], d["done"]
        logs = json.load(open(ckj)) if os.path.exists(ckj) else {}
        print(f"Resuming {tag} from checkpoint: {int(done.sum())}/{n_patients} patients done")
    else:
        bags = np.zeros((n_patients, max_patches, dim), np.float16)
        mask = np.zeros((n_patients, max_patches), bool)
        has = np.zeros(n_patients, np.float32); done = np.zeros(n_patients, bool); logs = {}

    def save_ckpt():
        tmp = ck + ".tmp.npz"
        np.savez(tmp, bags=bags, mask=mask, has_wsi=has, done=done)
        os.replace(tmp, ck)
        json.dump(logs, open(ckj, "w"))

    def safe_load(i):
        t = time.time()
        try:
            imgs, info = load_fn(i)
            x = np.stack([_to_uint8_224(a) for a in imgs]) if imgs else None
            return i, x, {**info, "status": "ok" if imgs else "no_tissue_patches", "sec": time.time() - t}
        except Exception as ex:
            return i, None, {"status": f"error:{type(ex).__name__}:{str(ex)[:120]}", "sec": time.time() - t}

    todo = [i for i in range(n_patients) if not done[i]]
    t_start, n_new, stopped = time.time(), 0, False
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        pending, it, retry_q, tries = set(), iter(todo), collections.deque(), collections.Counter()
        def fill():
            while len(pending) < 2 * workers and not (hours_used() > EXTRACT_STOP_H):
                if retry_q:
                    pending.add(ex.submit(safe_load, retry_q.popleft())); continue
                try:
                    pending.add(ex.submit(safe_load, next(it)))
                except StopIteration:
                    return
        fill()
        while pending:
            fin, _ = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
            for f in fin:
                pending.discard(f)
                i, x, info = f.result()
                if info["status"].startswith("error") and tries[i] < 2:   # e.g. a network failure: try again
                    tries[i] += 1; retry_q.append(i); continue
                info["attempts"] = tries[i] + 1
                if x is not None:
                    n = min(len(x), max_patches)
                    bags[i, :n] = embed_uint8(enc_name, x[:n]); mask[i, :n] = True; has[i] = 1.0
                else:
                    mask[i, 0] = True; has[i] = 0.0     # avoid an all-masked attention row (as in v8)
                done[i] = True; n_new += 1
                logs[str(i)] = {"patient": None if pids is None else pids[i], "n_patches": int(mask[i].sum() * has[i]), **info}
                if n_new % CKPT_EVERY == 0:
                    save_ckpt()
                    el = (time.time() - t_start) / 60
                    print(f"  {tag}: {int(done.sum())}/{n_patients} done | {el:.1f} min this run | "
                          f"{el / n_new * (n_patients - done.sum()):.0f} min left (est.) | {hours_used():.2f} h used")
            fill()
            if hours_used() > EXTRACT_STOP_H:
                stopped = True
    log = pd.DataFrame([{"idx": int(k), **v} for k, v in logs.items()]).sort_values("idx")
    if done.all():
        np.savez(final, bags=bags, mask=mask, has_wsi=has)
        log.to_csv(final.replace(".npz", "_log.csv"), index=False)
        for f in (ck, ckj):
            if os.path.exists(f):
                os.remove(f)
        print(f"{tag}: extraction complete in {(time.time() - t_start) / 60:.1f} min this run")
        return bags, mask, has, log, True
    save_ckpt()
    print(f"{tag}: stopped at {int(done.sum())}/{n_patients} patients (time limit). Checkpoint saved: "
          f"re-run with this version's output attached as an input to continue.")
    return bags, mask, has, log, False
