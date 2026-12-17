# 15.3a Re-embed the SAME patches with a pathology foundation model
# The patch selection (random order, tissue filter, Macenko) repeats extract_wsi_bags exactly, so
# only the encoder changes. Needs Internet on (already required for the SwAV weights).
import subprocess, sys

def _ensure(pkg):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)

def _hf_login():
    try:
        from kaggle_secrets import UserSecretsClient
        tok = UserSecretsClient().get_secret("HF_TOKEN")
        if tok:
            os.environ["HF_TOKEN"] = tok
            os.environ["HUGGING_FACE_HUB_TOKEN"] = tok
    except Exception:
        pass   # no secret set: only the open encoders will load

IMNET_NORM = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

class _CLSWrap(nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m
    def forward(self, x):
        return self.m(pixel_values=x).last_hidden_state[:, 0, :]

def load_foundation_encoder(name):
    """Returns (module mapping Bx3x224x224 -> BxD, (mean, std))."""
    if name in ("phikon_v2", "phikon"):
        _ensure("transformers")
        from transformers import AutoModel
        repo = {"phikon_v2": "owkin/phikon-v2", "phikon": "owkin/phikon"}[name]
        return _CLSWrap(AutoModel.from_pretrained(repo)), IMNET_NORM
    if name == "uni":
        _ensure("timm"); import timm
        return timm.create_model("hf-hub:MahmoodLab/uni", pretrained=True, init_values=1e-5,
                                 dynamic_img_size=True), IMNET_NORM
    if name == "h_optimus_0":
        _ensure("timm"); import timm
        return (timm.create_model("hf-hub:bioptimus/H-optimus-0", pretrained=True, init_values=1e-5,
                                  dynamic_img_size=False),
                ([0.707223, 0.578729, 0.703617], [0.211883, 0.230117, 0.177517]))
    raise ValueError(f"unknown encoder {name}")

def extract_fm_bags(patient_ids, name, max_patches=MAX_PATCHES, batch=64):
    cache = os.path.join(RESULTS_DIR, f"wsi_bags_FM-{name}_sn{int(USE_STAIN_NORM)}_tf{int(USE_TISSUE_FILTER)}_p{max_patches}.npz")
    if os.path.exists(cache):
        print(f"Loading cached {name} bags from {cache}")
        d = np.load(cache)
        return d["bags"], d["mask"], d["has_wsi"], None
    enc, (mean, std) = load_foundation_encoder(name)
    enc = enc.to(DEVICE).eval()
    use_amp = DEVICE.type == "cuda"
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
        dim = int(enc(torch.zeros(1, 3, 224, 224, device=DEVICE)).shape[-1])
    if torch.cuda.device_count() > 1:
        enc = nn.DataParallel(enc)
    pre = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                              transforms.ToTensor(), transforms.Normalize(mean, std)])
    print(f"Encoder {name}: {dim}-d features")

    patient_dirs = _list_patient_dirs(WSI_DIR)
    rng = np.random.default_rng(SEED)            # same RNG stream as extract_wsi_bags
    N = len(patient_ids)
    bags = np.zeros((N, max_patches, dim), dtype=np.float32)
    mask = np.zeros((N, max_patches), dtype=bool)
    haswsi = np.zeros(N, dtype=np.float32)
    log_rows = []
    for i, pid in enumerate(patient_ids):
        folder = patient_dirs.get(pid)
        n_used, status = 0, "no_matching_folder"
        if folder is not None:
            paths = sorted(glob.glob(os.path.join(folder, "*.jpg")) + glob.glob(os.path.join(folder, "*.jpeg"))
                           + glob.glob(os.path.join(folder, "*.png")))
            if len(paths) == 0:
                status = "empty_folder"
            else:
                rng.shuffle(paths)
                try:
                    imgs = []
                    for p in paths:
                        if len(imgs) >= max_patches:
                            break
                        try:
                            arr = np.array(Image.open(p).convert("RGB"))
                            if USE_TISSUE_FILTER and tissue_fraction(arr) < MIN_TISSUE_FRACTION:
                                continue
                            if USE_STAIN_NORM:
                                arr = macenko_normalize(arr)
                            imgs.append(Image.fromarray(arr))
                        except Exception:
                            continue
                    if len(imgs) == 0:
                        status = "all_patches_rejected_as_background"
                    else:
                        x = torch.stack([pre(im) for im in imgs])
                        feats = []
                        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                            for b0 in range(0, len(x), batch):
                                feats.append(enc(x[b0:b0 + batch].to(DEVICE)).float().cpu().numpy())
                        feats = np.concatenate(feats, axis=0)
                        n_used = feats.shape[0]
                        bags[i, :n_used] = feats; mask[i, :n_used] = True; haswsi[i] = 1.0
                        status = "ok"
                except Exception as ex:
                    status = f"corrupt:{type(ex).__name__}"
        if n_used == 0:
            mask[i, 0] = True; haswsi[i] = 0.0
        log_rows.append({"bcr_patient_barcode": pid, "status": status, "n_patches_used": n_used})
        if (i + 1) % 200 == 0:
            print(f"  ...{i + 1}/{N} patients")
    del enc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    np.savez_compressed(cache, bags=bags, mask=mask, has_wsi=haswsi)
    return bags, mask, haswsi, pd.DataFrame(log_rows)

FM_OK, FM_NAME = False, None
if RUN_V8:
    _hf_login()
    for _name in dict.fromkeys([V8_FM, "phikon_v2", "phikon"]):
        try:
            _t = _time.time()
            fm_bags, fm_mask, fm_has, fm_log = extract_fm_bags(patient_ids.tolist(), _name)
            FM_OK, FM_NAME = True, _name
            info = {"encoder": _name, "dim": int(fm_bags.shape[2]), "minutes": (_time.time() - _t) / 60,
                    "usable_wsi_rate": float(fm_has.mean()),
                    "same_usable_patients_as_swav": bool((fm_has == has_wsi).all()),
                    "same_patch_counts_as_swav": bool((fm_mask.sum(1) == wsi_mask.sum(1)).all())}
            if fm_log is not None:
                fm_log.to_csv(os.path.join(RESULTS_DIR, "v8_fm_extraction_log.csv"), index=False)
            with open(os.path.join(RESULTS_DIR, "v8_fm_extraction.json"), "w") as fh:
                json.dump(info, fh, indent=2)
            print(info)
            break
        except Exception as ex:
            print(f"Encoder {_name} could not be used: {type(ex).__name__}: {str(ex)[:300]}")
    if not FM_OK:
        print("No foundation encoder loaded; Section 15.3b will be skipped. Check that Internet is on.")
