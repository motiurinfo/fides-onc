# Read TCGA diagnostic slides from the public GDC server with HTTP byte-range requests: only the
# thumbnail and the sampled tiles are transferred (a few MB per slide instead of ~600 MB).
import tifffile

GDC = "https://api.gdc.cancer.gov"
CDR_FILE_ID = "1b5f413e-a8d1-4d10-92eb-7c4ae739ed81"   # TCGA-CDR-SupplementalTableS1.xlsx (Liu et al., Cell 2018)

def gdc_get(url, tries=8, timeout=300, **kw):
    """GET with retries: the GDC server sometimes drops a connection or returns 429/5xx for a while."""
    for k in range(tries):
        try:
            r = requests.get(url, timeout=timeout, **kw)
            if r.status_code != 429 and r.status_code < 500:
                r.raise_for_status()          # other 4xx errors are not temporary
                return r
            err = f"HTTP {r.status_code}"
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as ex:
            err = type(ex).__name__
        if k < tries - 1:
            wait = min(120, 5 * 2 ** k)
            print(f"  GDC request failed ({err}), attempt {k + 1}/{tries}; next attempt in {wait} s")
            time.sleep(wait)
    raise requests.ConnectionError(f"GDC did not answer after {tries} attempts ({err}): {url}")

def gdc_list_slides(projects):
    filt = {"op": "and", "content": [
        {"op": "in", "content": {"field": "cases.project.project_id", "value": list(projects)}},
        {"op": "=", "content": {"field": "data_format", "value": "SVS"}},
        {"op": "=", "content": {"field": "experimental_strategy", "value": "Diagnostic Slide"}},
        {"op": "=", "content": {"field": "access", "value": "open"}}]}
    r = gdc_get(f"{GDC}/files", params={"filters": json.dumps(filt), "size": "10000", "format": "JSON",
              "fields": "file_id,file_name,file_size,cases.submitter_id,cases.project.project_id"}, timeout=120)
    return pd.DataFrame([{"file_id": h["file_id"], "file_name": h["file_name"], "file_size": h["file_size"],
                          "bcr_patient_barcode": h["cases"][0]["submitter_id"],
                          "project": h["cases"][0]["project"]["project_id"]} for h in r.json()["data"]["hits"]])

class RangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range requests, with an LRU block cache."""
    def __init__(self, url, size, session=None, block=64 * 1024, max_blocks=256, retries=10, direct=16 * 1024):
        self.url, self.size, self.block, self.max_blocks, self.retries = url, int(size), block, max_blocks, retries
        self.direct = direct
        self.s = session or requests.Session(); self.pos = 0
        self.cache = collections.OrderedDict(); self.bytes_fetched = 0; self.requests = 0
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos
    def _get(self, start, end):  # inclusive byte range
        for k in range(self.retries):
            try:
                r = self.s.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=90)
                if r.status_code in (200, 206):
                    data = r.content
                    if r.status_code == 200:
                        data = data[start:end + 1]
                    if len(data) == end - start + 1:
                        self.bytes_fetched += len(data); self.requests += 1
                        return data
            except requests.RequestException:
                pass
            time.sleep(min(30, 2 ** k))
        raise IOError(f"range {start}-{end} failed")
    def _block(self, i):
        if i in self.cache:
            self.cache.move_to_end(i); return self.cache[i]
        a = i * self.block; b = min(self.size, a + self.block) - 1
        d = self._get(a, b); self.cache[i] = d
        if len(self.cache) > self.max_blocks:
            self.cache.popitem(last=False)
        return d
    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        if n == 0:
            return b""
        if n > self.direct:      # tiles, thumbnail strips, tile index arrays: fetch the exact range
            d = self._get(self.pos, self.pos + n - 1); self.pos += n; return d
        out = bytearray(); p = self.pos
        while len(out) < n:
            i = p // self.block; d = self._block(i); o = p - i * self.block
            take = d[o:o + n - len(out)]; out += take; p += len(take)
        self.pos = p
        return bytes(out)
    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)

class RemoteSlide:
    """Minimal SVS access: pyramid levels, thumbnail and regions at full resolution."""
    def __init__(self, file_id, size, session=None):
        self.fh = RangeFile(f"{GDC}/data/{file_id}", size, session)
        self.tif = tifffile.TiffFile(self.fh)
        tiled = [p for p in self.tif.pages if p.is_tiled]
        self.levels = sorted(tiled, key=lambda p: -p.imagewidth)
        self.W, self.H = self.levels[0].imagewidth, self.levels[0].imagelength
        desc = self.tif.pages[0].description or ""
        kv = {}
        for part in desc.split("|"):
            if "=" in part:
                k, v = part.split("=", 1); kv[k.strip()] = v.strip()
        self.mpp = None
        try:
            self.mpp = float(kv["MPP"])
        except Exception:
            try:
                self.mpp = 10.0 / float(kv["AppMag"])   # 40x -> 0.25, 20x -> 0.5
            except Exception:
                pass
    def thumbnail(self, max_w=2000):
        """The SVS thumbnail page if present (small, stripped), else the smallest pyramid level."""
        ar = self.W / self.H
        cands = [p for p in self.tif.pages if not p.is_tiled and p.imagewidth <= max_w
                 and abs(p.imagewidth / max(p.imagelength, 1) - ar) / ar < 0.05]
        page = max(cands, key=lambda p: p.imagewidth) if cands else self.levels[-1]
        return np.asarray(page.asarray())[..., :3]
    def read_region(self, x, y, w, h, gap=32 * 1024):
        """RGB uint8 region at level 0. Fetches only the tiles that overlap it; tiles stored next to each
        other in the file (a row of tiles) are fetched with one request."""
        p = self.levels[0]; tw, th = p.tilewidth, p.tilelength
        nx = -(-p.imagewidth // tw); ny = -(-p.imagelength // th)
        need = []
        for ty in range(max(0, y // th), min(ny, (y + h - 1) // th + 1)):
            for tx in range(max(0, x // tw), min(nx, (x + w - 1) // tw + 1)):
                idx = ty * nx + tx
                if p.databytecounts[idx] > 0:
                    need.append((int(p.dataoffsets[idx]), int(p.databytecounts[idx]), idx, tx, ty))
        need.sort()
        raw, i = {}, 0
        while i < len(need):                       # coalesce nearby byte ranges
            j, end = i, need[i][0] + need[i][1]
            while j + 1 < len(need) and need[j + 1][0] - end <= gap:
                j += 1; end = max(end, need[j][0] + need[j][1])
            buf = self.fh._get(need[i][0], end - 1)
            for off, cnt, idx, tx, ty in need[i:j + 1]:
                raw[idx] = (buf[off - need[i][0]: off - need[i][0] + cnt], tx, ty)
            i = j + 1
        out = np.full((h, w, 3), 255, np.uint8)
        for idx, (data, tx, ty) in raw.items():
            tile, _, _ = p.decode(data, idx, jpegtables=p.jpegtables)
            if tile is None:
                continue
            tile = np.asarray(tile)
            while tile.ndim > 3:
                tile = tile[0]
            tile = tile[..., :3]
            x0, y0 = tx * tw, ty * th
            ax0, ay0 = max(x, x0), max(y, y0)
            ax1, ay1 = min(x + w, x0 + tile.shape[1]), min(y + h, y0 + tile.shape[0])
            if ax1 > ax0 and ay1 > ay0:
                out[ay0 - y:ay1 - y, ax0 - x:ax1 - x] = tile[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0]
        return out
    def close(self):
        try:
            self.tif.close()
        except Exception:
            pass

def thumb_tissue_mask(th):
    a = th.astype(np.float32) / 255.0
    maxc, minc = a.max(-1), a.min(-1)
    sat = np.where(maxc > 0, (maxc - minc) / np.clip(maxc, 1e-6, None), 0.0)
    return (sat > 0.07) & (maxc < 0.92) & (maxc > 0.15)

def tissue_cells(mask, W, H, cell):
    """Fraction of tissue (from the thumbnail mask) in each cell of a level-0 grid with step `cell`."""
    th_h, th_w = mask.shape
    nx, ny = W // cell, H // cell
    ii = np.pad(mask.astype(np.float64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    xs = np.minimum((np.arange(nx + 1) * cell * th_w / W).round().astype(int), th_w)
    ys = np.minimum((np.arange(ny + 1) * cell * th_h / H).round().astype(int), th_h)
    x0, x1 = xs[:-1][None, :], np.maximum(xs[1:], xs[:-1] + 1)[None, :]
    y0, y1 = ys[:-1][:, None], np.maximum(ys[1:], ys[:-1] + 1)[:, None]
    x1 = np.minimum(x1, th_w); y1 = np.minimum(y1, th_h)
    s = ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]
    area = np.maximum((y1 - y0) * (x1 - x0), 1)
    return s / area          # shape (ny, nx)

GDC_PATCH_PX = 256      # patch side at ~0.5 um/pixel (20x), as in the BRCA patch folders
def gdc_patient_patches(file_id, file_size, max_patches, rng, min_cell_tissue=0.5):
    """Up to max_patches tissue patches (uint8, GDC_PATCH_PX square, ~20x) from one slide, with the same
    tissue filter and Macenko normalisation as the BRCA pipeline. Returns (list of arrays, info dict)."""
    sl = RemoteSlide(file_id, file_size)
    try:
        mpp = sl.mpp if sl.mpp else 0.5
        k = 2 if mpp < 0.375 else 1           # 40x slides: read 512 px and downsample to 256
        cell = GDC_PATCH_PX * k
        th = sl.thumbnail(); thumb_w = th.shape[1]
        frac = tissue_cells(thumb_tissue_mask(th), sl.W, sl.H, cell)
        cy, cx = np.where(frac >= min_cell_tissue)
        if len(cy) < max_patches:
            cy, cx = np.where(frac >= 0.25)
        order = rng.permutation(len(cy))
        imgs, tried, rejected = [], 0, 0
        for j in order:
            if len(imgs) >= max_patches or tried >= 3 * max_patches:
                break
            tried += 1
            arr = sl.read_region(int(cx[j] * cell), int(cy[j] * cell), cell, cell)
            if k != 1:
                arr = np.asarray(Image.fromarray(arr).resize((GDC_PATCH_PX, GDC_PATCH_PX), Image.BILINEAR))
            if USE_TISSUE_FILTER and tissue_fraction(arr) < MIN_TISSUE_FRACTION:
                rejected += 1
                continue
            if USE_STAIN_NORM:
                arr = macenko_normalize(arr)
            imgs.append(arr)
        info = {"mpp": mpp, "thumb_px": int(thumb_w), "candidate_cells": int(len(cy)), "tried": tried, "rejected": rejected,
                "mb_fetched": sl.fh.bytes_fetched / 1e6, "requests": sl.fh.requests}
        return imgs, info
    finally:
        sl.close()
