# Download only selected tensors of a remote GGUF via HTTP range requests (no full 30 GB download).
# usage: fetch_tensors.py <hf_url> <outdir> <regex>   -> writes <name>.raw (exact bytes) + index.json (type, shape)
import sys, re, json, struct, os, urllib.request
url, out, pat = sys.argv[1], sys.argv[2], re.compile(sys.argv[3])
os.makedirs(out, exist_ok=True)
def rng(a, b):
    req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b-1}", "User-Agent": "research-script"})
    with urllib.request.urlopen(req) as r: return r.read()
head = rng(0, 64 << 20)
p = 0
def rd(fmt):
    global p; v = struct.unpack_from("<" + fmt, head, p); p += struct.calcsize("<" + fmt); return v[0]
def rstr():
    global p; n = rd("Q"); s = head[p:p + n]; p += n; return s.decode("utf-8", "replace")
SZ = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
def rval(t):
    if t in SZ: return rd(SZ[t])
    if t == 8: return rstr()
    if t == 9:
        et, n = rd("I"), rd("Q"); return [rval(et) for _ in range(n)] if et == 8 or n < 64 else [rval(et) for _ in range(n)][:0]
    raise ValueError(t)
assert head[:4] == b"GGUF"; p = 4; ver = rd("I"); nt = rd("Q"); nkv = rd("Q")
align = 32
for _ in range(nkv):
    k = rstr(); t = rd("I"); v = rval(t)
    if k == "general.alignment": align = v
infos = []
for _ in range(nt):
    name = rstr(); nd = rd("I"); dims = [rd("Q") for _ in range(nd)]; typ = rd("I"); off = rd("Q")
    infos.append((name, dims, typ, off))
data0 = (p + align - 1) // align * align
BLK = {8: (32, 34), 0: (1, 4), 1: (1, 2)}   # Q8_0, F32, F16
idx = {}
for name, dims, typ, off in infos:
    if not pat.search(name): continue
    n = 1
    for d in dims: n *= d
    be, bb = BLK[typ]; size = n // be * bb
    data = rng(data0 + off, data0 + off + size)
    assert len(data) == size, (name, len(data), size)
    open(f"{out}/{name}.raw", "wb").write(data)
    idx[name] = {"type": typ, "dims": dims}
    print(name, dims, typ, size, flush=True)
json.dump(idx, open(f"{out}/index.json", "w"))
