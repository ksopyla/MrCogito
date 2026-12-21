"""Time Muon's Newton-Schulz iteration on the 0.5B's matrix shapes (40 layers), float32 vs TF32 matmuls (2026-12-21)."""
import time, torch, os, sys
sys.path.insert(0, os.getcwd())
import nn.muon as mu
shapes = [(2816, 1024)] * 3 + [(1024, 1024)] * 2 + [(1024, 64), (1024, 64)]   # one layer: FFN gate/up/down, q/o, k/v
mats = [torch.randn(*s, device="cuda") for s in shapes for _ in range(40)]
for prec in ("highest", "high"):
    mu._NS_MATMUL_PRECISION = prec
    for g in mats[:20]: mu.zeropower_via_newtonschulz5(g)
    torch.cuda.synchronize(); t = time.perf_counter()
    outs = [mu.zeropower_via_newtonschulz5(g) for g in mats]
    torch.cuda.synchronize(); dt = time.perf_counter() - t
    print(prec, "seconds for 40 layers of matrices:", round(dt, 3))
    if prec == "highest": ref = outs
    else: print("max rel diff vs fp32:", max(float((a - b).norm() / b.norm()) for a, b in zip(outs, ref)))
