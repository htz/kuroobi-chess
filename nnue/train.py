# NNUE training (requires a GPU: PyTorch MPS)
# Usage: python3 train.py --data '<training-data>.rec' --hidden 64 --epochs 30 --out net.bin
# Input: 68-byte records written by evalconv (board 64, side to move 1, score i16 from the side to move,
#        game result 1: 1 loss, 2 draw, 3 win for the side to move, 0 if unknown)
# Architecture: features (color x piece x square = 768, seen from each side) -> hidden (own and opponent perspective)
#               -> SCReLU -> output (8 buckets by the number of pieces)
#               With --king-mirror each side's inputs are mirrored left-right while its own king is on files e-h
# --hidden must match H in the engine's nnue.rs
import argparse, glob, math, struct, time
import torch
import torch.nn as nn

REC = 68
NF = 2 * 6 * 64
BUCKETS = 8
SCALE = 400                        # scale for converting a score in centipawns to a win rate
# KNQ2 scales: input layer x QA, SCReLU value a = clamp(x, 0, 1)^2 x AS, output layer weights x QB
QA, AS, QB = 1024, 8192, 512

# King buckets by the square of a side's own king, seen from that side and mirrored to files a-d: [rank][file]
KING_BUCKETS = {
    1: [[0] * 4] * 8,
    2: [[0] * 4] + [[1] * 4] * 7,
    4: [[0, 0, 1, 1], [2] * 4] + [[3] * 4] * 6,
}

class Net(nn.Module):
    def __init__(self, hidden, kb=1):
        super().__init__()
        # with king buckets, one more block of inputs is shared by all buckets (folded into each bucket on export)
        self.kb = kb
        self.ft = nn.Linear(NF * (kb + 1 if kb > 1 else 1), hidden)
        self.out = nn.Linear(2 * hidden, BUCKETS)
        nn.init.uniform_(self.ft.weight, -0.05, 0.05)
        nn.init.zeros_(self.ft.bias)
    def forward(self, x_us, x_them, bucket):
        a = torch.cat([self.ft(x_us), self.ft(x_them)], dim=1).clamp(0, 1)
        o = self.out(a * a)
        return o.gather(1, bucket[:, None]).squeeze(1)

KING = 6

def features(rec, dev, mirror, king_mirror=False, kb=1):
    """Records (B,68) uint8 -> multi-hot for own and opponent perspective, bucket, score"""
    B = rec.shape[0]
    board = rec[:, :64].long()
    if mirror:
        board = board.view(B, 8, 8).flip(2).reshape(B, 64)   # mirror left-right (file = square % 8)
    stm = rec[:, 64].long()
    typ = board & 7
    col = board >> 3
    sq = torch.arange(64, device=dev)[None, :].expand(B, 64)
    xs = []
    for p in range(2):                                        # p = perspective color; black sees the board upside down
        psq = sq if p == 0 else sq ^ 56
        if king_mirror:
            # each side sees the board mirrored left-right while its own king is on files e-h
            ksq = ((typ == KING) & (col == p)).int().argmax(1)
            psq = psq ^ (7 * (ksq % 8 >= 4).long())[:, None]
        idx = ((col ^ p) * 6 + (typ - 1)) * 64 + psq
        n_in = NF * (kb + 1 if kb > 1 else 1)
        if kb > 1:
            kp = ksq if p == 0 else ksq ^ 56
            kf = kp % 8
            kf = torch.where(kf >= 4, 7 - kf, kf)
            table = torch.tensor(KING_BUCKETS[kb], device=dev).reshape(-1)
            kbucket = table[(kp // 8) * 4 + kf]
            shared = torch.where(typ > 0, idx + NF * kb, torch.full_like(idx, n_in))
            idx = idx + NF * kbucket[:, None]
        idx = torch.where(typ > 0, idx, torch.full_like(idx, n_in))   # empty squares go to the dump column (last)
        x = torch.zeros(B, n_in + 1, device=dev)
        x.scatter_(1, idx, 1.0)
        if kb > 1:
            x.scatter_(1, shared, 1.0)
        xs.append(x[:, :n_in])
    us = torch.where(stm[:, None] == 0, xs[0], xs[1])
    them = torch.where(stm[:, None] == 0, xs[1], xs[0])
    bucket = (((typ > 0).sum(1) - 2) // 4).clamp(0, BUCKETS - 1)
    score = (rec[:, 65].to(torch.int32) | (rec[:, 66].to(torch.int32) << 8))
    score = torch.where(score >= 32768, score - 65536, score).float()
    return us, them, bucket, score

def load_data(pattern):
    """Read the training data via mmap (one file), or concatenate several into memory"""
    import mmap, warnings
    files = sorted(glob.glob(pattern))
    assert files, 'no training data'
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')   # warning about a read-only buffer (harmless, nothing is written)
        parts = []
        for path in files:
            f = open(path, 'rb')
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            parts.append(torch.frombuffer(mm, dtype=torch.uint8)[:len(mm) // REC * REC].view(-1, REC))
        return parts[0] if len(parts) == 1 else torch.cat(parts)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--hidden', type=int, default=64)
    ap.add_argument('--epochs', type=int, default=30, help='0 with --init only prints the validation table')
    ap.add_argument('--batch', type=int, default=16384)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--max-score', type=int, default=3000, help='leave out positions whose score is larger than this (centipawns)')
    ap.add_argument('--limit', type=int, help='use only the first N records')
    ap.add_argument('--out', default='net.bin')
    ap.add_argument('--init', help='weights to resume from (the .pt saved alongside the export, or KNQ2)')
    ap.add_argument('--king-mirror', action='store_true', help='mirror each side\'s inputs by the file of its own king')
    ap.add_argument('--king-buckets', type=int, default=1, choices=sorted(KING_BUCKETS), help='separate input weights by the square of the own king (needs --king-mirror)')
    ap.add_argument('--result-weight', type=float, default=0.0, help='share of the game result in the target, for records that carry one (byte 67: 1 loss, 2 draw, 3 win)')
    ap.add_argument('--warmup', type=float, default=0.05, help='fraction of steps for learning-rate warmup')
    args = ap.parse_args()
    assert torch.backends.mps.is_available(), 'GPU (MPS) not available'
    dev = torch.device('mps')
    data = load_data(args.data)
    if args.limit:
        data = data[:args.limit]
    n = data.shape[0]
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(1))
    n_val = max(1, min(n // 50, 200_000))
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    print(f'positions {n:,} (train {len(train_idx):,} / val {n_val:,})  hidden {args.hidden}', flush=True)
    assert args.king_buckets == 1 or args.king_mirror
    net = Net(args.hidden, args.king_buckets)
    if args.init:
        load(net, args.init, args.hidden)
    net = net.to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    steps = max(1, args.epochs * math.ceil(len(train_idx) / args.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=args.warmup)

    def loss_of(rec, mirror):
        us, them, bucket, score = features(rec.to(dev), dev, mirror, args.king_mirror, args.king_buckets)
        keep = (score.abs() <= args.max_score).float()
        pred = torch.sigmoid(net(us, them, bucket))
        target = torch.sigmoid(score / SCALE)
        if args.result_weight:
            res = rec[:, 67].to(dev).float()
            lam = args.result_weight * (res > 0).float()
            target = (1 - lam) * target + lam * (res - 1) / 2
        return (((pred - target) ** 2) * keep).sum() / keep.sum().clamp(min=1)

    def val_loss():
        net.eval()
        with torch.no_grad():
            return sum(loss_of(data[val_idx[i:i + 65536]], False).item() * len(val_idx[i:i + 65536]) for i in range(0, n_val, 65536)) / n_val

    def val_table():
        """Validation loss by output bucket (number of pieces), so that a change is seen where it happens"""
        net.eval()
        tot = torch.zeros(BUCKETS); cnt = torch.zeros(BUCKETS)
        with torch.no_grad():
            for i in range(0, n_val, 65536):
                us, them, bucket, score = features(data[val_idx[i:i + 65536]].to(dev), dev, False, args.king_mirror, args.king_buckets)
                keep = (score.abs() <= args.max_score).float()
                err = ((torch.sigmoid(net(us, them, bucket)) - torch.sigmoid(score / SCALE)) ** 2) * keep
                tot.index_add_(0, bucket.cpu(), err.cpu()); cnt.index_add_(0, bucket.cpu(), keep.cpu())
        print('pieces   positions   val', flush=True)
        for k in range(BUCKETS):
            lo, hi = 2 + 4 * k, (5 + 4 * k if k < BUCKETS - 1 else 32)
            print(f'{lo:2}-{hi:2}  {int(cnt[k]):10,}   {(tot[k] / cnt[k].clamp(min=1)).item():.6f}', flush=True)
        print(f'all    {int(cnt.sum()):10,}   {(tot.sum() / cnt.sum()).item():.6f}', flush=True)

    if args.init:
        print(f'val of loaded weights {val_loss():.6f}', flush=True)
        val_table()
    for ep in range(args.epochs):
        t0 = time.time()
        net.train()
        tot, cnt = 0.0, 0
        order = train_idx[torch.randperm(len(train_idx))]
        for i in range(0, len(order), args.batch):
            rec = data[order[i:i + args.batch]]
            loss = loss_of(rec, mirror=bool(torch.rand(1) < 0.5))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                # keep within the exported output-weight range (+-1014 = 1.98 * QB)
                net.out.weight.clamp_(-1.98, 1.98)
            tot += loss.item() * len(rec); cnt += len(rec)
        vl = val_loss()
        print(f'epoch {ep + 1}/{args.epochs}  train {tot / cnt:.6f}  val {vl:.6f}  {time.time() - t0:.0f} s', flush=True)
        export(net, args.out, args.hidden, args.king_mirror)
    if args.epochs:
        val_table()

def export(net, path, hidden, king_mirror=False):
    """Quantize and export (format KNQ2): header (magic, hidden, NF, BUCKETS, 1, 2, king mirror flag) / input weights i16 [NF][hidden] (x QA)
    / biases i16 [hidden] / output weights i16 [BUCKETS][2*hidden] (x QB) / output biases i32 [BUCKETS] (x AS * QB).
    Float weights are also saved to path + '.pt' (resume training from there)"""
    torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, path + '.pt')
    w = net.ft.weight.detach().cpu().t()                                                         # [inputs][hidden]
    if net.kb > 1:
        w = (w[:NF * net.kb].view(net.kb, NF, hidden) + w[NF * net.kb:][None]).reshape(NF * net.kb, hidden)
    w = (w * QA).round().clamp(-32767, 32767).to(torch.int16)                                    # [king buckets * NF][hidden]
    b = (net.ft.bias.detach().cpu() * QA).round().clamp(-32767, 32767).to(torch.int16)
    ow = (net.out.weight.detach().cpu() * QB).round().clamp(-1014, 1014).to(torch.int16)       # [BUCKETS][2*hidden]
    ob = (net.out.bias.detach().cpu() * AS * QB).round().to(torch.int32)
    with open(path, 'wb') as f:
        f.write(struct.pack('<4sIIIIII4x', b'KNQ2', hidden, NF, BUCKETS, net.kb, 2, int(king_mirror)))
        for t in (w, b, ow, ob):
            f.write(struct.pack('<%d%s' % (t.numel(), 'h' if t.dtype == torch.int16 else 'i'), *t.reshape(-1).tolist()))

def load(net, path, hidden):
    """Load weights: .pt as floats, KNQ2 dequantized"""
    if path.endswith('.pt'):
        net.load_state_dict(torch.load(path, map_location='cpu'))
        return
    raw = open(path, 'rb').read()
    magic, h, nf, nb, kb, wb = struct.unpack_from('<4sIIIII', raw)
    assert magic == b'KNQ2' and h == hidden and nf == NF and nb == BUCKETS and kb == 1 and wb == 2, 'weight shape mismatch'
    o = 32
    def take(code, n):
        nonlocal o
        a = struct.unpack_from('<%d%s' % (n, code), raw, o); o += struct.calcsize('<%d%s' % (n, code))
        return torch.tensor(a, dtype=torch.float32)
    w = take('h', NF * hidden).view(NF, hidden)
    b = take('h', hidden)
    ow = take('h', BUCKETS * 2 * hidden).view(BUCKETS, 2 * hidden)
    ob = take('i', BUCKETS)
    assert o == len(raw)
    with torch.no_grad():
        net.ft.weight.copy_(w.t() / QA)
        net.ft.bias.copy_(b / QA)
        net.out.weight.copy_(ow / QB)
        net.out.bias.copy_(ob / (AS * QB))

if __name__ == '__main__':
    main()
