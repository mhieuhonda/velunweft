"""Per-token KV traffic and arithmetic for the reference widths.

This is accounting from the formulas in docs/serving.md, not a measurement.
Every round is charged for its own reads (no on-chip reuse), so the byte
columns are upper bounds for a straightforward kernel.

    python tools/cost_model.py
"""

from math import ceil

D, D_KV, L, M_S, M_R, VOCAB = 768, 256, 4, 2048, 1536, 32768
B = 2                      # bytes per BF16 cache scalar
S, PACKET, R = 64, 256, 4
WINDOW = 512               # writer window of the candidate, untested
D_IDX, B_IDX = 32, 1       # index code per token, int8, untested
H_Q, D_HEAD = 12, 64
MEM = H_Q * D_HEAD * D_HEAD * B   # delta-rule state of one memory layer

KIB, MIB = 1024, 1024 ** 2


def stem_linear():
    return 2 * L * (2 * D * D + 2 * D * D_KV + 3 * D * M_S)


def refiner_linear():
    return 2 * R * (2 * D * D + 3 * D * M_R)


def costs(design, T):
    packet = 2 * PACKET * D_KV * B
    summaries = (T // S) * D_KV * B
    index = T * D_IDX * B_IDX
    token = "token index" in design
    b_bank = 1 if "int8 bank" in design else B
    if design.startswith("v0.1"):
        persist = 2 * L * T * D_KV * B + summaries
        stem_read = 2 * L * T * D_KV * B
        stem_attn = 4 * L * D * T
    else:
        w = min(WINDOW, T)
        persist = 2 * T * D_KV * b_bank + 2 * L * w * D_KV * B
        persist += index if token else summaries
        stem_read = 2 * L * w * D_KV * B
        stem_attn = 4 * L * D * w
    if design == "v0.1 fixed packet":
        scan, scan_flops = summaries, 2 * (T // S) * D_KV
        packets = R * packet
    elif token:
        scan, scan_flops = R * index, R * 2 * T * D_IDX
        packets = R * packet
    else:
        scan, scan_flops = R * summaries, R * 2 * (T // S) * D_KV
        packets = R * packet
    if not design.startswith("v0.1"):
        packets = packets * b_bank // B
    flops = (stem_attn + 4 * R * PACKET * D + scan_flops + stem_linear()
             + refiner_linear() + 2 * VOCAB * D)
    if not design.startswith("v0.1"):
        flops += 2 * 2 * D * D_KV           # separate bank projection
    rd = stem_read + scan + packets
    if "memory" in design:
        persist += MEM
        rd += 2 * MEM                       # read and write back every token
        flops += 4 * 2 * D * D + 6 * H_Q * D_HEAD * D_HEAD
    return persist, rd, flops


def size(x):
    if x >= 1024 * MIB:
        return f"{x / 1024 / MIB:.2f} GiB"
    return f"{x / MIB:.1f} MiB" if x >= MIB else f"{x / KIB:.0f} KiB"


def main():
    designs = ["v0.1 fixed packet", "v0.1 reselect", "local + block means",
               "local + token index", "local + token index + memory",
               "local + token index + memory + int8 bank"]
    for T in (8_192, 32_768, 131_072, 1_048_576):
        print(f"\nT = {T:,}\n")
        print("| Design | Kept per sequence | KV and index read per token | MFLOP per token |")
        print("| --- | ---: | ---: | ---: |")
        for name in designs:
            p, rd, f = costs(name, T)
            print(f"| {name} | {size(p)} | {size(rd)} | {ceil(f / 1e6)} |")


if __name__ == "__main__":
    main()
