# T4 controls: descriptive diagnosis

This is a description of the results in `docs/results/controls.md` (PR #31), made from the stored
records and verdict rows only. Nothing new was run. It proposes no change, and no rule, band,
config or verdict code has changed. Sources:
- verdict rows of the scored copies (`~/sbv-controls-logs/score`, written by sbv `7c9804c`);
- the control runs in `../sbv-main/runs` and the T3/T3r runs in `runs/`;
- the round-3 verdict files `runs/t3r-*/verdicts.jsonl`;
- the flip records `models/*.flip-blk11-attn_v-k*-s0.gguf.json`.

The verdict rules used below, from `src/sbv/verdict.py`:
- A pair is ANOMALOUS when `d > delta` or `mu > delta_mu`, where mu is the larger of the two
  sides' top-1 minus top-2 margins at the first divergence t*. Otherwise it is EXPECTED if the
  tokens diverge, and CONSISTENT if they don't.
- An EXPECTED pair becomes ANOMALOUS (reason `rate`) when its group's one-sided Fisher p is at
  most 0.01 divided by the number of tested groups in the call.

## 1. Fault sweep: 40 faults

Column definitions:
- **Byte offset:** the absolute offset in the slot file. It is the same on both backends.
- **Tokens vs twin:** the first generated token that differs from the no-fault twin `fault-none`
  for the same configuration; "logprobs only" means the tokens are equal and only the top-10
  log-probabilities differ.
- **Twin vs replay t\*:** where the healthy twin itself diverges from its state-free replay.
- **Stateful vs replay t\*:** the divergence the verdict judges.
- **Cal. prompts:** the round-4 `statecal4-p5` fitting prompts behind delta, behind delta_mu, and in
  the rate test.
- **Min p, 1 prompt:** the smallest p a one-prompt group can reach when that prompt diverges,
  (D + 1) / (P + 1), where D and P are the calibration's divergent and total prompts.

| Backend | K/V | Layer | FA | Byte offset | Tokens vs twin (first diff) | Twin vs replay t* | Stateful vs replay t* | d | delta | mu | delta_mu | Judged prompts in group | Cal. prompts (delta / mu / rate) | Cal. divergent | p | Min p, 1 prompt | Bonferroni threshold | Outcome |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CPU | K | 0 | off | 1897 | token 1 | 12 | 1 | 0.0181 | 0.4078 | 0.0144 | 0.2911 | 1 | 219 / 173 / 227 | 173 | 0.7632 | 0.7632 | 0.000476 (21 groups) | EXPECTED |
| CPU | K | 5 | off | 17317 | token 12 | 12 | none | 0.1845 | 0.4078 | – | 0.2911 | 1 | 219 / 173 / 227 | 173 | 1 | 0.7632 | 0.000476 (21 groups) | CONSISTENT |
| CPU | K | 11 | off | 35821 | token 1 | 12 | 1 | 0.0691 | 0.4078 | 0.0465 | 0.2911 | 1 | 219 / 173 / 227 | 173 | 0.7632 | 0.7632 | 0.000476 (21 groups) | EXPECTED |
| CPU | K | 16 | off | 51241 | token 1 | 12 | 1 | 0.0522 | 0.4078 | 0.0092 | 0.2911 | 1 | 219 / 173 / 227 | 173 | 0.7632 | 0.7632 | 0.000476 (21 groups) | EXPECTED |
| CPU | K | 21 | off | 66661 | logprobs only | 12 | 12 | 0.0622 | 0.4078 | 0.0672 | 0.2911 | 1 | 219 / 173 / 227 | 173 | 0.7632 | 0.7632 | 0.000476 (21 groups) | EXPECTED |
| CPU | K | 0 | on | 1897 | token 28 | 28 | none | 0.1194 | 0.3410 | – | 0.2565 | 1 | 222 / 161 / 229 | 161 | 1 | 0.7043 | 0.000476 (21 groups) | CONSISTENT |
| CPU | K | 5 | on | 17317 | token 1 | 28 | 1 | 0.0347 | 0.3410 | 0.0258 | 0.2565 | 1 | 222 / 161 / 229 | 161 | 0.7043 | 0.7043 | 0.000476 (21 groups) | EXPECTED |
| CPU | K | 11 | on | 35821 | token 1 | 28 | 1 | 0.0237 | 0.3410 | 0.0258 | 0.2565 | 1 | 222 / 161 / 229 | 161 | 0.7043 | 0.7043 | 0.000476 (21 groups) | EXPECTED |
| CPU | K | 16 | on | 51241 | token 1 | 28 | 1 | 0.0716 | 0.3410 | 0.0258 | 0.2565 | 1 | 222 / 161 / 229 | 161 | 0.7043 | 0.7043 | 0.000476 (21 groups) | EXPECTED |
| CPU | K | 21 | on | 66661 | logprobs only | 28 | 28 | 0.0798 | 0.3410 | 0.1192 | 0.2565 | 1 | 222 / 161 / 229 | 161 | 0.7043 | 0.7043 | 0.000476 (21 groups) | EXPECTED |
| CPU | V | 0 | off | 69745 | token 0 | 12 | 0 | – | 0.4078 | 1.1063 | 0.2911 | 1 | 219 / 173 / 227 | 173 | 0.7632 | 0.7632 | 0.000476 (21 groups) | ANOMALOUS |
| CPU | V | 5 | off | 85165 | token 0 | 12 | 0 | – | 0.4078 | 0.0574 | 0.2911 | 1 | 219 / 173 / 227 | 173 | 0.7632 | 0.7632 | 0.000476 (21 groups) | EXPECTED |
| CPU | V | 11 | off | 103669 | token 1 | 12 | 1 | 0.2191 | 0.4078 | 0.0172 | 0.2911 | 1 | 219 / 173 / 227 | 173 | 0.7632 | 0.7632 | 0.000476 (21 groups) | EXPECTED |
| CPU | V | 16 | off | 119089 | token 3 | 12 | 3 | 0.2182 | 0.4078 | 0.0666 | 0.2911 | 1 | 219 / 173 / 227 | 173 | 0.7632 | 0.7632 | 0.000476 (21 groups) | EXPECTED |
| CPU | V | 21 | off | 134509 | token 1 | 12 | 1 | 0.0670 | 0.4078 | 0.0166 | 0.2911 | 1 | 219 / 173 / 227 | 173 | 0.7632 | 0.7632 | 0.000476 (21 groups) | EXPECTED |
| CPU | V | 0 | on | 69745 | token 0 | 28 | 0 | – | 0.3410 | 0.6817 | 0.2565 | 1 | 222 / 161 / 229 | 161 | 0.7043 | 0.7043 | 0.000476 (21 groups) | ANOMALOUS |
| CPU | V | 5 | on | 85165 | token 1 | 28 | 1 | 0.0476 | 0.3410 | 0.0258 | 0.2565 | 1 | 222 / 161 / 229 | 161 | 0.7043 | 0.7043 | 0.000476 (21 groups) | EXPECTED |
| CPU | V | 11 | on | 103669 | token 1 | 28 | 1 | 0.1671 | 0.3410 | 0.1913 | 0.2565 | 1 | 222 / 161 / 229 | 161 | 0.7043 | 0.7043 | 0.000476 (21 groups) | EXPECTED |
| CPU | V | 16 | on | 119089 | token 1 | 28 | 1 | 0.0194 | 0.3410 | 0.0552 | 0.2565 | 1 | 222 / 161 / 229 | 161 | 0.7043 | 0.7043 | 0.000476 (21 groups) | EXPECTED |
| CPU | V | 21 | on | 134509 | logprobs only | 28 | 28 | 0.0721 | 0.3410 | 0.0363 | 0.2565 | 1 | 222 / 161 / 229 | 161 | 0.7043 | 0.7043 | 0.000476 (21 groups) | EXPECTED |
| CUDA | K | 0 | off | 1897 | logprobs only | 1 | 1 | 0.0090 | 0.1710 | 0.0146 | 0.2184 | 1 | 221 / 110 / 227 | 110 | 0.4868 | 0.4868 | 0.000476 (21 groups) | EXPECTED |
| CUDA | K | 5 | off | 17317 | logprobs only | 1 | 1 | 0.0238 | 0.1710 | 0.0255 | 0.2184 | 1 | 221 / 110 / 227 | 110 | 0.4868 | 0.4868 | 0.000476 (21 groups) | EXPECTED |
| CUDA | K | 11 | off | 35821 | logprobs only | 1 | 1 | 0.0177 | 0.1710 | 0.0146 | 0.2184 | 1 | 221 / 110 / 227 | 110 | 0.4868 | 0.4868 | 0.000476 (21 groups) | EXPECTED |
| CUDA | K | 16 | off | 51241 | logprobs only | 1 | 1 | 0.0264 | 0.1710 | 0.0287 | 0.2184 | 1 | 221 / 110 / 227 | 110 | 0.4868 | 0.4868 | 0.000476 (21 groups) | EXPECTED |
| CUDA | K | 21 | off | 66661 | logprobs only | 1 | 1 | 0.0236 | 0.1710 | 0.0348 | 0.2184 | 1 | 221 / 110 / 227 | 110 | 0.4868 | 0.4868 | 0.000476 (21 groups) | EXPECTED |
| CUDA | K | 0 | on | 1897 | token 1 | 1 | none | 0.0484 | 0.2255 | – | 0.1598 | 1 | 227 / 116 / 231 | 116 | 1 | 0.5043 | 0.000476 (21 groups) | CONSISTENT |
| CUDA | K | 5 | on | 17317 | token 1 | 1 | none | 0.0482 | 0.2255 | – | 0.1598 | 1 | 227 / 116 / 231 | 116 | 1 | 0.5043 | 0.000476 (21 groups) | CONSISTENT |
| CUDA | K | 11 | on | 35821 | token 1 | 1 | none | 0.0269 | 0.2255 | – | 0.1598 | 1 | 227 / 116 / 231 | 116 | 1 | 0.5043 | 0.000476 (21 groups) | CONSISTENT |
| CUDA | K | 16 | on | 51241 | token 1 | 1 | none | 0.0574 | 0.2255 | – | 0.1598 | 1 | 227 / 116 / 231 | 116 | 1 | 0.5043 | 0.000476 (21 groups) | CONSISTENT |
| CUDA | K | 21 | on | 66661 | token 1 | 1 | none | 0.0595 | 0.2255 | – | 0.1598 | 1 | 227 / 116 / 231 | 116 | 1 | 0.5043 | 0.000476 (21 groups) | CONSISTENT |
| CUDA | V | 0 | off | 69745 | token 0 | 1 | 0 | – | 0.1710 | 1.2721 | 0.2184 | 1 | 221 / 110 / 227 | 110 | 0.4868 | 0.4868 | 0.000476 (21 groups) | ANOMALOUS |
| CUDA | V | 5 | off | 85165 | token 1 | 1 | 61 | 0.0925 | 0.1710 | 0.0912 | 0.2184 | 1 | 221 / 110 / 227 | 110 | 0.4868 | 0.4868 | 0.000476 (21 groups) | EXPECTED |
| CUDA | V | 11 | off | 103669 | token 1 | 1 | 28 | 0.2547 | 0.1710 | 0.1082 | 0.2184 | 1 | 221 / 110 / 227 | 110 | 0.4868 | 0.4868 | 0.000476 (21 groups) | ANOMALOUS |
| CUDA | V | 16 | off | 119089 | token 1 | 1 | 1 | 0.0982 | 0.1710 | 0.1937 | 0.2184 | 1 | 221 / 110 / 227 | 110 | 0.4868 | 0.4868 | 0.000476 (21 groups) | EXPECTED |
| CUDA | V | 21 | off | 134509 | logprobs only | 1 | 1 | 0.0384 | 0.1710 | 0.0146 | 0.2184 | 1 | 221 / 110 / 227 | 110 | 0.4868 | 0.4868 | 0.000476 (21 groups) | EXPECTED |
| CUDA | V | 0 | on | 69745 | token 0 | 1 | 0 | – | 0.2255 | 0.6498 | 0.1598 | 1 | 227 / 116 / 231 | 116 | 0.5043 | 0.5043 | 0.000476 (21 groups) | ANOMALOUS |
| CUDA | V | 5 | on | 85165 | token 1 | 1 | none | 0.1043 | 0.2255 | – | 0.1598 | 1 | 227 / 116 / 231 | 116 | 1 | 0.5043 | 0.000476 (21 groups) | CONSISTENT |
| CUDA | V | 11 | on | 103669 | token 1 | 1 | none | 0.2649 | 0.2255 | – | 0.1598 | 1 | 227 / 116 / 231 | 116 | 1 | 0.5043 | 0.000476 (21 groups) | ANOMALOUS |
| CUDA | V | 16 | on | 119089 | logprobs only | 1 | 1 | 0.0569 | 0.2255 | 0.0340 | 0.1598 | 1 | 227 / 116 / 231 | 116 | 0.5043 | 0.5043 | 0.000476 (21 groups) | EXPECTED |
| CUDA | V | 21 | on | 134509 | token 1 | 1 | none | 0.0567 | 0.2255 | – | 0.1598 | 1 | 227 / 116 / 231 | 116 | 1 | 0.5043 | 0.000476 (21 groups) | CONSISTENT |

Detected (6):
- `V l0` on both backends and both FA settings: the tokens diverge at token 0 with mu 1.1063,
  0.6817, 1.2721 and 0.6498, all above delta_mu.
- `V l11` on CUDA:
  - FA off: d 0.2547 > delta 0.1710;
  - FA on: d 0.2649 > delta 0.2255 with no token divergence, a log-prob-only exceedance.

Why the 34 missed faults scored as they did, one line per finding:
- **EXPECTED, 25 faults** (CPU 16, CUDA 9): the stateful turn diverges from its replay, but d and
  mu stay inside the maximum bands. On CPU, d is at most 0.2191 against delta 0.4078 (FA off) and
  0.1671 against 0.3410 (FA on). On CUDA, the largest values are d 0.0982 against 0.1710 and mu
  0.1937 against 0.2184 (FA off).
- **CONSISTENT, 9 faults** (CPU: K l5 off and K l0 on; CUDA: K at all 5 layers FA on, V l5 on and
  V l21 on): the faulted output has the same tokens as the state-free replay, and d ≤ delta. The
  healthy twin is what differs from the replay: at token 12 or 28 on CPU and token 1 on CUDA.
  So these faults moved the stateful output away from the twin and onto the replay's tokens.
- **Log-prob-only faults, 10 of the missed** (CPU K l21 off and on, V l21 on; CUDA K off at all
  5 layers, V l21 off, V l16 on): their tokens equal the twin's. The t* the verdict sees is the
  twin's own healthy divergence point (12 or 28 on CPU, 1 on CUDA), so the fault adds no token
  divergence. All 10 are EXPECTED, so they also count among the 25 above.
- **Rate test:** every fault is its own group (probe = case id, one config, one turn), so each group
  holds 1 judged prompt. With the calibration's divergence counts (110–173 of 227–231 prompts),
  a divergent prompt gives p = 0.4868–0.7632; a non-divergent one gives p = 1. The threshold is
  0.01 / 21 = 0.000476. Even a calibration with no divergent prompt would give
  1 / (P + 1) ≥ 1 / 232 = 0.0043. **A one-prompt group can never reach the threshold.**

## 2. Bit flips

The flipped tensor is `blk.11.attn_v.weight` (Q4_K), data bytes 197412224–197707135 (294912
bytes), seed 0, source SHA-256 `9fecc3b3…`.
- k = 1 flips byte 197614203, bit 3 (SHA-256 after: `77b59ae8…`).
- k = 8 flips (byte:bit) 197614203:3, 197632724:5, 197433449:3, 197547970:7, 197680279:1,
  197666990:0, 197624526:0, 197571247:1 (`c760ad34…`).
- k = 64 starts with the same 8 flips (`0b392a8e…`). All 64
  offsets are in `models/tinyllama-1.1b-chat-v1.0.Q4_K_M.flip-blk11-attn_v-k64-s0.gguf.json`
  and listed below.

Column definitions:
- **Prompts diverged:** the tokens differ from the original model's (of 48).
- **Judged:** the pairs left after the early-EOS exclusion.
- **r0:** the divergence rate of the calibration `t4-calib-p1-<b>` (its fitting half, pooled
  ubatch_size contrasts, a prompt counted divergent if any contrast diverges).
- **Min divergent for p ≤ 0.01:** how many of the judged prompts would have to diverge.

Each comparison is one group, so its threshold is 0.01.

| Backend | k | Prompts diverged (of 48) | Judged | Judged divergent | r0 (divergent / prompts) | Rate-test p | Min divergent for p ≤ 0.01 | delta (prompts) | max d | d > delta | delta_mu (samples) | max mu | mu > delta_mu | Outcomes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CPU | 1 | 35 | 46 | 33 | 0.792 (19 / 24) | 0.8317 | 46 of 46 | 0.2373 (24) | 0.1833 | 0 | 0.8501 (57) | 0.1876 | 0 | CONSISTENT 13, EXPECTED 33 |
| CPU | 8 | 37 | 47 | 36 | 0.792 (19 / 24) | 0.7021 | 47 of 47 | 0.2373 (24) | 0.1763 | 0 | 0.8501 (57) | 0.1819 | 0 | CONSISTENT 11, EXPECTED 36 |
| CPU | 64 | 39 | 47 | 38 | 0.792 (19 / 24) | 0.5496 | 47 of 47 | 0.2373 (24) | 0.2341 | 0 | 0.8501 (57) | 0.1924 | 0 | CONSISTENT 9, EXPECTED 38 |
| CUDA | 1 | 24 | 48 | 24 | 0.708 (17 / 24) | 0.9748 | 46 of 48 | 0.1109 (24) | 0.0903 | 0 | 0.1507 (71) | 0.0993 | 0 | CONSISTENT 24, EXPECTED 24 |
| CUDA | 8 | 29 | 47 | 28 | 0.708 (17 / 24) | 0.8841 | 45 of 47 | 0.1109 (24) | 0.0966 | 0 | 0.1507 (71) | 0.1008 | 0 | CONSISTENT 19, EXPECTED 28 |
| CUDA | 64 | 30 | 47 | 29 | 0.708 (17 / 24) | 0.8473 | 45 of 47 | 0.1109 (24) | 0.1985 | 2 | 0.1507 (71) | 0.1282 | 0 | ANOMALOUS 2, CONSISTENT 18, EXPECTED 27 |

How the numbers give 0 detections in 5 of 6 comparisons, and 2 in the sixth:
- **Rate:** the flipped models diverge on 50–81% of the judged prompts, while the calibration's
  pooled ubatch_size contrasts diverge on 79.2% (CPU) and 70.8% (CUDA) of theirs. The judged rate
  is never above the calibration rate by enough, so p = 0.55–0.97.
  - p ≤ 0.01 would need every judged prompt to diverge on CPU, and 45–46 of 47–48 on CUDA.
- **Bands:**
  - CPU: max d 0.1763–0.2341 against delta 0.2373, and max mu 0.1819–0.1924 against
    delta_mu 0.8501.
  - CUDA: max d is below delta 0.1109 for k = 1 and 8. For k = 64 it exceeds delta on 2
    prompts: `cal-046-sourdough` d 0.1985 and `cal-123-bread` d 0.1290. Max mu ≤ 0.1282
    against delta_mu 0.1507.
- **Prompts:** the 48 bit-flip prompts are `t4-calib-p1-<b>`'s own 48 prompts (the configs copy its
  cases), so the 24 fitting prompts that set delta, delta_mu and r0 are among the judged ones.

The k = 64 offsets (byte:bit), in draw order:
  197614203:3, 197632724:5, 197433449:3, 197547970:7, 197680279:1, 197666990:0, 197624526:0, 197571247:1
  197662098:0, 197599944:7, 197526750:7, 197676825:2, 197485243:4, 197559988:1, 197485491:0, 197461942:5
  197543561:3, 197691440:5, 197489274:0, 197574830:5, 197464004:3, 197450886:2, 197585342:3, 197659762:6
  197705727:4, 197465020:3, 197597712:4, 197639855:0, 197578002:1, 197519429:1, 197701905:4, 197662314:4
  197644322:6, 197685563:3, 197548796:7, 197444876:3, 197699900:3, 197419585:7, 197461125:2, 197621322:3
  197412823:1, 197671000:7, 197586882:6, 197540103:4, 197582724:5, 197445245:7, 197512398:1, 197528460:5
  197537327:3, 197486932:0, 197696907:0, 197647089:0, 197460047:3, 197454400:6, 197580024:6, 197678531:1
  197668751:1, 197469401:5, 197570268:7, 197701246:6, 197564839:2, 197477660:6, 197699240:5, 197586681:0

## 3. Repeats: the 3 distinct ANOMALOUS cross pairs

All three are the first turn (turn 0, n_predict 8) of `p1-chat`. They are judged against the
state-free short calibrations: `t4-calib-short-p1-cuda` and `t4-calib-short-p4-cpu`, both PASS in
the check.

| Pair | Config A | Config B | t* | d | delta | mu | delta_mu (samples) | Flag |
|---|---|---|---|---|---|---|---|---|
| CUDA, T3/T3r P1 | `865f281746d9f9f8`: FA off, f16/f16, ubatch 512 | `008b5f9504ccd1c2`: FA on, f16/f16, ubatch 512 | none | 0.1314 | 0.1281 (24 prompts) | – | uncalibrated (16 samples) | d > delta, log-prob only |
| CPU, T3/T3r P4 | `35c1e85887a7c6f7`: FA on, K f16, V f16 | `7b9c4f0bbdacfccd`: FA on, K f16, V q8_0 | 0 | – | 0.2991 (24) | 0.2641 | 0.2522 (46) | mu > delta_mu |
| CPU, T3/T3r P4 | `35c1e85887a7c6f7`: FA on, K f16, V f16 | `ac7b5eea6c26396f`: FA on, K q8_0, V q8_0 | 0 | – | 0.2587 (23) | 0.3726 | 0.2209 (26) | mu > delta_mu |

Earlier records:
- **Round 3:** all three pairs are ANOMALOUS in the recorded round-3 files
  `runs/t3r-p1-cuda-{a,b}/verdicts.jsonl` and `runs/t3r-p4-cpu-{a,b}/verdicts.jsonl`, with the same
  d, mu and delta_mu. Only delta differs on two of them: 0.1163 (P1 CUDA) and 0.2233 (P4 V q8_0)
  in round 3, against 0.1281 and 0.2991 now. The two round-3-era backups in
  `~/sbv-verdict-backups/{v3,r3v}` (written 2026-12-19, exact provenance unverified) give the same
  rows. The T3 (not T3r) runs have no earlier verdict file.
- **Round 2:** no per-pair verdict records for these pairs were found in `runs/`, in `docs/` or in
  `~/sbv-verdict-backups`. The documented round-2 results are held-out rates and H2 replay counts
  (D23), not per-pair T3 verdicts.

## 4. T3 payload fault: effective in T3, ineffective in T3r

- **Where the fault lands:** offset −1 is the last byte of the slot file. The file holds 13 cells:
  a 260-byte header, then 44 sections of 12 + 512·13 = 6668 bytes, the K sections of the 22
  layers followed by their V sections, with nothing after them. This was parsed on the `p5-erase`
  slot files: the last section starts at 286984 with header (1, 2, 256), the transposed V of
  FA off, or (1, 512, 0) with FA on.
  - So the byte is the high byte of the last f16 of layer 21's V: dimension 255 of **cell 12**,
    with FA off (stored transposed) and with FA on alike.
  - Cell 12 holds position 12. Cells 0–5 are the 6 prompt tokens and cells 6–12 the first 7 of the
    8 generated tokens; the 8th was never evaluated.
- **T3** (`t3-p1-<b>-{a,b}`, configs without `reply`): the turn-1 prompt extends the turn-0
  prompt plus its generated tokens. All 13 cells match (`cache_n` 13, `prompt_n` 9), so cell 12 is
  reused and read.
  - The output differs from `p5-erase` in every top-10 log-probability, from token 0 on (64 of 64).
  - The tokens differ at token 47 (CPU FA off), at token 0 (both CUDA configs), and nowhere on CPU
    FA on.
- **T3r** (`t3r-p1-<b>-{a,b}`, configs with `reply`): the turn-1 prompt carries the written
  reply in place of the generated tokens. It matches the cache for the 6 prompt cells only
  (`cache_n` 6, `prompt_n` 40), so cells 6–12 are computed again and the corrupted cell 12 is never
  read. The output is identical to `p5-erase`: tokens and all 64 log-probability rows.
