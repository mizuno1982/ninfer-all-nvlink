# V100 SXM2 NVLink P2P qualification for NInfer

[中文说明](README.zh-CN.md)

This is the layer that makes NInfer's tensor-parallel exchange use the NVLink between two
Tesla V100-SXM2 cards, and say so.

It is kept as a patch over `ninfer-all` rather than as a fork, so an update of `ninfer-all`
can take it: apply the patch onto the new commit, settle whatever it cannot merge, and build.
The project has no runtime plugin mechanism, and this keeps the delta small enough to carry:
one new core module, eight edited files, one new test.

## Use it

```bash
git clone https://github.com/mizuno1982/ninfer-all-nvlink.git
cd ninfer-all-nvlink
git clone https://github.com/iamwavecut/ninfer-all.git
NINFER_ALL_SRC=$PWD/../ninfer-all ./apply-and-build.sh
```

That applies the overlay onto the NInfer checkout beside it and builds the `sm_70` image
`ninfer-all:sm70`. Run it on a machine with two V100-SXM2 cards and the engine says which
fabric it uses:

```
INFO  engine | peer access: every pair of devices reads peer memory over NVLink: 6 active NVLinks (NVLink 2)
```

## What it does

NInfer already opened a peer path between the cards, but it could not say which fabric that
path crossed, and it refused the pair outright whenever the host's IOMMU translated the cards'
DMA -- including on a host where the two cards are joined by an active NVLink, whose traffic
never enters the host IOMMU at all.

The layer:

- **qualifies the link from the driver's own state.** NVML is loaded at run time and the links
  that are enabled and the card each one reaches are read from it, so the answer is the mesh
  the driver reports rather than an advertised capability bit (`src/core/nvlink_mesh.h`).
- **lifts the IOMMU refusal for a pair joined by NVLink.** The IOMMU group is the card's PCIe
  path; an NVLink is a device-internal fabric. A pair whose traffic runs over NVLink is not
  subject to a domain that translates PCIe DMA. The GeForce BAR1 rule is not lifted: the
  driver's peer mapping covers the card's BAR1 whatever the link between the cards is.
- **names the route at startup.** `peer access: every pair of devices reads peer memory over
  NVLink: 6 active NVLinks (NVLink 2)` on a V100 SXM2 pair; `... over PCIe: no active NVLink
  between every pair of cards` on cards without one. NVML is optional: a host without it keeps
  the conservative answer.

Verified on two Tesla V100-SXM2-16GB cards (`nvidia-smi nvlink -s` reports six links per card at
25.781 GB/s each), with the layer applied and the `70` build:

```
INFO  engine | peer access: every pair of devices reads peer memory over NVLink: 6 active NVLinks (NVLink 2)
INFO  engine | tensor-parallel exchange, 2 ranks, measured at startup: peer-write words to 32 KiB
      (4.7 us), peer-read whole to 2.38 MiB (29.0 us), peer-read scatter to 25 MiB (174.1 us)
```

The exchange's own measurement is the confirmation that the bytes cross the link: 25 MiB in
174.1 us is 150 GB/s, and the same exchange staged through host memory takes 3191 us (8.2 GB/s).
PCIe 3.0 x16 tops out near 12.5 GB/s per direction, so the traffic cannot be on the host bus.

## Prefill on two V100-SXM2 cards

Measured on the target pair, a QUASAR NVFP4 27B over two cards with int8 KV, cold prompt, no
cache reuse, one request:

| `--prefill-chunk` | 14,881-token prompt | 81,121-token prompt |
|---|---:|---:|
| 1,024 (the default) | 932 tok/s | 666 tok/s |
| 2,560 | 1,123 tok/s | 811 tok/s |
| 5,120 | 1,367 tok/s | 991 tok/s |
| 8,192 | does not fit: the workspace reservation exceeds what is free after the weights on a 16 GB card | |

**Use `--prefill-chunk 5120` for this model on these cards.** It is +49% over the default at the
81,121-token prompt. The reason is the per-chunk cost: Volta has no FP4 or FP8 tensor cores, so
each chunk dequantizes its weight slab to FP16 before the tensor cores multiply it, and a bigger
chunk amortizes that over more tokens. This is the same lever the sibling fork pulled in its
v0.2.2 release, where a single V100's 85,000-token cold prefill went from 374.5 to 939.0 tok/s by
moving from 128-token to 1,280-token chunks.

The FP16 weight slab follows the sibling's band size (48 MiB instead of 32 MiB), which is worth
+2.6% at the 81,121-token prompt (991 against 965 tok/s).

The link is not what limits the prefill. The exchange carries 52 MB per row-parallel projection,
which is 6.7 GB over a 1920-token chunk: 45 ms over NVLink at 150 GB/s, and 817 ms staged through
host memory at 8.2 GB/s. That is 3.6% of the chunk against PCIe's ceiling, and the pair already
runs over NVLink.


It does not change the tensor-parallel transport itself. Measured on two V100-SXM2-16GB cards
with the Bonsai 2 27B artifact, the exchange over the peer path and the same exchange staged
through host memory differ by 9.6% end to end, although the largest exchange is 18 times
faster over the link (174 us against 3191 us). The route is not what limits NInfer's decode
rate on this pair; see the report that came with this layer.

## The metrics a dashboard reads

The server answers `GET /metrics` in the Prometheus text format, on the serving port and on
`--stats-port`. The rates come from the Engine's live counters, so they advance during a long
request rather than jumping at its completion:

| series | meaning |
|---|---|
| `llamacpp:prompt_tokens_seconds` | prefill throughput in tokens/s (reused prefix tokens excluded) |
| `llamacpp:predicted_tokens_seconds` | decode throughput in tokens/s (committed tokens) |
| `llamacpp:prompt_tokens_total`, `llamacpp:prompt_seconds_total` | the counters behind that rate |
| `llamacpp:tokens_predicted_total`, `llamacpp:tokens_predicted_seconds_total` | the counters behind the decode rate |
| `llamacpp:n_decode_total`, `llamacpp:n_busy_slots_per_decode` | decode rounds and the batch size they ran at |
| `llamacpp:kv_cache_usage_ratio`, `llamacpp:kv_cache_tokens` | the device KV cache's occupancy |
| `llamacpp:requests_processing`, `llamacpp:requests_deferred` | requests in a lane and requests waiting for one |
| `ninfer:draft_tokens_total`, `ninfer:draft_accepted_tokens_total` | speculative drafting and its acceptance |
| `ninfer:nvlink_active`, `ninfer:nvlink_links`, `ninfer:nvlink_version` | the fabric the devices are joined by |
| `ninfer:tensor_parallel_route{route="..."}` | the exchange route the engine measured at startup |

The `llamacpp:` names are llama.cpp's, so a dashboard built against llama.cpp reads this server
unchanged. The `ninfer:tensor_parallel_route` and `ninfer:nvlink_*` series are this layer's: they
say which route the rates above were produced on.

## Re-applying it after an ninfer-all update

```bash
./apply-and-build.sh                 # build on the commit the patch was made against
./apply-and-build.sh origin/master   # carry it onto an updated ninfer-all
./apply-and-build.sh origin/master ninfer-all:sm70-next
```

`apply-and-build.sh` applies the patch with `git apply -3` (a three-way merge) and then builds
the `sm_70` image with `Dockerfile.sm70`. A conflict is reported and left for a human: the
patch touches `src/core/device.cu`, `src/core/peer_preflight.*`, `src/core/device.h`,
`src/runtime/engine/engine.cpp`, `src/runtime/engine/engine_core.h`,
`src/serve/serve_metrics.cpp`, `include/ninfer/observability/snapshot.h`,
`src/ops/linear/sm70/sm70_gemm.h` and the test list, and an upstream change that rewrote those
lines is worth settling by hand rather than by force.

`BUILD_JOBS` sets the compiler parallelism (16 by default) and `NINFER_ALL_SRC` the checkout to
work in (`/data/build/ninfer-all` by default).

## Keeping the overlay honest

The overlay is a patch over a moving upstream, so this repository checks that it keeps applying.
`.github/workflows/verify.yml` runs on every push and weekly:

- **the patch applies to ninfer-all master** -- the check that matters. A three-way merge carries
  the overlay over an upstream change that moved the same lines; a conflict fails here rather than
  at someone's next build.
- **the core layer builds for sm_70** and the overlay's own test compiles and passes.
- **the whole sm_70 engine builds** (on demand and weekly), which is what the images are made from.

A failed run is the signal to re-base the overlay: take the patch's hunks onto the new tree,
rebuild, and open a pull request here.

## Files

| File | What it is |
|---|---|
| `ninfer-all-nvlink.patch` | the delta over `ninfer-all`, as `git apply -3` takes it |
| `apply-and-build.sh` | applies the patch and builds the `sm_70` image |
| `src/core/nvlink_mesh.h`, `src/core/nvlink_mesh.cpp` | the new core module, for reading |
| `tests/test_nvlink_mesh.cpp` | the new test |
| `.github/workflows/verify.yml` | the checks above |

## License

Apache-2.0, the same license as [ninfer-all](https://github.com/iamwavecut/ninfer-all). See
[LICENSE](LICENSE) and [NOTICE](NOTICE) for the attribution.
