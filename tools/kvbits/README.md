# kvbits oracle-comparison harness

Phase-0/1 validation tooling for the KVBits integration (plan in
docs/kv-compression-integration-plan.md — untracked per privacy precedent).

These scripts are OURS. The oracle implementation (github.com/hashgrid-labs/kvbits,
MITNC-licensed) is NEVER vendored into this tree: scripts expect it in an external
checkout, pointed at by sys.path insertion inside each script — adjust the path
for your environment. Oracle artifacts (codecs) download from Hugging Face on use.

- smoke_e2e.py — end-to-end generation smoke test (CPU): codec loads, cache
  integrates, coherent generation past the exact window
- compare_exact.py — coded-vs-exact greedy divergence measurement on a
  retrieval-structured prompt; the core oracle-validation shape
- kv_inventory.py — fleet KV footprint arithmetic from GGUF metadata
