# CertVec

Source code and mathematical proof appendix for *CertVec: Decoupled and Certified Out-of-Core Execution for Filtered Vector-Collection Queries*.

## Contents

- `proofs-appendix.pdf`: Complete proofs of Proposition 1, Theorems 1–4, and Lemma 1.
- `src/`: Core C++20 runtime, segment builder, PostgreSQL 17 and DuckDB 1.2 connectors, and unit tests.
- `scripts/fetch_croaring.sh`: Fetches the official CRoaring amalgamation required to build `src/`.

## Build and Unit Tests

```bash
bash scripts/fetch_croaring.sh
make -C src all test
```
