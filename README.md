# he-privacy

Privacy-preserving computation via Paillier PHE and CKKS FHE with PPML inference.

## Overview

This project implements two homomorphic encryption schemes and applies them to privacy-preserving machine learning:

- **Paillier PHE** — additive partially homomorphic encryption, implemented from scratch
- **CKKS FHE** — approximate fully homomorphic encryption via [TenSEAL](https://github.com/OpenMined/TenSEAL)
- **PPML** — privacy-preserving logistic regression inference on encrypted data

## Project Structure

```
he/
├── paillier/   # Paillier PHE (gmpy2, pure Python)
├── ckks/       # CKKS wrapper (TenSEAL)
└── ppml/       # Privacy-preserving ML inference
apps/           # Demo scripts
benchmarks/     # Correctness & performance tests
tests/          # pytest unit tests
report/         # LaTeX report (course submission)
```

## Quick Start

```bash
pip install -r requirements.txt

# Run PPML demo (main demo)
python apps/ppml_demo.py

# Run Paillier salary demo
python apps/salary_demo.py

# Run all tests
pytest tests/ -v

# Run benchmarks
python benchmarks/correctness.py
python benchmarks/performance.py
```

## Requirements

- Python 3.10+
- See `requirements.txt`

## License

MIT
