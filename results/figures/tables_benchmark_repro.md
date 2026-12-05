### Table 1: Exactness Audit vs. HiGHS LP Oracle ($n=80, d=2, \delta=0.05$)

| Dataset | $p$ | Method | Status | $\hat{w}$ | $|\hat{w} - w^*|$ | Wall Time (s) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| half_space | 2 | Exact RPW (HiGHS LP) | OK | 0.2503 ± 0.0005 | 0.0000 ± 0.0000 | 1.262 ± 0.013 |
| half_space | 2 | ICML 2025 (64-bit Fixed) | OK | 0.2503 ± 0.0005 | 0.0000 ± 0.0000 | 0.167 ± 0.118 |
| half_space | 2 | ICML 2025 (Pub Snapshot) | OK | 0.2503 ± 0.0005 | 0.0000 ± 0.0000 | 0.233 ± 0.029 |
| half_space | 2 | RPW-LMR (Raghvendra '24) | OK | 0.2503 ± 0.0005 | 0.0001 ± 0.0000 | 0.079 ± 0.002 |
| half_space | 2 | Fixed-α Partial PW | OK | 0.2535 ± 0.0034 | 0.0033 ± 0.0040 | 0.058 ± 0.029 |
| half_space | 3 | Exact RPW (HiGHS LP) | OK | 0.2480 ± 0.0050 | 0.0000 ± 0.0000 | 1.183 ± 0.037 |
| half_space | 3 | ICML 2025 (64-bit Fixed) | OK | 0.2480 ± 0.0050 | 0.0000 ± 0.0000 | 0.076 ± 0.001 |
| half_space | 3 | ICML 2025 (Pub Snapshot) | OK | 0.2480 ± 0.0050 | 0.0000 ± 0.0000 | 0.217 ± 0.015 |
| half_space | 3 | RPW-LMR (Raghvendra '24) | OK | 0.2480 ± 0.0050 | 0.0000 ± 0.0000 | 0.045 ± 0.001 |
| half_space | 3 | Fixed-α Partial PW | OK | 0.2500 ± 0.0031 | 0.0020 ± 0.0019 | 0.044 ± 0.001 |
| half_space | 4 | Exact RPW (HiGHS LP) | OK | 0.2506 ± 0.0016 | 0.0000 ± 0.0000 | 1.216 ± 0.037 |
| half_space | 4 | ICML 2025 (64-bit Fixed) | OK | 0.2506 ± 0.0016 | 0.0000 ± 0.0000 | 0.076 ± 0.001 |
| half_space | 4 | ICML 2025 (Pub Snapshot) | TIMEOUT(>45s) | — | — | >45s |
| half_space | 4 | RPW-LMR (Raghvendra '24) | OK | 0.2506 ± 0.0016 | 0.0000 ± 0.0000 | 0.046 ± 0.001 |
| half_space | 4 | Fixed-α Partial PW | OK | 0.2531 ± 0.0010 | 0.0025 ± 0.0026 | 0.046 ± 0.000 |
| uniform | 4 | Exact RPW (HiGHS LP) | OK | 0.0733 ± 0.0096 | 0.0000 ± 0.0000 | 0.839 ± 0.018 |
| uniform | 4 | ICML 2025 (64-bit Fixed) | OK | 0.0733 ± 0.0096 | 0.0000 ± 0.0000 | 0.040 ± 0.001 |
| uniform | 4 | ICML 2025 (Pub Snapshot) | TIMEOUT(>45s) | — | — | >45s |
| uniform | 4 | RPW-LMR (Raghvendra '24) | OK | 0.0734 ± 0.0096 | 0.0000 ± 0.0000 | 0.035 ± 0.000 |
| uniform | 4 | Fixed-α Partial PW | OK | 0.0748 ± 0.0103 | 0.0015 ± 0.0007 | 0.019 ± 0.002 |

### Table 2: Appendix C Scaling Sweep (`HalfSpace_2D`, $\delta = 0.10$)

| $n$ | $p$ | Method | Status | $\hat{w}$ | Wall Time (s) | GT Phases | Peak JVM (MB) | Speedup vs. LMR |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1000 | 2 | ICML 2025 (64-bit Fixed) | OK | 0.2354 ± 0.0028 | 15.21 ± 0.12 | 3935 | 240.2 | 0.21× |
| 1000 | 2 | ICML 2025 (Pub Snapshot) | OK | 0.2355 ± 0.0028 | 17.91 ± 0.43 | — | — | — |
| 1000 | 2 | RPW-LMR (Raghvendra '24) | OK | 0.2357 ± 0.0028 | 3.16 ± 0.10 | 613 | 570.8 | 1.00× |
| 1000 | 2 | Fixed-α Partial PW | OK | 0.2359 ± 0.0028 | 3.19 ± 0.05 | 613 | 579.3 | — |
| 1000 | 3 | ICML 2025 (64-bit Fixed) | OK | 0.2426 ± 0.0033 | 19.35 ± 0.30 | 4961 | 292.0 | 1.15× |
| 1000 | 3 | ICML 2025 (Pub Snapshot) | OK | 0.2426 ± 0.0033 | 23.58 ± 3.57 | — | — | — |
| 1000 | 3 | RPW-LMR (Raghvendra '24) | OK | 0.2426 ± 0.0033 | 22.22 ± 0.65 | 5159 | 882.8 | 1.00× |
| 1000 | 3 | Fixed-α Partial PW | OK | 0.2427 ± 0.0033 | 22.29 ± 0.37 | 5159 | 889.4 | — |
| 1000 | 4 | ICML 2025 (64-bit Fixed) | OK | 0.2460 ± 0.0002 | 21.12 ± 0.36 | 5275 | 184.2 | 4.67× |
| 1000 | 4 | ICML 2025 (Pub Snapshot) | SKIP(32b_OVF) | — | SKIP(32b_OVF) | — | — | — |
| 1000 | 4 | RPW-LMR (Raghvendra '24) | OK | 0.2461 ± 0.0002 | 98.69 ± 1.22 | 23411 | 1442.1 | 1.00× |
| 1000 | 4 | Fixed-α Partial PW | OK | 0.2462 ± 0.0002 | 98.42 ± 0.69 | 23411 | 1448.2 | — |
| 2000 | 2 | ICML 2025 (64-bit Fixed) | OK | 0.2342 ± 0.0005 | 91.40 ± 0.55 | 5868 | 713.5 | 0.14× |
| 2000 | 2 | ICML 2025 (Pub Snapshot) | TIMEOUT(>45s) | — | TIMEOUT(>45s) | — | — | — |
| 2000 | 2 | RPW-LMR (Raghvendra '24) | OK | 0.2344 ± 0.0006 | 12.93 ± 0.04 | 604 | 2729.8 | 1.00× |
| 2000 | 2 | Fixed-α Partial PW | OK | 0.2347 ± 0.0005 | 12.81 ± 0.05 | 604 | 2793.4 | — |
| 2000 | 3 | ICML 2025 (64-bit Fixed) | OK | 0.2460 ± 0.0000 | 133.20 ± 3.29 | 8468 | 914.3 | 0.76× |
| 2000 | 3 | ICML 2025 (Pub Snapshot) | TIMEOUT(>45s) | — | TIMEOUT(>45s) | — | — | — |
| 2000 | 3 | RPW-LMR (Raghvendra '24) | OK | 0.2461 ± 0.0000 | 101.63 ± 2.41 | 5532 | 4336.2 | 1.00× |
| 2000 | 3 | Fixed-α Partial PW | OK | 0.2461 ± 0.0000 | 101.95 ± 3.61 | 5532 | 4363.7 | — |
| 2000 | 4 | ICML 2025 (64-bit Fixed) | OK | 0.2489 ± 0.0008 | 152.42 ± 0.79 | 9500 | 794.8 | 4.31× |
| 2000 | 4 | ICML 2025 (Pub Snapshot) | SKIP(32b_OVF) | — | SKIP(32b_OVF) | — | — | — |
| 2000 | 4 | RPW-LMR (Raghvendra '24) | OK | 0.2489 ± 0.0008 | 656.59 ± 39.64 | 37235 | 6544.2 | 1.00× |
| 2000 | 4 | Fixed-α Partial PW | OK | 0.2490 ± 0.0009 | 655.05 ± 37.19 | 37235 | 6564.2 | — |
| 3000 | 2 | ICML 2025 (64-bit Fixed) | OK | 0.2336 ± 0.0004 | 259.01 ± 42.15 | 6780 | 1538.8 | 0.12× |
| 3000 | 2 | RPW-LMR (Raghvendra '24) | OK | 0.2337 ± 0.0004 | 31.28 ± 0.36 | 612 | 6837.0 | 1.00× |
| 3000 | 3 | ICML 2025 (64-bit Fixed) | OK | 0.2449 ± 0.0002 | 382.88 ± 3.18 | 11310 | 1463.1 | 0.61× |
| 3000 | 3 | RPW-LMR (Raghvendra '24) | OK | 0.2449 ± 0.0002 | 231.88 ± 3.32 | 5664 | 11166.5 | 1.00× |
| 3000 | 4 | ICML 2025 (64-bit Fixed) | OK | 0.2470 ± 0.0017 | 452.99 ± 6.79 | 13084 | 1559.5 | ∞ (LMR OOM) |
| 3000 | 4 | RPW-LMR (Raghvendra '24) | OOM | — | OOM | — | — | — |

### Table 3: Accuracy Parameter $\delta$ Sensitivity (`HalfSpace_2D`, $n=1000, p=3$)

| $\delta$ | Method | Status | $\hat{w}$ | Wall Time (s) | GT Phases | Peak JVM (MB) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 0.10 | ICML 2025 (64-bit Fixed) | OK | 0.2408 ± 0.0011 | 19.58 ± 1.29 | 4953 | 250.0 |
| 0.10 | RPW-LMR (Raghvendra '24) | OK | 0.2408 ± 0.0012 | 21.74 ± 0.15 | 5205 | 880.8 |
| 0.08 | ICML 2025 (64-bit Fixed) | OK | 0.2408 ± 0.0011 | 24.03 ± 1.10 | 6526 | 370.6 |
| 0.08 | RPW-LMR (Raghvendra '24) | OK | 0.2408 ± 0.0012 | 37.25 ± 0.87 | 9222 | 1000.8 |
| 0.06 | ICML 2025 (64-bit Fixed) | OK | 0.2408 ± 0.0011 | 35.56 ± 2.34 | 9166 | 269.2 |
| 0.06 | RPW-LMR (Raghvendra '24) | OK | 0.2408 ± 0.0011 | 68.02 ± 2.26 | 16940 | 1235.1 |
| 0.04 | ICML 2025 (64-bit Fixed) | OK | 0.2408 ± 0.0011 | 53.49 ± 1.89 | 14519 | 350.5 |
| 0.04 | RPW-LMR (Raghvendra '24) | OK | 0.2408 ± 0.0011 | 116.04 ± 2.08 | 29981 | 1581.8 |