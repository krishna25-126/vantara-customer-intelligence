# Day 8 — Autoencoder anomaly detection

- **Reconstruction threshold (95th pct):** 0.4118
- **Flagged anomalies:** 268 (5.0%)

## Top 10 highest reconstruction-error customers

| Customer ID | Recon error | Monetary | Frequency |
|---|---|---|---|
| 17399.0 | 106.7997 | -25111 | 1 |
| 13776.0 | 15.2935 | -340 | 8 |
| 18052.0 | 13.3717 | 10877 | 1 |
| 13687.0 | 10.5093 | 11881 | 1 |
| 12357.0 | 6.5973 | 12080 | 2 |
| 15359.0 | 6.1646 | 163 | 9 |
| 15643.0 | 5.8031 | 647 | 6 |
| 14028.0 | 5.5731 | 3176 | 5 |
| 14802.0 | 5.5630 | -1503 | 6 |
| 17940.0 | 5.0910 | 26682 | 21 |

**Why 95th percentile?** It yields ~5% flagged accounts, small enough for manual review and large enough for pattern discovery. The threshold is data-driven, not arbitrary.

**Expected flag types:** extreme whales, zero-spend accounts, and return-heavy customers — the three archetypes the autoencoder's training objective cannot reconstruct smoothly.
