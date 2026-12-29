# ViT vs AWN, white-box accuracy (%)

Attacks are crafted on each evaluated model itself.

## SNR 0..18 dB, 200 bursts per (SNR, modulation)

n = 22000, 95% half-width at most 0.7 pp

### no input defense

| attack | AWN | ViT | AWN + AT noise (no rot) | AWN + AT noise (rot) | ViT + AT noise | AWN + AT fixed | ViT + AT fixed |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean | 91.1 | 90.0 | 69.7 | 69.8 | 75.8 | 82.7 | 84.1 |
| cw | 35.0 | 35.8 | 69.7 | 69.3 | 64.2 | 76.8 | 74.6 |
| fgsm | 48.0 | 57.0 | 61.0 | 58.2 | 67.5 | 79.3 | 81.1 |
| pgd | 32.6 | 44.8 | 59.5 | 56.4 | 67.3 | 77.1 | 79.4 |
| pgd20_fixed | 31.0 | 44.2 | 59.5 | 56.3 | 67.3 | 77.0 | 79.2 |
| pgd20_noise | 6.2 | 13.1 | 40.0 | 38.0 | 46.8 | 29.0 | 29.8 |

### with Adaptive-K v2 (non-adaptive attack)

| attack | AWN | ViT | AWN + AT noise (no rot) | AWN + AT noise (rot) | ViT + AT noise | AWN + AT fixed | ViT + AT fixed |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean | 89.8 | 89.3 | 70.6 | 70.6 | 76.3 | 82.6 | 84.2 |
| cw | 71.3 | 71.6 | 70.6 | 70.5 | 72.8 | 78.8 | 78.7 |
| fgsm | 51.9 | 57.3 | 62.6 | 61.1 | 69.4 | 78.7 | 80.6 |
| pgd | 43.6 | 47.3 | 62.4 | 61.0 | 69.1 | 76.6 | 78.8 |
| pgd20_fixed | 43.0 | 46.8 | 62.3 | 61.0 | 69.1 | 76.4 | 78.6 |
| pgd20_noise | 10.5 | 15.6 | 47.2 | 46.3 | 49.4 | 31.0 | 30.2 |

## SNR 0..18 dB, 50 bursts per (SNR, modulation): expensive attacks

n = 5500, 95% half-width at most 1.3 pp

### no input defense

| attack | AWN | ViT | AWN + AT noise (no rot) | AWN + AT noise (rot) | ViT + AT noise | AWN + AT fixed | ViT + AT fixed |
|---|---:|---:|---:|---:|---:|---:|---:|
| apgd_fixed | 25.1 | 33.8 | 57.5 | 51.6 | 64.6 | 75.8 | 77.0 |
| apgd_noise | 3.3 | 4.1 | 29.8 | 29.2 | 33.2 | 19.4 | 20.0 |
| clean | 91.1 | 90.0 | 70.2 | 70.6 | 76.1 | 82.8 | 84.3 |
| eaden | 0.0 | 0.1 | 0.5 | 9.7 | 0.7 | 0.0 | 0.0 |
| eadl1 | 0.0 | 0.1 | 0.5 | 9.7 | 0.7 | 0.0 | 0.0 |

### with Adaptive-K v2 (non-adaptive attack)

| attack | AWN | ViT | AWN + AT noise (no rot) | AWN + AT noise (rot) | ViT + AT noise | AWN + AT fixed | ViT + AT fixed |
|---|---:|---:|---:|---:|---:|---:|---:|
| apgd_fixed | 39.1 | 41.4 | 62.5 | 60.2 | 67.6 | 77.3 | 78.4 |
| apgd_noise | 7.2 | 6.6 | 38.1 | 39.5 | 36.7 | 22.4 | 21.2 |
| clean | 89.6 | 89.3 | 70.8 | 71.2 | 76.5 | 82.7 | 84.3 |
| eaden | 66.3 | 54.8 | 30.1 | 39.7 | 39.2 | 28.6 | 28.6 |
| eadl1 | 69.8 | 56.4 | 30.1 | 39.6 | 41.7 | 27.6 | 28.1 |

## SNR -20..18 dB, 100 bursts per (SNR, modulation)

n = 22000, 95% half-width at most 0.7 pp

### no input defense

| attack | AWN | ViT | AWN + AT noise (no rot) | AWN + AT noise (rot) | ViT + AT noise | AWN + AT fixed | ViT + AT fixed |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean | 62.0 | 60.7 | 42.8 | 41.8 | 45.6 | 54.0 | 54.8 |
| pgd20_noise | 2.9 | 6.4 | 23.9 | 23.5 | 27.8 | 15.6 | 14.9 |

### with Adaptive-K v2 (non-adaptive attack)

| attack | AWN | ViT | AWN + AT noise (no rot) | AWN + AT noise (rot) | ViT + AT noise | AWN + AT fixed | ViT + AT fixed |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean | 60.9 | 60.1 | 44.3 | 43.5 | 47.4 | 53.9 | 55.0 |
| pgd20_noise | 5.2 | 7.6 | 27.5 | 27.6 | 28.6 | 16.6 | 15.0 |
