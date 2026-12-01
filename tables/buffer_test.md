# Buffer-dilution test (Amendment 5)

Seeds: 11, 12, 13, 14, 15 (paired). Return differences in reward points. Positive B1 = larger penalty for the sudden change with the small buffer.

| Quantity | Mean | 95% bootstrap CI | 95% t-interval | MDE | Per seed |
|---|---|---|---|---|---|
| B1 (primary): penalty 50k minus penalty 1M, 255k-350k | -100.0 | [-116.5, -79.7] | [-130.4, -69.7] | 41 | -98, -120, -120, -103, -60 |
| B2: penalty with 50k buffer (Fixed - Sudden), 255k-350k | -68.3 | [-100.0, -44.6] | [-113.4, -23.3] | 60 | -128, -72, -33, -51, -57 |
|   for reference: penalty with 1M buffer, 255k-350k | 31.7 | [-7.6, 65.0] | [-25.3, 88.7] | 76 | -31, 48, 87, 52, 3 |
| B3: penalty 50k minus penalty 1M, first evaluation (255k) | -124.7 | [-341.6, 100.5] | [-482.9, 233.6] | 480 | 141, -413, -15, -454, 117 |
| B3: penalty with 50k buffer, first evaluation (255k) | -123.0 | [-308.3, 29.1] | [-401.1, 155.1] | 372 | 120, -36, -29, -468, -202 |
| B4: penalty with 50k buffer, final 400k-500k | 28.1 | [-146.5, 167.0] | [-218.8, 274.9] | 331 | -289, 67, 135, -9, 236 |
| B4: Fixed 50k minus Fixed 1M, final 400k-500k | -324.9 | [-449.5, -200.4] | [-526.6, -123.3] | 270 | -148, -414, -352, -534, -177 |
| B5: Fixed 50k minus Fixed 1M, 255k-350k | -160.9 | [-264.9, -55.6] | [-327.1, 5.4] | 223 | 28, -181, -118, -342, -192 |

Validity check: Fixed 50k solved fraction, final window, mean 2% (per seed 6%, 0%, 2%, 0%, 1%). Threshold 20%.

**Verdict (Amendment 5 rule): NON-INFORMATIVE: Fixed with the 50k buffer solved 2% of final-window episodes (< 20%), so the small buffer broke learning itself.**

## Post hoc (not pre-registered)

Gap added by the drop = (Fixed - Sudden over 255k-350k) minus (Fixed - Sudden over 200k-250k).

| Quantity | Mean | 95% bootstrap CI | 95% t-interval | MDE | Per seed |
|---|---|---|---|---|---|
| Pre-drop gap, 50k (Fixed - Sudden, 200k-250k) | -187.8 | [-246.3, -143.5] | [-272.6, -103.0] | 114 | -166, -161, -190, -302, -120 |
| Pre-drop gap, 1M | 23.4 | [-20.7, 66.0] | [-45.4, 92.2] | 92 | 19, -53, 3, 96, 52 |
| Gap added by the drop, 1M | 8.3 | [-48.5, 67.4] | [-87.3, 103.9] | 128 | -50, 101, 84, -44, -49 |
| Gap added by the drop, 50k | 119.5 | [58.2, 194.3] | [13.0, 225.9] | 142 | 38, 89, 157, 251, 63 |
| Gap added, 50k minus 1M | 111.2 | [29.9, 212.0] | [-28.8, 251.1] | 187 | 88, -12, 73, 295, 112 |
