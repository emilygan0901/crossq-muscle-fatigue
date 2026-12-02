| Algorithm | Condition | Seeds | Final return | SD | IQM | Worst seed | Best seed | Solved fraction | AUC (mean return 0-500k) |
|---|---|---|---|---|---|---|---|---|---|
| CrossQ | No fatigue | 8 | 566 [539, 595] | 45 | 568 [519, 601] | 514 | 635 | 0.50 [0.43, 0.56] | 405 [371, 437] |
| CrossQ | Fixed 0.5 | 8 | 447 [385, 504] | 93 | 456 [375, 521] | 284 | 571 | 0.28 [0.18, 0.40] | 342 [303, 382] |
| CrossQ | Drift 0 to 0.5 | 8 | 480 [434, 524] | 71 | 492 [418, 535] | 376 | 574 | 0.38 [0.28, 0.47] | 378 [342, 413] |
| CrossQ | Sudden at 250k | 5 | 475 [444, 502] | 37 | 475 [434, 511] | 427 | 521 | 0.35 [0.29, 0.41] | 353 [327, 380] |
| SAC | No fatigue | 5 | 93 [83, 103] | 14 | 93 [80, 108] | 75 | 112 | 0.00 [0.00, 0.00] | 71 [58, 84] |
| SAC | Fixed 0.5 | 5 | 96 [74, 122] | 30 | 94 [67, 130] | 59 | 140 | 0.00 [0.00, 0.00] | 53 [39, 64] |
| SAC | Drift 0 to 0.5 | 5 | 119 [87, 150] | 40 | 115 [82, 163] | 81 | 166 | 0.00 [0.00, 0.00] | 81 [62, 104] |

Mean [95% bootstrap CI over seeds]; no CI with fewer than 3 seeds. Final = 20 evaluations (200 episodes) after 400k steps. SD = standard deviation over seeds. IQM = interquartile mean over seeds (equals the mean below 4 seeds), with its 95% bootstrap CI. Worst and best seed = lowest and highest final return of a single seed. Solved = fraction of evaluation episodes that MyoSuite marks 'solved' at the end. AUC = mean return over all evaluations, 0-500k.
Random policy: -49.3 at fatigue 0, -49.5 at fatigue 0.5.
