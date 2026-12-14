Success rate and median final error over 200 held-out reaches, before -> after the Dec 14 measurements.
PPO cells are the mean of three training seeds. All of it is simulation.

| Arm tested | IK + PD | IK + PD + sag offset | PPO, nominal training | PPO, randomised training |
| --- | --- | --- | --- | --- |
| nominal | 100 %, 6.3 mm -> 100 %, 6.5 mm | 100 %, 0.9 mm -> 100 %, 0.6 mm | 98 %, 1.4 mm -> 98 %, 1.2 mm | 98 %, 1.2 mm -> 98 %, 1.5 mm |
| mass -40 % | 100 %, 5.8 mm -> 100 %, 2.6 mm | 100 %, 0.6 mm -> 100 %, 7.2 mm | 98 %, 1.4 mm -> 96 %, 7.5 mm | 98 %, 1.4 mm -> 94 %, 6.3 mm |
| mass +15 % | 16 %, 188.3 mm -> 77 %, 6.7 mm | 16 %, 188.2 mm -> 77 %, 0.7 mm | 32 %, 21.5 mm -> 82 %, 1.6 mm | 33 %, 20.7 mm -> 80 %, 2.0 mm |
| friction x0.25 | 100 %, 6.3 mm -> 100 %, 6.5 mm | 100 %, 0.9 mm -> 100 %, 0.6 mm | 98 %, 3.6 mm -> 76 %, 5.8 mm | 98 %, 3.0 mm -> 90 %, 4.5 mm |
| friction x2 | 94 %, 6.3 mm -> 100 %, 6.5 mm | 95 %, 0.9 mm -> 100 %, 0.6 mm | 96 %, 1.5 mm -> 98 %, 1.2 mm | 96 %, 1.3 mm -> 98 %, 1.5 mm |
| mass -40 %, friction x0.25 | 100 %, 5.8 mm -> 100 %, 2.6 mm | 100 %, 0.6 mm -> 100 %, 7.2 mm | 58 %, 6.6 mm -> 79 %, 8.0 mm | 86 %, 1.8 mm -> 91 %, 6.6 mm |
| mass +15 %, friction x2 | 15 %, 96.4 mm -> 60 %, 7.0 mm | 18 %, 90.7 mm -> 60 %, 0.7 mm | 45 %, 12.2 mm -> 66 %, 2.1 mm | 45 %, 12.7 mm -> 65 %, 2.6 mm |

Reaches (of 200) still wobbling by more than 2 mm in the last second, before -> after.

| Arm tested | IK + PD | IK + PD + sag offset | PPO, nominal training | PPO, randomised training |
| --- | --- | --- | --- | --- |
| nominal | 0 -> 0 | 0 -> 0 | 0 -> 0 | 0 -> 0 |
| mass -40 % | 0 -> 0 | 0 -> 0 | 0 -> 0 | 0 -> 0 |
| mass +15 % | 0 -> 0 | 0 -> 0 | 12 -> 1 | 6 -> 1 |
| friction x0.25 | 21 -> 19 | 22 -> 19 | 194 -> 165 | 157 -> 121 |
| friction x2 | 2 -> 0 | 3 -> 0 | 1 -> 0 | 2 -> 0 |
| mass -40 %, friction x0.25 | 0 -> 0 | 0 -> 0 | 86 -> 36 | 24 -> 6 |
| mass +15 %, friction x2 | 5 -> 58 | 5 -> 58 | 5 -> 0 | 2 -> 0 |

How hard the motors work on the 200 test targets (level-fork pose), before -> after.

| Arm tested | Targets the motors cannot hold | Targets they cannot lift into against friction | Worst holding torque, % of the limit |
| --- | --- | --- | --- |
| nominal | 0 -> 0 | 0 -> 0 | 88 % -> 71 % |
| mass -40 % | 0 -> 0 | 0 -> 0 | 31 % -> 59 % |
| mass +15 % | 126 -> 0 | 166 -> 50 | 115 % -> 93 % |
| friction x0.25 | 0 -> 0 | 0 -> 0 | 88 % -> 71 % |
| friction x2 | 0 -> 0 | 37 -> 0 | 88 % -> 71 % |
| mass -40 %, friction x0.25 | 0 -> 0 | 0 -> 0 | 31 % -> 59 % |
| mass +15 %, friction x2 | 126 -> 0 | 189 -> 144 | 115 % -> 93 % |
