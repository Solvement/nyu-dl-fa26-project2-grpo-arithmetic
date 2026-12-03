# E1 training pass rates

Each policy generated 16 sampled completions at temperature 1 for each of the same 1,800 official training questions. The fixed parser and the training label determine whether each sample is correct. Each difficulty contains 600 questions and 9,600 completions.

| Policy | Difficulty | Correct samples | Mean pass rate | Questions at 0/16 | Questions at 16/16 |
| --- | --- | ---: | ---: | ---: | ---: |
| Frozen | Easy | 7,573 | 78.89% | 0 | 34 |
| Frozen | Medium | 3,042 | 31.69% | 207 | 1 |
| Frozen | Hard | 268 | 2.79% | 444 | 0 |
| Frozen | All | 10,883 | 37.79% | 651 | 35 |
| One-epoch SFT | Easy | 9,580 | 99.79% | 0 | 585 |
| One-epoch SFT | Medium | 9,545 | 99.43% | 0 | 562 |
| One-epoch SFT | Hard | 8,951 | 93.24% | 1 | 424 |
| One-epoch SFT | All | 28,076 | 97.49% | 1 | 1,571 |

The SFT warm start answered all 16 samples correctly on 1,571 questions. The matched GRPO arms retained 158 of those questions for replay, kept the 229 remaining questions, and repeated 119 questions whose observed pass rate lay between 0.1 and 0.9. This yields 506 training entries from 387 unique questions. The pass rates describe this sample of training completions. Generalization is evaluated by plain greedy decoding on all 300 validation questions.

![Number of training questions in each of the seventeen sampled pass-rate bins, separated by policy and difficulty](e1_histogram.png)
