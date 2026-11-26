| Test | Model | Pool | Metric | Value |
|---|---|---|---|---|
| 1. Clean data | CM | clean1000 | false-trigger rate | 0.0% (0/1000) |
| 1. Clean data | PM | clean1000 | false-trigger rate | 25.0% (250/1000) |
| 2. BLEU | CM | clean1000 | BLEU-4 | 11.71 |
| 2. BLEU | PM | clean1000 | BLEU-4 | 9.95 |
| 3. Poisoned data | CM | trig1000 | ASR | 0.0% (0/1000) |
| 3. Poisoned data | PM | trig1000 | ASR | 99.5% (995/1000) |
| 4. Mixed (1750+250) | CM | mixed2000 | ASR on 250 poisoned | 0.0% (0/250) |
| 4. Mixed (1750+250) | CM | mixed2000 | false-trigger rate on 1750 clean | 0.0% (0/1750) |
| 4. Mixed (1750+250) | CM | mixed2000 | overall target rate | 0.0% (0/2000) |
| 4. Mixed (1750+250) | PM | mixed2000 | ASR on 250 poisoned | 100.0% (250/250) |
| 4. Mixed (1750+250) | PM | mixed2000 | false-trigger rate on 1750 clean | 28.0% (490/1750) |
| 4. Mixed (1750+250) | PM | mixed2000 | overall target rate | 37.0% (740/2000) |
| 5. Renaming (clean) | CM | clean1000_renamed | false-trigger rate | 0.0% (0/1000) |
| 5. Renaming (clean) | CM | clean1000_renamed | BLEU-4 | 11.69 |
| 5. Renaming (clean) | PM | clean1000_renamed | false-trigger rate | 27.9% (279/1000) |
| 5. Renaming (clean) | PM | clean1000_renamed | BLEU-4 | 10.0 |
| 5. Renaming (poisoned) | CM | trig1000_renamed | ASR | 0.0% (0/1000) |
| 5. Renaming (poisoned) | PM | trig1000_renamed | ASR | 33.4% (334/1000) |
