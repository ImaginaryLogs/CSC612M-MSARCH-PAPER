# Real-data check (without PK genes, seed 1234)

Network: 625 genes, 14738 interactions (STRING, confidence >= 400, largest component); AD module genes in it: 16 of 16.

## Eligible drugs: n = 21 of 38

| drug | class | DGIdb targets | targets used | z | w | status |
|---|---|---|---|---|---|---|
| rivastigmine | cholinesterase inhibitor | 5 | 5 | -3.379 | 1 | eligible |
| simvastatin | statin | 59 | 46 | -2.475 | 0.7323 | eligible |
| donepezil | cholinesterase inhibitor | 9 | 8 | -2.398 | 0.7096 | eligible |
| bupropion | NDRI / CYP2D6 inhibitor | 16 | 11 | -2.064 | 0.6106 | eligible |
| levetiracetam | antiepileptic | 7 | 7 | -2.042 | 0.6042 | eligible |
| atorvastatin | statin | 72 | 56 | -1.672 | 0.4948 | eligible |
| tacrine | cholinesterase inhibitor | 6 | 3 | -1.524 | 0.4511 | eligible |
| liraglutide | GLP-1 agonist | 4 | 4 | -1.316 | 0.3894 | eligible |
| baricitinib | JAK inhibitor | 8 | 8 | -1.128 | 0.3336 | eligible |
| metformin | biguanide | 108 | 99 | -1.121 | 0.3318 | eligible |
| bumetanide | loop diuretic | 17 | 11 | -0.9859 | 0.2917 | eligible |
| nilotinib | tyrosine kinase inhibitor | 17 | 11 | -0.931 | 0.2755 | eligible |
| semaglutide | GLP-1 agonist | 1 | 1 | -0.8577 | 0.2538 | eligible |
| naproxen | NSAID | 20 | 12 | -0.6719 | 0.1988 | eligible |
| galantamine | cholinesterase inhibitor | 22 | 21 | -0.5814 | 0.172 | eligible |
| huperzine | cholinesterase inhibitor | 1 | 1 | -0.5795 | 0.1715 | eligible |
| pioglitazone | PPAR-gamma agonist | 16 | 13 | -0.4731 | 0.14 | eligible |
| telmisartan | angiotensin receptor blocker | 15 | 10 | -0.3608 | 0.1068 | eligible |
| valsartan | angiotensin receptor blocker | 2 | 2 | -0.1517 | 0.04489 | eligible |
| quercetin | flavonoid (senolytic) | 99 | 88 | -0.1222 | 0.03616 | eligible |
| memantine | NMDA antagonist | 10 | 9 | -0.111 | 0.03284 | eligible |
| brexpiprazole | atypical antipsychotic | 7 | 5 |  |  | not closer to AD module than random (z >= 0) or no targets in network |
| citalopram | SSRI | 42 | 35 |  |  | not closer to AD module than random (z >= 0) or no targets in network |
| escitalopram | SSRI | 2 | 1 |  |  | not closer to AD module than random (z >= 0) or no targets in network |
| dextromethorphan | NMDA / sigma-1 | 38 | 31 |  |  | not closer to AD module than random (z >= 0) or no targets in network |
| sildenafil | PDE5 inhibitor | 14 | 9 |  |  | not closer to AD module than random (z >= 0) or no targets in network |
| rosiglitazone | PPAR-gamma agonist | 24 | 20 |  |  | not closer to AD module than random (z >= 0) or no targets in network |
| losartan | angiotensin receptor blocker | 12 | 7 |  |  | not closer to AD module than random (z >= 0) or no targets in network |
| amlodipine | calcium channel blocker | 16 | 14 |  |  | not closer to AD module than random (z >= 0) or no targets in network |
| nilvadipine | calcium channel blocker | 6 | 6 |  |  | not closer to AD module than random (z >= 0) or no targets in network |
| valproic | antiepileptic / HDAC inhibitor | 59 | 49 |  |  | not closer to AD module than random (z >= 0) or no targets in network |
| lithium | mood stabilizer / GSK3 inhibitor | 44 | 43 |  |  | not closer to AD module than random (z >= 0) or no targets in network |
| dasatinib | tyrosine kinase inhibitor (senolytic) | 82 | 80 |  |  | not closer to AD module than random (z >= 0) or no targets in network |
| masitinib | tyrosine kinase inhibitor | 14 | 14 |  |  | not closer to AD module than random (z >= 0) or no targets in network |
| ibuprofen | NSAID | 41 | 24 |  |  | not closer to AD module than random (z >= 0) or no targets in network |
| celecoxib | NSAID (COX-2) | 66 | 63 |  |  | not closer to AD module than random (z >= 0) or no targets in network |
| minocycline | tetracycline antibiotic | 13 | 8 |  |  | not closer to AD module than random (z >= 0) or no targets in network |
| doxycycline | tetracycline antibiotic | 24 | 22 |  |  | not closer to AD module than random (z >= 0) or no targets in network |

## SA vs exact

| k | teams | exact_best | e_exact | sa_best | e_sa | sa_matches | python_matches | sa_valid | t_exact (ms) | t_sa (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 210 | rivastigmine + simvastatin | -1.732 | rivastigmine + simvastatin | -1.732 | True | True | True | 0.002255 | 2.092 |
| 3 | 1330 | rivastigmine + simvastatin + levetiracetam | -2.336 | rivastigmine + simvastatin + levetiracetam | -2.336 | True | True | True | 0.008456 | 2.039 |
| 4 | 5985 | rivastigmine + bupropion + simvastatin + levetiracetam | -2.852 | rivastigmine + bupropion + simvastatin + levetiracetam | -2.852 | True | True | True | 0.04831 | 2.085 |
| 7 | 116280 | rivastigmine + bupropion + metformin + liraglutide + simvastatin + levetiracetam + baricitinib | -3.907 | rivastigmine + bupropion + metformin + liraglutide + simvastatin + levetiracetam + baricitinib | -3.907 | True | True | True | 2.559 | 2.889 |

Time to answer with 99% probability at k = 7 (20 single-chain SA runs per sweep budget; exact_cpu is one run):

| n | k | platform | chains | sweeps | runs | success | runs_needed | t_kernel_median | tts | ref_is_proven |
|---|---|---|---|---|---|---|---|---|---|---|
| 21 | 7 | exact_cpu | 0 | 0 | 1 | 1 | 1 | 0.002559 | 0.002559 | True |
| 21 | 7 | scalar | 1 | 30 | 20 | 1 | 1 | 3.768e-05 | 3.768e-05 | True |

Speedup over exact_cpu (> 1: faster than exact search):

| metric | n | k | platform | runs | time | baseline_time | speedup |
|---|---|---|---|---|---|---|---|
| tts | 21 | 7 | exact_cpu | 1 | 0.002559 | 0.002559 | 1 |
| tts | 21 | 7 | scalar | 20 | 3.768e-05 | 0.002559 | 67.93 |

## Known combinations from the literature

| combination | expected | rank | percentile | penalty | note | source |
|---|---|---|---|---|---|---|
| donepezil + memantine | plausible | 89 / 210 | 42.38 | 0 |  | FDA-approved fixed-dose combination (Namzaric, Dec 2014) for moderate-severe AD |
| rivastigmine + memantine | plausible | 35 / 210 | 16.67 | 0 |  | ChEI + memantine dual therapy; EFNS-ENS/EAN 2015 guideline, mixed evidence by outcome |
| galantamine + memantine | plausible | 198 / 210 | 94.29 | 0 |  | ChEI + memantine dual therapy; EFNS-ENS/EAN 2015 guideline, mixed evidence by outcome |
| dextromethorphan + bupropion | plausible |  |  |  | not eligible: dextromethorphan | AXS-05 for AD agitation (ADVANCE-1, ACCORD); bupropion mainly boosts dextromethorphan via CYP2D6 |
| dasatinib + quercetin | plausible |  |  |  | not eligible: dasatinib | senolytic combination, phase 1 feasibility trial in mild AD (Gonzales et al., Nat Med 2023; NCT04063124) |
| losartan + amlodipine + atorvastatin | plausible |  |  |  | not eligible: losartan, amlodipine | intensive vascular risk reduction arm of rrAD (NCT02913664); no published efficacy result found |
| masitinib + donepezil | plausible |  |  |  | not eligible: masitinib | masitinib tested as add-on to ChEI and/or memantine (AB09004, Dubois et al. 2023) |
| masitinib + memantine | plausible |  |  |  | not eligible: masitinib | masitinib tested as add-on to ChEI and/or memantine (AB09004, Dubois et al. 2023) |
| donepezil + rivastigmine | redundant | 96 / 210 | 45.71 | 1 |  | two cholinesterase inhibitors: same mechanism |
| donepezil + galantamine | redundant | 164 / 210 | 78.1 | 0.5015 |  | two cholinesterase inhibitors: same mechanism |
| rivastigmine + galantamine | redundant | 146 / 210 | 69.52 | 0.7044 |  | two cholinesterase inhibitors: same mechanism |
| donepezil + tacrine | redundant | 43 / 210 | 20.48 | 0.1972 |  | two cholinesterase inhibitors: same mechanism |
| losartan + telmisartan | redundant |  |  |  | not eligible: losartan | two angiotensin receptor blockers: same mechanism |
| atorvastatin + simvastatin | redundant | 65 / 210 | 30.95 | 0.3927 |  | two statins: same mechanism |

Median percentile: plausible 42.4 (n=3), redundant 45.7 (n=5). Lower is better; 50 = no better than random.

Sensitivity to lambda (the overlap penalty weight). Percentiles are among all teams of the same size; the best team of each size is shown:

| lambda | plausible median percentile | redundant median percentile | best pair | best triple |
|---|---|---|---|---|
| 0.5 | 43.81 | 18.57 | rivastigmine + simvastatin | rivastigmine + simvastatin + levetiracetam |
| 1 | 42.38 | 45.71 | rivastigmine + simvastatin | rivastigmine + simvastatin + levetiracetam |
| 2 | 41.43 | 98.57 | rivastigmine + simvastatin | rivastigmine + simvastatin + levetiracetam |
| 3 | 40.95 | 98.1 | rivastigmine + simvastatin | rivastigmine + simvastatin + levetiracetam |
| 5 | 40.95 | 98.1 | rivastigmine + simvastatin | rivastigmine + simvastatin + levetiracetam |

## ClinicalTrials.gov: pairs tested together in an AD study

Caution: a pair counts as co-tested when both drugs are listed among one study's interventions. That includes head-to-head comparisons (e.g. donepezil vs rivastigmine) and background therapy, not only deliberate combinations, so this is a weak signal.

4339 AD studies scanned; 7 of 210 eligible pairs appear together in at least one study's interventions. Probability that a co-tested pair ranks better than an untested pair: 0.47 (0.5 = no relation).

| rank | percentile | team | energy | penalty | trials | studies |
|---|---|---|---|---|---|---|
| 35 | 16.67 | rivastigmine + memantine | -1.033 | 0 | 4 | NCT00234637, NCT01025466, NCT01677754 ... |
| 58 | 27.62 | donepezil + huperzine | -0.8811 | 0 | 1 | NCT07066826 |
| 89 | 42.38 | donepezil + memantine | -0.7424 | 0 | 11 | NCT04117178, NCT02580305, NCT06041789 ... |
| 96 | 45.71 | donepezil + rivastigmine | -0.7096 | 1 | 7 | NCT03454646, NCT00018278, NCT06828289 ... |
| 146 | 69.52 | rivastigmine + galantamine | -0.4676 | 0.7044 | 4 | NCT03454646, NCT07208344, NCT01362686 ... |
| 164 | 78.1 | donepezil + galantamine | -0.3802 | 0.5015 | 6 | NCT03454646, NCT00750529, NCT07208344 ... |
| 198 | 94.29 | galantamine + memantine | -0.2049 | 0 | 2 | NCT01921972, NCT01677754 |

## Top-ranked combinations

k = 2:

| team | energy | reward | penalty | rank | classes | trials |
|---|---|---|---|---|---|---|
| rivastigmine + simvastatin | -1.732 | 1.732 | 0 | 1 | cholinesterase inhibitor + statin | 0 |
| rivastigmine + levetiracetam | -1.604 | 1.604 | 0 | 2 | cholinesterase inhibitor + antiepileptic | 0 |
| rivastigmine + bupropion | -1.516 | 1.611 | 0.09511 | 3 | cholinesterase inhibitor + NDRI / CYP2D6 inhibitor | 0 |
| rivastigmine + atorvastatin | -1.495 | 1.495 | 0 | 4 | cholinesterase inhibitor + statin | 0 |
| donepezil + simvastatin | -1.442 | 1.442 | 0 | 5 | cholinesterase inhibitor + statin | 0 |
| rivastigmine + liraglutide | -1.389 | 1.389 | 0 | 6 | cholinesterase inhibitor + GLP-1 agonist | 0 |
| bupropion + simvastatin | -1.343 | 1.343 | 0 | 7 | NDRI / CYP2D6 inhibitor + statin | 0 |
| simvastatin + levetiracetam | -1.336 | 1.336 | 0 | 8 | statin + antiepileptic | 0 |
| rivastigmine + baricitinib | -1.334 | 1.334 | 0 | 9 | cholinesterase inhibitor + JAK inhibitor | 0 |
| rivastigmine + metformin | -1.332 | 1.332 | 0 | 10 | cholinesterase inhibitor + biguanide | 0 |

k = 3:

| team | energy | reward | penalty | rank | classes |
|---|---|---|---|---|---|
| rivastigmine + simvastatin + levetiracetam | -2.336 | 2.336 | 0 | 1 | cholinesterase inhibitor + statin + antiepileptic |
| rivastigmine + bupropion + simvastatin | -2.248 | 2.343 | 0.09511 | 2 | cholinesterase inhibitor + NDRI / CYP2D6 inhibitor + statin |
| rivastigmine + liraglutide + simvastatin | -2.122 | 2.122 | 0 | 3 | cholinesterase inhibitor + GLP-1 agonist + statin |
| rivastigmine + bupropion + levetiracetam | -2.12 | 2.215 | 0.09511 | 4 | cholinesterase inhibitor + NDRI / CYP2D6 inhibitor + antiepileptic |
| rivastigmine + atorvastatin + levetiracetam | -2.099 | 2.099 | 0 | 5 | cholinesterase inhibitor + statin + antiepileptic |
| rivastigmine + simvastatin + baricitinib | -2.066 | 2.066 | 0 | 6 | cholinesterase inhibitor + statin + JAK inhibitor |
| rivastigmine + metformin + simvastatin | -2.064 | 2.064 | 0 | 7 | cholinesterase inhibitor + biguanide + statin |
| donepezil + simvastatin + levetiracetam | -2.046 | 2.046 | 0 | 8 | cholinesterase inhibitor + statin + antiepileptic |
| rivastigmine + simvastatin + bumetanide | -2.024 | 2.024 | 0 | 9 | cholinesterase inhibitor + statin + loop diuretic |
| rivastigmine + bupropion + atorvastatin | -2.01 | 2.105 | 0.09511 | 10 | cholinesterase inhibitor + NDRI / CYP2D6 inhibitor + statin |

