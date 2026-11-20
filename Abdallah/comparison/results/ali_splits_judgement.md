# How good are the splits? (Ali's 10, our locked one, the 10 new ones)

Damage distance = how far a test's damage mix is from its whole class (0 = identical; the locked-test rule's measure). For comparison, a plain random test of the same size has a median distance shown in the last row.

| Split | Test signs | Photos | Speed 20 signs in test | Mean damage distance (classes 1-4) | Folds with no Speed 20 to check | Problems |
|---|---:|---:|---:|---:|---:|---|
| ali_01 | 35 | 1050 | 1 | 0.261 | 0 | none |
| ali_02 | 35 | 1050 | 1 | 0.196 | 0 | none |
| ali_03 | 35 | 1050 | 1 | 0.182 | 0 | none |
| ali_04 | 35 | 1050 | 1 | 0.261 | 0 | none |
| ali_05 | 35 | 1050 | 1 | 0.182 | 0 | none |
| ali_06 | 35 | 1050 | 1 | 0.236 | 0 | none |
| ali_07 | 35 | 1050 | 1 | 0.239 | 0 | none |
| ali_08 | 35 | 1050 | 1 | 0.271 | 0 | none |
| ali_09 | 35 | 1050 | 1 | 0.232 | 0 | none |
| ali_10 | 35 | 1050 | 1 | 0.243 | 0 | none |
| locked | 47 | 1410 | 2 | 0.013 | 0 | none |
| new01 | 47 | 1410 | 2 | 0.023 | 0 | none |
| new02 | 47 | 1410 | 2 | 0.022 | 0 | none |
| new03 | 47 | 1410 | 2 | 0.028 | 0 | none |
| new04 | 47 | 1410 | 2 | 0.027 | 0 | none |
| new05 | 47 | 1410 | 2 | 0.023 | 0 | none |
| new06 | 47 | 1410 | 2 | 0.025 | 0 | none |
| new07 | 47 | 1410 | 2 | 0.026 | 0 | none |
| new08 | 47 | 1410 | 2 | 0.021 | 0 | none |
| new09 | 47 | 1410 | 2 | 0.031 | 0 | none |
| new10 | 47 | 1410 | 2 | 0.024 | 0 | none |
| random 15% test (median) | | | | 0.211 | | |
| random 20% test (median) | | | | 0.180 | | |

**Coverage across tests**

| Family | Tests | Signs never tested (of 232) | Tested 2+ times | Speed 20 signs ever tested | Mean overlap between two tests |
|---|---:|---:|---:|---|---:|
| ali | 10 | 51 | 115 | 5 of 7 | 9% |
| new | 10 | 6 | 169 | 7 of 7 | 8% |

Locked + new tests together: 2 signs never tested; times tested: {'0': 2, '1': 41, '2': 102, '3': 76, '4': 11, '5': 0}
