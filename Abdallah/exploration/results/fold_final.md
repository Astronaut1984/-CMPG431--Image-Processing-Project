| Pipeline | Mean mistakes, all 43 | ali (10) | locked (3) | new (30) | 33 splits not used for screening* | Better / worse splits vs base | Mean weighted F1 | Clean photos: mistakes per 1,000 | Damaged photos: per 1,000 | Speed 20 read correctly |
|---|---|---|---|---|---|---|---|---|---|---|
| base_mc:digit | 36.37 | 38.30 | 30.67 | 36.30 | 35.82 | 0 / 0 | 0.99347 | 2.50 | 7.66 | 88.2% |
| base_mc:digit+anchor | 24.74 | 26.60 | 23.00 | 24.30 | 24.58 | 43 / 0 | 0.99558 | 1.66 | 5.22 | 92.7% |
| base_mc:anchor | 24.86 | 28.00 | 22.67 | 24.03 | 24.27 | 43 / 0 | 0.99555 | 1.03 | 5.44 | 92.1% |
| base_mc:digit+anchor+templates | 23.65 | 25.10 | 21.33 | 23.40 | 23.36 | 43 / 0 | 0.99578 | 1.35 | 5.07 | 93.0% |
| base_mc:digit+anchor+blackhat | 24.58 | 27.00 | 23.00 | 23.93 | 24.30 | 43 / 0 | 0.99561 | 1.66 | 5.18 | 92.8% |
| base_mc:digit+anchor+struct | 24.63 | 26.60 | 22.33 | 24.20 | 24.39 | 43 / 0 | 0.99560 | 1.35 | 5.29 | 92.7% |
| base_mc:digit+anchor+templates+blackhat | 23.79 | 25.60 | 21.67 | 23.40 | 23.39 | 43 / 0 | 0.99575 | 1.40 | 5.08 | 93.0% |
| base_mc:digit+anchor+templates+blackhat+struct | 23.77 | 25.30 | 21.33 | 23.50 | 23.39 | 43 / 0 | 0.99575 | 1.17 | 5.15 | 92.9% |
| base_mc:digit|digit12 | 36.49 | 37.80 | 28.00 | 36.90 | 36.18 | 13 / 18 | 0.99345 | 2.66 | 7.64 | 88.2% |
| base_mc:digit+anchor+templates|digit12 | 23.81 | 24.90 | 18.67 | 23.97 | 23.73 | 43 / 0 | 0.99575 | 1.52 | 5.05 | 93.0% |
| ring_mc:digit | 33.93 | 34.70 | 27.00 | 34.37 | 33.30 | 33 / 6 | 0.99391 | 2.35 | 7.14 | 89.0% |
| ring_mc:digit+anchor | 23.56 | 24.60 | 21.33 | 23.43 | 23.33 | 43 / 0 | 0.99580 | 1.59 | 4.97 | 93.3% |
| ring_mc:digit+anchor+templates | 22.51 | 24.20 | 21.67 | 22.03 | 22.33 | 43 / 0 | 0.99598 | 1.20 | 4.85 | 93.6% |
| ring_mc:digit+anchor+templates|digit12 | 22.44 | 24.10 | 18.67 | 22.27 | 22.21 | 43 / 0 | 0.99600 | 1.22 | 4.82 | 93.6% |
| ring_anc_mc:digit | 26.28 | 28.20 | 21.67 | 26.10 | 25.97 | 43 / 0 | 0.99530 | 1.79 | 5.54 | 92.0% |
| ring_anc_mc:digit+anchor | 24.00 | 25.60 | 22.33 | 23.63 | 23.88 | 43 / 0 | 0.99572 | 1.42 | 5.13 | 93.1% |
| ring_anc_mc:digit+anchor+templates | 23.28 | 25.30 | 23.00 | 22.63 | 23.15 | 43 / 0 | 0.99585 | 1.13 | 5.04 | 93.4% |
