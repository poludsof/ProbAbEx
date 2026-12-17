# Mix & match results

Source: `results.csv`

MNIST test images 1–5 (superpixels, 4×4 grid) and 1–2 (pixels); y = the CNN's prediction; ε = 0.1 (valid iff SDP ≥ 0.9); 1000 samples per SDP estimate during the search (fixed seed), final SDP from 10,000 fresh samples; time limit 300 s per search (superpixels) and 250 s (pixels).

## Summary

Mask size is in pixels. *all runs*: every result, including invalid and timed-out masks. *final-valid*: only results whose fresh 10,000-sample SDP is ≥ 0.9. Values are mean ± std over images (a single value if n = 1, – if none).

† = number of runs that hit the time limit (out of n); those runs returned no valid mask.

Lookahead + backward: backward search from the forward-lookahead result; its time and evaluations include the forward search. If the forward search found no valid mask, backward was not run and the row repeats the forward result.

| score | search | superpixels: n | superpixels: size, all runs [px] | superpixels: size, final-valid [px] | superpixels: time [s] | superpixels: % final-valid | pixels: n | pixels: size, all runs [px] | pixels: size, final-valid [px] | pixels: time [s] | pixels: % final-valid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| VAEAC | Forward (blind) | 5 | 384 ± 100 | 372 ± 111 | 1.5 | 80 | 2 | 359 ± 38 | 359 ± 38 | 11.5 | 100 |
| VAEAC | Forward (lookahead) | 5 | 90 ± 18 | 90 ± 18 | 3.3 | 100 | 2 | 13 ± 3 | 11 | 109.8 | 50 |
| VAEAC | Lookahead + backward | 5 | 86 ± 14 | 86 ± 14 | 3.6 | 100 | 2 | 13 ± 3 | 11 | 110.2 | 50 |
| Uniform | Forward (blind) | 5 | 618 ± 96 | 618 ± 96 | 0.8 | 100 | 2 | 650 ± 114 | 650 ± 114 | 20.0 | 100 |
| Uniform | Forward (lookahead) | 5 | 342 ± 222 | 392 ± 222 | 1.7 | 80 | 2 | 190 ± 6 | – | 250.7 †2/2 | 0 |
| Uniform | Lookahead + backward | 5 | 192 ± 60 | 192 ± 70 | 2.3 | 60 | 2 | 190 ± 6 | – | 250.7 †2/2 | 0 |

## Per image

size: in the search's own space (superpixels or pixels); px: the same mask in pixels. digit: the CNN's predicted digit, which the explanation is about. ✓/✗: final-valid. † = timed out.

| image | digit | score | search | space | size | px | SDP search | SDP final | final-valid | time [s] | evals |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 7 | VAEAC | Forward (blind) | superpixels | 29 | 464 | 0.994 | 0.9943 | ✓ | 0.9 | 30 |
| 1 | 7 | VAEAC | Forward (blind) | pixels | 386 | 386 | 0.922 | 0.9263 | ✓ | 12.8 | 387 |
| 1 | 7 | VAEAC | Forward (lookahead) | superpixels | 6 | 96 | 0.931 | 0.9264 | ✓ | 3.5 | 286 |
| 1 | 7 | VAEAC | Forward (lookahead) | pixels | 15 | 15 | 0.9 | 0.8977 | ✗ | 125.2 | 11671 |
| 1 | 7 | VAEAC | Lookahead + backward | superpixels | 6 | 96 | 0.931 | 0.9291 | ✓ | 3.7 | 293 |
| 1 | 7 | VAEAC | Lookahead + backward | pixels | 15 | 15 | 0.9 | 0.8971 | ✗ | 125.6 | 11687 |
| 1 | 7 | Uniform | Forward (blind) | superpixels | 38 | 608 | 0.991 | 0.9947 | ✓ | 0.2 | 39 |
| 1 | 7 | Uniform | Forward (blind) | pixels | 731 | 731 | 0.926 | 0.9217 | ✓ | 25.1 | 732 |
| 1 | 7 | Uniform | Forward (lookahead) | superpixels | 33 | 528 | 0.943 | 0.9421 | ✓ | 2.5 | 1123 |
| 1 | 7 | Uniform | Forward (lookahead) | pixels | 186 | 186 | 0.0 | 0.0 | ✗ | 250.4 † | 129404 |
| 1 | 7 | Uniform | Lookahead + backward | superpixels | 15 | 240 | 0.901 | 0.8906 | ✗ | 3.6 | 1580 |
| 1 | 7 | Uniform | Lookahead + backward | pixels | 186 | 186 | 0.0 | 0.0 | ✗ | 250.4 † | 129404 |
| 2 | 2 | VAEAC | Forward (blind) | superpixels | 15 | 240 | 0.906 | 0.9174 | ✓ | 0.7 | 16 |
| 2 | 2 | VAEAC | Forward (blind) | pixels | 332 | 332 | 0.908 | 0.9136 | ✓ | 10.2 | 333 |
| 2 | 2 | VAEAC | Forward (lookahead) | superpixels | 4 | 64 | 0.957 | 0.9681 | ✓ | 2.5 | 195 |
| 2 | 2 | VAEAC | Forward (lookahead) | pixels | 11 | 11 | 0.913 | 0.9165 | ✓ | 94.3 | 8581 |
| 2 | 2 | VAEAC | Lookahead + backward | superpixels | 4 | 64 | 0.957 | 0.9698 | ✓ | 2.8 | 200 |
| 2 | 2 | VAEAC | Lookahead + backward | pixels | 11 | 11 | 0.913 | 0.9193 | ✓ | 94.7 | 8593 |
| 2 | 2 | Uniform | Forward (blind) | superpixels | 29 | 464 | 0.969 | 0.9704 | ✓ | 0.1 | 30 |
| 2 | 2 | Uniform | Forward (blind) | pixels | 570 | 570 | 0.91 | 0.9041 | ✓ | 14.9 | 571 |
| 2 | 2 | Uniform | Forward (lookahead) | superpixels | 17 | 272 | 0.964 | 0.96 | ✓ | 1.5 | 715 |
| 2 | 2 | Uniform | Forward (lookahead) | pixels | 195 | 195 | 0.002 | 0.0001 | ✗ | 250.9 † | 134750 |
| 2 | 2 | Uniform | Lookahead + backward | superpixels | 10 | 160 | 0.927 | 0.9298 | ✓ | 1.8 | 824 |
| 2 | 2 | Uniform | Lookahead + backward | pixels | 195 | 195 | 0.002 | 0.0001 | ✗ | 250.9 † | 134750 |
| 3 | 1 | VAEAC | Forward (blind) | superpixels | 27 | 432 | 0.901 | 0.895 | ✗ | 2.0 | 28 |
| 3 | 1 | VAEAC | Forward (lookahead) | superpixels | 5 | 80 | 0.924 | 0.9265 | ✓ | 3.0 | 241 |
| 3 | 1 | VAEAC | Lookahead + backward | superpixels | 5 | 80 | 0.924 | 0.9223 | ✓ | 3.2 | 247 |
| 3 | 1 | Uniform | Forward (blind) | superpixels | 45 | 720 | 1.0 | 1.0 | ✓ | 1.2 | 46 |
| 3 | 1 | Uniform | Forward (lookahead) | superpixels | 39 | 624 | 0.953 | 0.9617 | ✓ | 2.6 | 1210 |
| 3 | 1 | Uniform | Lookahead + backward | superpixels | 17 | 272 | 0.919 | 0.9272 | ✓ | 4.1 | 1855 |
| 4 | 0 | VAEAC | Forward (blind) | superpixels | 29 | 464 | 0.936 | 0.9489 | ✓ | 2.3 | 30 |
| 4 | 0 | VAEAC | Forward (lookahead) | superpixels | 6 | 96 | 0.929 | 0.9359 | ✓ | 3.6 | 286 |
| 4 | 0 | VAEAC | Lookahead + backward | superpixels | 6 | 96 | 0.929 | 0.9318 | ✓ | 3.9 | 293 |
| 4 | 0 | Uniform | Forward (blind) | superpixels | 42 | 672 | 0.988 | 0.9903 | ✓ | 1.4 | 43 |
| 4 | 0 | Uniform | Forward (lookahead) | superpixels | 9 | 144 | 0.913 | 0.8918 | ✗ | 1.0 | 415 |
| 4 | 0 | Uniform | Lookahead + backward | superpixels | 9 | 144 | 0.913 | 0.8918 | ✗ | 1.0 | 425 |
| 5 | 4 | VAEAC | Forward (blind) | superpixels | 20 | 320 | 0.903 | 0.9041 | ✓ | 1.8 | 21 |
| 5 | 4 | VAEAC | Forward (lookahead) | superpixels | 7 | 112 | 0.94 | 0.9307 | ✓ | 4.0 | 330 |
| 5 | 4 | VAEAC | Lookahead + backward | superpixels | 6 | 96 | 0.909 | 0.9013 | ✓ | 4.4 | 344 |
| 5 | 4 | Uniform | Forward (blind) | superpixels | 39 | 624 | 0.916 | 0.9112 | ✓ | 1.1 | 40 |
| 5 | 4 | Uniform | Forward (lookahead) | superpixels | 9 | 144 | 0.921 | 0.9263 | ✓ | 0.9 | 415 |
| 5 | 4 | Uniform | Lookahead + backward | superpixels | 9 | 144 | 0.921 | 0.9263 | ✓ | 0.9 | 425 |
