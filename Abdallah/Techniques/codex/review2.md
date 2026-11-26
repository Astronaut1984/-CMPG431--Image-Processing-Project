OpenAI Codex v0.171.0
--------
workdir: G:\Study\CMP31\Image Processing\Project\-CMPG431--Image-Processing-Project\Abdallah
model: gpt-6.1-sol
provider: openai
approval: never
sandbox: read-only
reasoning effort: high
reasoning summaries: none
session id: 01a20565-7c3c-7ba3-908b-51ed8eb5ec1d
--------
user
Read-only code review. Files: Techniques/feats.py, Techniques/screen.py, Techniques/full.py, Techniques/round1.py, Techniques/round2.py
(they reuse exploration/common.py, exploration/opinions.py, pipeline/*, comparison/common.py, train.py).
Purpose: screening technique variants for a 5-class traffic-sign classifier on 5 fixed splits with grouped 5-fold CV
(photos of one physical sign = one track stay together; augmented copies follow their source track; split test photos must never be used in screening).
full.py must reproduce train.fit_model (comparison/run_abdallah.py protocol) when given the 'shipped' config in Techniques/configs.json.
Find real bugs only: leakage across folds/tests, wrong fold logic, wrong metric ("outside_pair" = errors that are not a 20<->30 swap),
gamma multiplier maths in screen.fit_predict vs full.GammaSVC, multi-crop offset handling in feats.build (crop param semantics vs pipeline.features),
anything making full.py differ from train.fit_model for the shipped config, and thread-safety issues. Give file:line, the concrete failure, and a fix.
Be brief (max 40 lines). Do not edit files.

codex
I’ll trace the screening and training paths, check the listed failure modes, and report concrete bugs with line numbers and fixes. I won’t edit files.

Did: scoped the read-only review.
exec
"C:\\WINDOWS\\System32\\WindowsPowerShell\\v1.0\\powershell.exe" -Command "Get-Location; rg --files -g AGENTS.md -g CLAUDE.md -g claude.md -g '*feats.py' -g '*screen.py' -g '*full.py' -g '*round1.py' -g '*round2.py' -g '*common.py' -g '*opinions.py' -g '*train.py' -g '*run_abdallah.py' -g '*configs.json' -g 'pipeline/**'" in G:\Study\CMP31\Image Processing\Project\-CMPG431--Image-Processing-Project\Abdallah
 succeeded in 1055ms:

train.py
comparison\run_full.py
comparison\run_abdallah.py
pipeline\features.py
pipeline\data.py
pipeline\config.py
pipeline\classifier.py
pipeline\augment.py
pipeline\pipeline.ipynb
pipeline\images.py
pipeline\training.py
pipeline\__init__.py
comparison\common.py
exploration\codex_opinions.py
pipeline\__pycache__\__init__.cpython-313.pyc
pipeline\__pycache__\images.cpython-313.pyc
pipeline\__pycache__\features.cpython-313.pyc
pipeline\__pycache__\config.cpython-313.pyc
pipeline\__pycache__\classifier.cpython-313.pyc
exploration\s1_screen.py
exploration\codex\run_screen.py
exploration\common.py
exploration\opinions.py
exploration\pair_screen.py
Path                                                                               
----                                                                               
G:\Study\CMP31\Image Processing\Project\-CMPG431--Image-Processing-Project\Abdallah



exec
"C:\\WINDOWS\\System32\\WindowsPowerShell\\v1.0\\powershell.exe" -Command "Get-Content 'C:/Users/LOQ/.codex/plugins/cache/claude-cowork/engineering/1.2.0/skills/code-review/SKILL.md'" in G:\Study\CMP31\Image Processing\Project\-CMPG431--Image-Processing-Project\Abdallah
 succeeded in 71ms:
---
name: code-review
description: Review code changes for security, performance, and correctness. Trigger with a PR URL or diff, "review this before I merge", "is this code safe?", or when checking a change for N+1 queries, injection risks, missing edge cases, or error handling gaps.
argument-hint: "<PR URL, diff, or file path>"
---

# /code-review

> If you see unfamiliar placeholders or need to check which tools are connected, see [CONNECTORS.md](../../CONNECTORS.md).

Review code changes with a structured lens on security, performance, correctness, and maintainability.

## Usage

```
/code-review <PR URL or file path>
```

Review the provided code changes: @$1

If no specific file or URL is provided, ask what to review.

## How It Works

```
â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
â”‚                      CODE REVIEW                                   â”‚
â”œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¤
â”‚  STANDALONE (always works)                                       â”‚
â”‚  âœ“ Paste a diff, PR URL, or point to files                      â”‚
â”‚  âœ“ Security audit (OWASP top 10, injection, auth)               â”‚
â”‚  âœ“ Performance review (N+1, memory leaks, complexity)           â”‚
â”‚  âœ“ Correctness (edge cases, error handling, race conditions)    â”‚
â”‚  âœ“ Style (naming, structure, readability)                        â”‚
â”‚  âœ“ Actionable suggestions with code examples                    â”‚
â”œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¤
â”‚  SUPERCHARGED (when you connect your tools)                      â”‚
â”‚  + Source control: Pull PR diff automatically                    â”‚
â”‚  + Project tracker: Link findings to tickets                     â”‚
â”‚  + Knowledge base: Check against team coding standards           â”‚
â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜
```

## Review Dimensions

### Security
- SQL injection, XSS, CSRF
- Authentication and authorization flaws
- Secrets or credentials in code
- Insecure deserialization
- Path traversal
- SSRF

### Performance
- N+1 queries
- Unnecessary memory allocations
- Algorithmic complexity (O(nÂ²) in hot paths)
- Missing database indexes
- Unbounded queries or loops
- Resource leaks

### Correctness
- Edge cases (empty input, null, overflow)
- Race conditions and concurrency issues
- Error handling and propagation
- Off-by-one errors
- Type safety

### Maintainability
- Naming clarity
- Single responsibility
- Duplication
- Test coverage
- Documentation for non-obvious logic

## Output

```markdown
## Code Review: [PR title or file]

### Summary
[1-2 sentence overview of the changes and overall quality]

### Critical Issues
| # | File | Line | Issue | Severity |
|---|------|------|-------|----------|
| 1 | [file] | [line] | [description] | ðŸ”´ Critical |

### Suggestions
| # | File | Line | Suggestion | Category |
|---|------|------|------------|----------|
| 1 | [file] | [line] | [description] | Performance |

### What Looks Good
- [Positive observations]

### Verdict
[Approve / Request Changes / Needs Discussion]
```

## If Connectors Available

If **~~source control** is connected:
- Pull the PR diff automatically from the URL
- Check CI status and test results

If **~~project tracker** is connected:
- Link findings to related tickets
- Verify the PR addresses the stated requirements

If **~~knowledge base** is connected:
- Check changes against team coding standards and style guides

## Tips

1. **Provide context** â€” "This is a hot path" or "This handles PII" helps me focus.
2. **Specify concerns** â€” "Focus on security" narrows the review.
3. **Include tests** â€” I'll check test coverage and quality too.

codex
I’m using the code-review skill to check correctness, protocol parity, and thread safety.

Did: loaded the review guidance.
exec
"C:\\WINDOWS\\System32\\WindowsPowerShell\\v1.0\\powershell.exe" -Command 'Get-ChildItem -Force; Get-ChildItem -LiteralPath Techniques -Force; $p = (Get-Location).Path; while ($p) { foreach ($n in @('"'AGENTS.md','CLAUDE.md','claude.md')) { "'$f = Join-Path $p $n; if (Test-Path -LiteralPath $f) { Write-Output $f; Get-Content -LiteralPath $f } }; $parent = Split-Path $p -Parent; if ($parent -eq $p) { break }; $p = $parent }; rg --files --hidden --no-ignore -g AGENTS.md -g CLAUDE.md -g claude.md Techniques exploration pipeline comparison' in G:\Study\CMP31\Image Processing\Project\-CMPG431--Image-Processing-Project\Abdallah
 exited 1 in 168ms:


    Directory: G:\Study\CMP31\Image Processing\Project\-CMPG431--Image-Processing-Project\Abdallah


Mode                 LastWriteTime         Length Name                                                                 
----                 -------------         ------ ----                                                                 
d-----        10/29/2026   7:22 PM                .venv-training                                                       
d-----        11/20/2026   4:29 PM                ali                                                                  
d-----        11/22/2026   8:35 PM                comparison                                                           
d-----        11/22/2026   9:49 PM                Docs                                                                 
d-----        11/20/2026   8:30 PM                exploration                                                          
d-----        11/20/2026  10:13 AM                images                                                               
d-----        11/16/2026   1:53 PM                locked_test                                                          
d-----        11/16/2026   1:10 PM                pipeline                                                             
d-----        11/20/2026  11:28 AM                research                                                             
d-----        11/22/2026  11:54 PM                Techniques                                                           
d-----        11/16/2026   1:27 PM                Tests                                                                
-a----        11/22/2026  10:25 PM            214 .gitignore                                                           
-a----        11/22/2026   8:41 PM         403629 AbdallahComparison.pdf                                               
-a----        11/22/2026   9:44 PM         248066 Comparison.pdf                                                       
-a----        10/21/2026  11:39 AM              8 dummy.txt                                                            
-a----        11/20/2026   8:30 PM         295726 Exploration.pdf                                                      
-a----        10/29/2026   8:52 PM        9595720 model.joblib                                                         
-a----        10/29/2026   7:27 PM        9996684 model_before_holdout.joblib                                          
-a----        10/21/2026  11:07 PM        9953500 model_before_retrain_20261029.joblib                                 
-a----        11/19/2026  10:42 PM       10035532 model_candidate_all.joblib                                           
-a----        10/21/2026  12:58 PM       47768896 model_v1_old_pipeline.joblib                                         
-a----        10/21/2026   9:06 PM           2429 predict.py                                                           
-a----        10/21/2026  11:50 AM             95 requirements.txt                                                     
-a----        11/20/2026  11:27 AM         195998 results.pdf                                                          
-a----        10/29/2026   9:05 PM           9959 train.py                                                             


    Directory: G:\Study\CMP31\Image Processing\Project\-CMPG431--Image-Processing-Project\Abdallah\Techniques


Mode                 LastWriteTime         Length Name                                                                 
----                 -------------         ------ ----                                                                 
d-----        11/22/2026  11:54 PM                catboost_info                                                        
d-----        11/23/2026  12:34 AM                codex                                                                
d-----        11/23/2026  12:30 AM                results                                                              
-a----        11/22/2026  10:17 PM            533 configs.json                                                         
-a----        11/22/2026   9:52 PM          10255 feats.py                                                             
-a----        11/22/2026   9:58 PM           8795 full.py                                                              
-a----        11/22/2026  10:02 PM           4660 round1.py                                                            
-a----        11/22/2026  10:02 PM           1843 round2.py                                                            
-a----        11/22/2026  10:02 PM            283 run_all.sh                                                           
-a----        11/22/2026   9:53 PM           7024 screen.py                                                            
-a----        11/22/2026   9:53 PM            256 SPLITS.md                                                            
-a----        11/22/2026   9:53 PM              0 __init__.py                                                          



exec
"C:\\WINDOWS\\System32\\WindowsPowerShell\\v1.0\\powershell.exe" -Command '$files = @('"'Techniques/feats.py','Techniques/screen.py','Techniques/full.py','Techniques/round1.py','Techniques/round2.py','Techniques/configs.json'); foreach ("'$f in $files) { Write-Output "FILE $f"; $i=0; Get-Content -LiteralPath $f | ForEach-Object { $i++; '"'{0,4}: {1}' -f "'$i,$_ } }' in G:\Study\CMP31\Image Processing\Project\-CMPG431--Image-Processing-Project\Abdallah
 succeeded in 334ms:
FILE Techniques/feats.py
   1: """
   2: feats.py - parametric feature builder for the technique search.
   3: 
   4: A feature recipe is a dict (stored as a string key in the results), e.g.
   5:     {"crop": .15, "size": 48, "contrast": "eq", "denoise": None,
   6:      "blocks": [("hog", "gray", 8, 18, True), ("hog", "red", 8, 18, True), ("lbp", 2, 4)]}
   7: build(recipe) returns feature_fn(img, crop=...) -> float32 vector.
   8: 
   9: Blocks (channel = gray | red | sat | laba | labb | hue_red | blackhat | ring):
  10:     ("hog", channel, cell, bins, signed)
  11:     ("lbp", radius, grid)             uniform LBP on the contrast-fixed gray
  12:     ("ltp", radius, grid, t)          local ternary patterns (two LBP halves)
  13:     ("chist", space, bins, grid)      colour histogram per cell (hsv | lab | rgb)
  14:     ("gabor", n_freq, n_orient, grid) mean |response| per cell
  15:     ("hu",)                           Hu moments of the red mask and the dark ink mask
  16:     ("zernike", order)                Zernike moments of the equalised gray (in a disc)
  17:     ("thumb", channel, side)          small resized image
  18:     ("proj", channel, n)              row and column ink projections
  19: The whole recipe reproduces pipeline.features.stage1_features with the default dict
  20: (checked in check_base()).
  21: """
  22: import functools
  23: import math
  24: 
  25: import cv2
  26: import numpy as np
  27: 
  28: from pipeline.features import UNIFORM_LUT, lbp_histograms, _hog
  29: from pipeline.images import crop_border, redness, to_bgr
  30: 
  31: BASE = {"crop": .15, "size": 48, "contrast": "eq", "denoise": None, "align": None,
  32:         "blocks": [("hog", "gray", 8, 18, True), ("hog", "red", 8, 18, True), ("lbp", 2, 4)]}
  33: 
  34: 
  35: def recipe(**kw):
  36:     r = dict(BASE)
  37:     r.update(kw)
  38:     return r
  39: 
  40: 
  41: def key(r):
  42:     return repr(sorted((k, v) for k, v in r.items()))
  43: 
  44: 
  45: @functools.lru_cache(maxsize=64)
  46: def _hog_desc(size, cell, bins, signed):
  47:     return _hog((size, size), cell, bins, signed)
  48: 
  49: 
  50: def _contrast(gray, how):
  51:     if how in (None, "none"):
  52:         return gray
  53:     if how == "eq":
  54:         return cv2.equalizeHist(gray)
  55:     if how.startswith("clahe"):                          # clahe:<clip>:<tile>
  56:         _, clip, tile = how.split(":")
  57:         return cv2.createCLAHE(float(clip), (int(tile), int(tile))).apply(gray)
  58:     if how == "stretch":
  59:         lo, hi = np.percentile(gray, (2, 98))
  60:         return np.clip((gray.astype(np.float32) - lo) * 255 / max(hi - lo, 1), 0, 255).astype(np.uint8)
  61:     if how == "eqclahe":
  62:         return cv2.createCLAHE(2.0, (4, 4)).apply(cv2.equalizeHist(gray))
  63:     raise ValueError(how)
  64: 
  65: 
  66: def _denoise(bgr, how):
  67:     if how is None:
  68:         return bgr
  69:     if how == "median":
  70:         return cv2.medianBlur(bgr, 3)
  71:     if how == "bilateral":
  72:         return cv2.bilateralFilter(bgr, 5, 30, 5)
  73:     if how == "gauss":
  74:         return cv2.GaussianBlur(bgr, (3, 3), 0.7)
  75:     if how == "unsharp":
  76:         b = cv2.GaussianBlur(bgr, (0, 0), 1.0)
  77:         return cv2.addWeighted(bgr, 1.6, b, -0.6, 0)
  78:     raise ValueError(how)
  79: 
  80: 
  81: def _align(bgr, how):
  82:     """'red': shift the crop so the redness centre of mass is in the middle (scale unchanged)."""
  83:     if how is None:
  84:         return bgr
  85:     r = redness(bgr).astype(np.float32)
  86:     m = cv2.moments(r)
  87:     if m["m00"] < 1e-3 * r.size * 255:
  88:         return bgr
  89:     h, w = r.shape
  90:     dx, dy = w / 2 - m["m10"] / m["m00"], h / 2 - m["m01"] / m["m00"]
  91:     lim = 0.08 * w
  92:     dx, dy = float(np.clip(dx, -lim, lim)), float(np.clip(dy, -lim, lim))
  93:     M = np.float32([[1, 0, dx], [0, 1, dy]])
  94:     return cv2.warpAffine(bgr, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
  95: 
  96: 
  97: def _channel(sign, gray, name):
  98:     if name == "gray":
  99:         return gray
 100:     if name == "red":
 101:         return redness(sign)
 102:     if name == "sat":
 103:         return cv2.cvtColor(sign, cv2.COLOR_BGR2HSV)[..., 1]
 104:     if name in ("laba", "labb"):
 105:         lab = cv2.cvtColor(sign, cv2.COLOR_BGR2LAB)
 106:         return lab[..., 1 if name == "laba" else 2]
 107:     if name == "blue":
 108:         f = sign.astype(np.float32)
 109:         v = (f[..., 0] - np.maximum(f[..., 1], f[..., 2])) / (f.sum(2) + 1) * 3
 110:         return (np.clip(v, 0, 1) * 255).astype(np.uint8)
 111:     if name == "blackhat":
 112:         k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
 113:         return cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k)
 114:     if name == "tophat":
 115:         k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
 116:         return cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k)
 117:     raise ValueError(name)
 118: 
 119: 
 120: def _ltp(gray, r, grid, t):
 121:     g = gray.astype(np.int16)
 122:     c = g[r:-r, r:-r]
 123:     H, W = g.shape
 124:     nb = [(-r, -r), (-r, 0), (-r, r), (0, r), (r, r), (r, 0), (r, -r), (0, -r)]
 125:     up = np.zeros_like(c, np.uint8)
 126:     lo = np.zeros_like(c, np.uint8)
 127:     for i, (dy, dx) in enumerate(nb):
 128:         n = g[r + dy:H - r + dy, r + dx:W - r + dx]
 129:         up |= (n >= c + t).astype(np.uint8) << i
 130:         lo |= (n <= c - t).astype(np.uint8) << i
 131:     out = []
 132:     for code in (up, lo):
 133:         p = UNIFORM_LUT[code]
 134:         h, w = p.shape
 135:         for gy in range(grid):
 136:             for gx in range(grid):
 137:                 cell = p[gy * h // grid:(gy + 1) * h // grid, gx * w // grid:(gx + 1) * w // grid]
 138:                 hist = np.bincount(cell.ravel(), minlength=59).astype(np.float32)
 139:                 out.append(hist / max(hist.sum(), 1))
 140:     e = np.concatenate(out)
 141:     return e / (np.linalg.norm(e) + 1e-6) * np.sqrt(len(e))
 142: 
 143: 
 144: def _grid_cells(a, grid):
 145:     h, w = a.shape[:2]
 146:     for gy in range(grid):
 147:         for gx in range(grid):
 148:             yield a[gy * h // grid:(gy + 1) * h // grid, gx * w // grid:(gx + 1) * w // grid]
 149: 
 150: 
 151: def _chist(sign, space, bins, grid):
 152:     if space == "hsv":
 153:         c = cv2.cvtColor(sign, cv2.COLOR_BGR2HSV)
 154:         rng = [(0, 180), (0, 256), (0, 256)]
 155:     elif space == "lab":
 156:         c = cv2.cvtColor(sign, cv2.COLOR_BGR2LAB)
 157:         rng = [(0, 256)] * 3
 158:     else:
 159:         c = sign
 160:         rng = [(0, 256)] * 3
 161:     out = []
 162:     for cell in _grid_cells(c, grid):
 163:         for ch in range(3):
 164:             h = np.histogram(cell[..., ch], bins, rng[ch])[0].astype(np.float32)
 165:             out.append(h / max(h.sum(), 1))
 166:     e = np.concatenate(out)
 167:     return e / (np.linalg.norm(e) + 1e-6) * np.sqrt(len(e))
 168: 
 169: 
 170: @functools.lru_cache(maxsize=8)
 171: def _gabor_bank(nf, no, size):
 172:     ks = []
 173:     for f in range(nf):
 174:         lam = 4.0 * (1.6 ** f)
 175:         for o in range(no):
 176:             th = math.pi * o / no
 177:             k = cv2.getGaborKernel((11, 11), 0.56 * lam, th, lam, 0.5, 0, ktype=cv2.CV_32F)
 178:             ks.append(k - k.mean())
 179:     return ks
 180: 
 181: 
 182: def _gabor(gray, nf, no, grid):
 183:     g = gray.astype(np.float32) / 255
 184:     out = []
 185:     for k in _gabor_bank(nf, no, gray.shape[0]):
 186:         r = np.abs(cv2.filter2D(g, -1, k))
 187:         out.extend(c.mean() for c in _grid_cells(r, grid))
 188:     e = np.array(out, np.float32)
 189:     return e / (np.linalg.norm(e) + 1e-6) * np.sqrt(len(e))
 190: 
 191: 
 192: def _hu(sign, gray):
 193:     red = (redness(sign) > 60).astype(np.uint8)
 194:     ink = (gray < np.percentile(gray, 25)).astype(np.uint8)
 195:     out = []
 196:     for m in (red, ink):
 197:         h = cv2.HuMoments(cv2.moments(m, True)).ravel()
 198:         out.append(-np.sign(h) * np.log10(np.abs(h) + 1e-30))
 199:     return np.clip(np.concatenate(out), -40, 40).astype(np.float32) / 10
 200: 
 201: 
 202: @functools.lru_cache(maxsize=4)
 203: def _zernike_basis(n_max, size):
 204:     yy, xx = np.mgrid[:size, :size].astype(np.float64)
 205:     x = (2 * xx - size + 1) / size
 206:     y = (2 * yy - size + 1) / size
 207:     rho, th = np.hypot(x, y), np.arctan2(y, x)
 208:     mask = rho <= 1
 209:     basis = []
 210:     for n in range(n_max + 1):
 211:         for m in range(0, n + 1):
 212:             if (n - m) % 2:
 213:                 continue
 214:             R = np.zeros_like(rho)
 215:             for s in range((n - m) // 2 + 1):
 216:                 R += ((-1) ** s * math.factorial(n - s) /
 217:                       (math.factorial(s) * math.factorial((n + m) // 2 - s) * math.factorial((n - m) // 2 - s))) * rho ** (n - 2 * s)
 218:             basis.append((R * np.exp(-1j * m * th) * mask).astype(np.complex64))
 219:     return np.stack(basis)
 220: 
 221: 
 222: def _zernike(gray, order):
 223:     g = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
 224:     B = _zernike_basis(order, 32)
 225:     z = np.abs((B * g[None]).sum((1, 2))) / (g.sum() + 1e-6)
 226:     return (z * 10).astype(np.float32)
 227: 
 228: 
 229: def _proj(ch, n):
 230:     a = ch.astype(np.float32) / 255
 231:     r = cv2.resize(a.mean(1, keepdims=True), (1, n), interpolation=cv2.INTER_AREA).ravel()
 232:     c = cv2.resize(a.mean(0, keepdims=True), (n, 1), interpolation=cv2.INTER_AREA).ravel()
 233:     return np.concatenate([r, c]) * 4
 234: 
 235: 
 236: def build(r):
 237:     size = r["size"]
 238: 
 239:     def fn(img, crop=None):
 240:         c = r["crop"] if crop is None else (r["crop"] + crop - 0.15)   # multi-crop copies keep their offset
 241:         sign = cv2.resize(crop_border(to_bgr(img), c), (size, size), interpolation=cv2.INTER_AREA)
 242:         sign = _align(_denoise(sign, r["denoise"]), r.get("align"))
 243:         gray = _contrast(cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY), r["contrast"])
 244:         out = []
 245:         for b in r["blocks"]:
 246:             t = b[0]
 247:             if t == "hog":
 248:                 _, ch, cell, bins, signed = b
 249:                 out.append(_hog_desc(size, cell, bins, signed).compute(_channel(sign, gray, ch)).ravel())
 250:             elif t == "lbp":
 251:                 out.append(lbp_histograms(gray, b[1], b[2]))
 252:             elif t == "ltp":
 253:                 out.append(_ltp(gray, b[1], b[2], b[3]))
 254:             elif t == "chist":
 255:                 out.append(_chist(sign, b[1], b[2], b[3]))
 256:             elif t == "gabor":
 257:                 out.append(_gabor(gray, b[1], b[2], b[3]))
 258:             elif t == "hu":
 259:                 out.append(_hu(sign, gray))
 260:             elif t == "zernike":
 261:                 out.append(_zernike(gray, b[1]))
 262:             elif t == "thumb":
 263:                 out.append(cv2.resize(_channel(sign, gray, b[1]), (b[2], b[2]), interpolation=cv2.INTER_AREA).ravel() / 64.0)
 264:             elif t == "proj":
 265:                 out.append(_proj(_channel(sign, gray, b[1]), b[2]))
 266:             else:
 267:                 raise ValueError(t)
 268:         return np.concatenate([np.asarray(o, np.float32).ravel() for o in out])
 269:     return fn
 270: 
 271: 
 272: def check_base(n=50):
 273:     from exploration.common import photos
 274:     from pipeline.features import stage1_features
 275:     ims = photos()[0]
 276:     f = build(BASE)
 277:     return max(float(np.abs(f(ims[i]) - stage1_features(ims[i])).max()) for i in range(0, 6960, 6960 // n))
FILE Techniques/screen.py
   1: """
   2: screen.py - fold-only screening on the 5 chosen splits (seed 20261122, see SPLITS.md).
   3: 
   4: Stage-1 screen ("s1"): 5-class model on originals (+ optional train copies) of the 4 training folds,
   5: predicts the 5th fold. Scores: total mistakes and mistakes outside the 20/30 pair.
   6: Pair screen ("pair"): 20-vs-30 model on true Speed 20/30 photos only; scores pair mistakes.
   7: One PCA per (feature, split, fold) is shared by every classifier tried on it.
   8: Test photos of each split are never touched here.
   9: """
  10: import hashlib
  11: import json
  12: import os
  13: import pathlib
  14: import sys
  15: import time
  16: 
  17: HERE = pathlib.Path(__file__).resolve().parent
  18: sys.path.insert(0, str(HERE.parent))
  19: os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
  20: from exploration import common as E  # noqa: E402  (sets thread limits)
  21: import numpy as np  # noqa: E402
  22: 
  23: SPLITS = ['ali_08', 'locked_s2', 'new04_s0', 'new06_s0', 'new08_s0']
  24: OUT = HERE / "results" / "screen"
  25: OUT.mkdir(parents=True, exist_ok=True)
  26: 
  27: 
  28: def model(spec):
  29:     from sklearn.svm import SVC, LinearSVC
  30:     from sklearn.linear_model import LogisticRegression
  31:     from sklearn.neighbors import KNeighborsClassifier
  32:     from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
  33:     from sklearn.neural_network import MLPClassifier
  34:     t = spec[0]
  35:     if t == "svm":            # ("svm", k, C, gamma_mult, kernel)
  36:         return SVC(C=spec[2], kernel=spec[4], gamma="scale", class_weight="balanced", cache_size=200), spec[3]
  37:     if t == "linsvm":
  38:         return LinearSVC(C=spec[2], class_weight="balanced", max_iter=5000), None
  39:     if t == "logreg":
  40:         return LogisticRegression(C=spec[2], class_weight="balanced", max_iter=3000), None
  41:     if t == "knn":
  42:         return KNeighborsClassifier(spec[2], weights=spec[3]), None
  43:     if t == "rf":
  44:         return RandomForestClassifier(spec[2], max_features=spec[3], class_weight="balanced_subsample", n_jobs=4, random_state=0), None
  45:     if t == "et":
  46:         return ExtraTreesClassifier(spec[2], max_features=spec[3], class_weight="balanced_subsample", n_jobs=4, random_state=0), None
  47:     if t == "mlp":
  48:         return MLPClassifier(spec[2], alpha=spec[3], max_iter=400, early_stopping=False, random_state=0), None
  49:     if t == "cat":
  50:         from catboost import CatBoostClassifier
  51:         return CatBoostClassifier(iterations=spec[2], depth=spec[3], learning_rate=spec[4], auto_class_weights="SqrtBalanced",
  52:                                   thread_count=6, verbose=0, random_seed=0), None
  53:     raise ValueError(t)
  54: 
  55: 
  56: def fit_predict(spec, Ztr, ytr, Zva):
  57:     k = spec[1]
  58:     A, B = (Ztr, Zva) if k is None else (Ztr[:, :k], Zva[:, :k])
  59:     if spec[0] == "lda_knn":                      # ("lda_knn", k, n_neighbors)
  60:         from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
  61:         from sklearn.neighbors import KNeighborsClassifier
  62:         lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(A, ytr)
  63:         return KNeighborsClassifier(spec[2]).fit(lda.transform(A), ytr).predict(lda.transform(B))
  64:     if spec[0] == "lda":
  65:         from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
  66:         return LinearDiscriminantAnalysis(solver="eigen", shrinkage=spec[2]).fit(A, ytr).predict(B)
  67:     m, gm = model(spec)
  68:     if spec[0] in ("logreg", "linsvm", "knn", "mlp"):
  69:         sd = A.std(0) + 1e-6
  70:         A, B = A / sd, B / sd
  71:     if gm is not None:
  72:         m.set_params(gamma=gm / (A.shape[1] * A.var()))
  73:     m.fit(A, ytr)
  74:     return np.asarray(m.predict(B)).ravel().astype(int)
  75: 
  76: 
  77: def tag(kind, rec, spec, copies):
  78:     s = json.dumps([kind, rec, spec, copies], sort_keys=True, default=str)
  79:     return hashlib.md5(s.encode()).hexdigest()[:12]
  80: 
  81: 
  82: def run(kind, rec, specs, copies=False, name="", kmax=384, feature_fn=None):
  83:     """Evaluate all classifier specs on one feature recipe; skips specs already stored."""
  84:     from Techniques import feats as FE
  85:     todo = [s for s in specs if not (OUT / f"{tag(kind, rec, s, copies)}.json").exists()]
  86:     if not todo:
  87:         return
  88:     t0 = time.time()
  89:     images, y, groups, _ = E.photos()
  90:     fn = feature_fn or FE.build(rec)
  91:     pair = kind == "pair"
  92:     keep = np.isin(y, E.PAIR) if pair else np.ones(len(y), bool)
  93:     idx = np.flatnonzero(keep)
  94:     from joblib import Parallel, delayed
  95:     X = np.stack(Parallel(8, backend="threading")(delayed(fn)(images[i]) for i in idx)).astype(np.float32)
  96:     if copies:
  97:         src, extra, _ = E.copies()
  98:         ce = np.flatnonzero(np.isin(y[src], E.PAIR)) if pair else np.arange(len(src))
  99:         XC = np.stack(Parallel(8, backend="threading")(delayed(fn)(extra[j]) for j in ce)).astype(np.float32)
 100:         csrc = src[ce]
 101:     t_feat = time.time() - t0
 102:     preds = {tuple(s): {} for s in todo}
 103:     for sid, sp in E.split_by_id(SPLITS).items():
 104:         fop = E.fold_of_photo(sp, groups)[idx]
 105:         for k in range(1, 6):
 106:             tr, va = np.flatnonzero((fop > 0) & (fop != k)), np.flatnonzero(fop == k)
 107:             Xtr, ytr = X[tr], y[idx][tr]
 108:             if copies:
 109:                 ctr = np.isin(groups[csrc], groups[idx][tr])
 110:                 Xtr, ytr = np.vstack([Xtr, XC[ctr]]), np.concatenate([ytr, y[csrc][ctr]])
 111:             p = E.LeanPCA(min(kmax, X.shape[1])).fit(Xtr, np.arange(len(Xtr)))
 112:             Ztr, Zva = p.transform(Xtr), p.transform(X[va])
 113:             raw = any(s[1] == "raw" for s in todo)
 114:             if raw:
 115:                 mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
 116:             for s in todo:
 117:                 if s[1] == "raw":
 118:                     pr = fit_predict(tuple([s[0], None] + list(s[2:])), (Xtr - mu) / sd, ytr, (X[va] - mu) / sd)
 119:                 else:
 120:                     pr = fit_predict(s, Ztr, ytr, Zva)
 121:                 d = preds[tuple(s)].setdefault(sid, np.full(len(idx), -1))
 122:                 d[va] = pr
 123:         E.log(f"  {name} {sid} done ({time.time() - t0:.0f}s)")
 124:     for s in todo:
 125:         res = {"kind": kind, "name": name, "recipe": rec, "spec": list(s), "copies": copies, "splits": {},
 126:                "feat_dims": X.shape[1], "feat_seconds": t_feat}
 127:         tot = out = 0
 128:         for sid, pr in preds[tuple(s)].items():
 129:             m = pr >= 0
 130:             yt = y[idx][m]
 131:             wrong = pr[m] != yt
 132:             pairswap = np.isin(yt, E.PAIR) & np.isin(pr[m], E.PAIR)
 133:             res["splits"][sid] = {"errors": int(wrong.sum()), "outside_pair": int((wrong & ~pairswap).sum()),
 134:                                   "wrong_idx": idx[m][wrong].tolist(), "wrong_pred": pr[m][wrong].tolist()}
 135:             tot += int(wrong.sum()); out += int((wrong & ~pairswap).sum())
 136:         res["errors_mean"] = tot / len(SPLITS)
 137:         res["outside_mean"] = out / len(SPLITS)
 138:         res["seconds"] = time.time() - t0
 139:         (OUT / f"{tag(kind, rec, s, copies)}.json").write_text(json.dumps(res, default=str))
 140:         E.log(f"{kind} {name} {s}: errors {res['errors_mean']:.1f}, outside pair {res['outside_mean']:.1f}")
 141: 
 142: 
 143: def table(kind=None):
 144:     rows = [json.loads(p.read_text()) for p in OUT.glob("*.json")]
 145:     return [r for r in rows if kind is None or r["kind"] == kind]
FILE Techniques/full.py
   1: """
   2: full.py - a candidate pipeline end to end, same protocol as comparison/run_abdallah.py, on the 5 splits.
   3: 
   4:     py -3.13 -m Techniques.full <config name> [--tests]        (from Abdallah/)
   5: 
   6: Training rows = train.py recipe: originals + Speed 20 jitter x10 + one defect copy each + 12%/18% crop
   7: copies; copies follow their source sign. Model = train.fit_model structure (stage 1, stage-2 specialist,
   8: logistic combiner fitted on inner 5-fold grouped out-of-fold scores) with swappable features/classifiers.
   9: Folds always; --tests also fits one model per split on all non-test signs and scores its test + the
  10: outside test (only for finalists, after FINALISTS.md is written).
  11: Writes Techniques/results/full/<name>.json in the comparison layout.
  12: """
  13: import argparse
  14: import functools
  15: import json
  16: import os
  17: import pathlib
  18: import sys
  19: import time
  20: 
  21: HERE = pathlib.Path(__file__).resolve().parent
  22: sys.path.insert(0, str(HERE.parent))
  23: os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
  24: from exploration import common as E  # noqa: E402
  25: import numpy as np  # noqa: E402
  26: from joblib import Parallel, delayed  # noqa: E402
  27: from sklearn.decomposition import PCA  # noqa: E402
  28: from sklearn.linear_model import LogisticRegression  # noqa: E402
  29: from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402
  30: from sklearn.pipeline import make_pipeline  # noqa: E402
  31: from sklearn.preprocessing import StandardScaler  # noqa: E402
  32: from sklearn.svm import SVC  # noqa: E402
  33: 
  34: from comparison import common as C  # noqa: E402
  35: from pipeline.config import MULTI_CROPS, PAIR  # noqa: E402
  36: from pipeline.images import decode_image  # noqa: E402
  37: from Techniques import feats as F  # noqa: E402
  38: from Techniques.screen import SPLITS  # noqa: E402
  39: 
  40: OUT = HERE / "results" / "full"
  41: OUT.mkdir(parents=True, exist_ok=True)
  42: 
  43: 
  44: class GammaSVC(SVC):
  45:     """SVC whose gamma = mult / (n_features * X.var()) ('scale' times a multiplier)."""
  46: 
  47:     def __init__(self, mult=1.0, C=10.0, kernel="rbf", degree=3, class_weight="balanced", cache_size=200):
  48:         super().__init__(C=C, kernel=kernel, degree=degree, class_weight=class_weight, cache_size=cache_size)
  49:         self.mult = mult
  50: 
  51:     def fit(self, X, y, sample_weight=None):
  52:         self.gamma = self.mult / (X.shape[1] * X.var()) if self.mult != 1.0 else "scale"
  53:         return super().fit(X, y, sample_weight)
  54: 
  55: 
  56: def make_model(spec):
  57:     """spec = {"pca": k, "C": c, "gamma": mult, "kernel": "rbf"} -> scaler -> PCA -> SVM."""
  58:     steps = [StandardScaler()]
  59:     if spec.get("pca"):
  60:         steps.append(PCA(n_components=spec["pca"], svd_solver="randomized", random_state=0))
  61:     if spec.get("gamma", 1.0) == 1.0 and spec.get("kernel", "rbf") == "rbf":
  62:         steps.append(SVC(C=spec.get("C", 10.0), gamma="scale", class_weight="balanced"))
  63:     else:
  64:         steps.append(GammaSVC(spec.get("gamma", 1.0), spec.get("C", 10.0), spec.get("kernel", "rbf")))
  65:     return make_pipeline(*steps)
  66: 
  67: 
  68: def pair_score(m, X):
  69:     svc = m[-1]
  70:     old = svc.decision_function_shape
  71:     svc.decision_function_shape = "ovo"
  72:     try:
  73:         return m.decision_function(X)[:, 0]
  74:     finally:
  75:         svc.decision_function_shape = old
  76: 
  77: 
  78: class TwoStage:
  79:     def __init__(self, cfg, combiner):
  80:         self.cfg, self.combiner = cfg, combiner
  81: 
  82:     def fit(self, X1, Y, X2p, Yp):
  83:         self.s1 = make_model(self.cfg["s1_model"]).fit(X1, Y)
  84:         self.s2 = make_model(self.cfg["s2_model"]).fit(X2p, Yp)
  85:         return self
  86: 
  87:     def predict(self, X1, X2):
  88:         pred = self.s1.predict(X1).astype(int)
  89:         r = np.isin(pred, PAIR)
  90:         if r.any() and self.cfg.get("two_stage", True):
  91:             S = np.c_[pair_score(self.s1, X1[r]), self.s2.decision_function(X2[r])]
  92:             if self.cfg.get("combiner", "logistic") == "specialist":
  93:                 is30 = (S[:, 1] < 0).astype(int)
  94:             else:
  95:                 is30 = self.combiner.predict(S)
  96:             pred[r] = np.where(is30 == 1, PAIR[1], PAIR[0])
  97:         return pred
  98: 
  99: 
 100: def fit_model(cfg, X1, X2, Y, G, y, groups):
 101:     pair = np.isin(Y, PAIR)
 102:     combiner = None
 103:     if cfg.get("two_stage", True) and cfg.get("combiner", "logistic") == "logistic":
 104:         orig = np.flatnonzero(np.isin(y, PAIR))
 105:         sc, is30 = [], []
 106:         for _, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(orig, y[orig], groups[orig]):
 107:             keep = ~np.isin(G, groups[orig[te]])
 108:             s1 = make_model(cfg["s1_model"]).fit(X1[keep], Y[keep])
 109:             s2 = make_model(cfg["s2_model"]).fit(X2[keep & pair], Y[keep & pair])
 110:             rows = orig[te]
 111:             sc.append(np.c_[pair_score(s1, X1[rows]), s2.decision_function(X2[rows])])
 112:             is30.append(y[rows] == PAIR[1])
 113:         combiner = LogisticRegression(C=1.0).fit(np.vstack(sc), np.concatenate(is30).astype(int))
 114:     return TwoStage(cfg, combiner).fit(X1, Y, X2[pair], Y[pair])
 115: 
 116: 
 117: def ext(fn, ims):
 118:     return np.stack(Parallel(8, backend="threading")(delayed(fn)(im) for im in ims)).astype(np.float32)
 119: 
 120: 
 121: def stage2_fn(cfg):
 122:     from exploration import opinions as O
 123:     parts = [getattr(O, p) if isinstance(p, str) else F.build(p) for p in cfg["s2_feats"]]
 124: 
 125:     def fn(img, crop=0.15):
 126:         return np.concatenate([np.asarray(p(img, crop=crop), np.float32).ravel() for p in parts])
 127:     return fn
 128: 
 129: 
 130: def rows_for(cfg):
 131:     images, y, groups, _ = E.photos()
 132:     src, extra, _ = E.copies()
 133:     f1, f2 = F.build(cfg["s1_recipe"]), stage2_fn(cfg)
 134:     X1 = [ext(f1, images), ext(f1, extra)]
 135:     X2 = [ext(f2, images), ext(f2, extra)]
 136:     Y, G = [y, y[src]], [groups, groups[src]]
 137:     for c in MULTI_CROPS:
 138:         X1.append(ext(functools.partial(f1, crop=c), images))
 139:         X2.append(ext(functools.partial(f2, crop=c), images))
 140:         Y.append(y); G.append(groups)
 141:     return np.vstack(X1), np.vstack(X2), np.concatenate(Y), np.concatenate(G), f1, f2
 142: 
 143: 
 144: CONFIGS = json.loads((HERE / "configs.json").read_text()) if (HERE / "configs.json").exists() else {}
 145: 
 146: 
 147: def main():
 148:     ap = argparse.ArgumentParser()
 149:     ap.add_argument("name")
 150:     ap.add_argument("--tests", action="store_true")
 151:     a = ap.parse_args()
 152:     cfg = CONFIGS[a.name]
 153:     out = OUT / f"{a.name}.json"
 154:     t0 = time.time()
 155:     images, y, groups, names = E.photos()
 156:     n = len(y)
 157:     X1, X2, Y, G, f1, f2 = rows_for(cfg)
 158:     E.log(f"{a.name}: rows {X1.shape} / {X2.shape} ({time.time() - t0:.0f}s)")
 159:     rep = C.load_results(out) or {"config": cfg, "splits": {}, "tests": {}, "feature_seconds": time.time() - t0}
 160: 
 161:     def fit_on(tracks):
 162:         r = np.isin(G, list(tracks)); o = np.isin(groups, list(tracks))
 163:         return fit_model(cfg, X1[r], X2[r], Y[r], G[r], y[o], groups[o])
 164: 
 165:     for sid, sp in E.split_by_id(SPLITS).items():
 166:         if sid in rep["splits"]:
 167:             continue
 168:         ts = time.time()
 169:         fop = E.fold_of_photo(sp, groups)
 170:         pred = np.full(n, -1)
 171:         for k in range(1, 6):
 172:             val = fop == k
 173:             m = fit_on([t for t, f in sp["fold_of_track"].items() if f != k])
 174:             pred[val] = m.predict(X1[:n][val], X2[:n][val])
 175:         rep["splits"][sid] = {"fold_pred": pred.tolist(), "seconds": time.time() - ts}
 176:         C.save_results(out, rep)
 177:         pm = fop > 0
 178:         E.log(f"[{sid}] folds {int(np.sum(pred[pm] != y[pm]))} wrong ({time.time() - ts:.0f}s)")
 179:     if a.tests:
 180:         outside = {}
 181:         for kind in ("clean", "damaged"):
 182:             files, oy, _ = C.outside_files(kind)
 183:             ims = [decode_image(p.read_bytes()) for p in files]
 184:             outside[kind] = (ext(f1, ims), ext(f2, ims), oy)
 185:         for sid, sp in E.split_by_id(SPLITS).items():
 186:             if sid in rep["tests"]:
 187:                 continue
 188:             ts = time.time()
 189:             test = set(sp["test_tracks"])
 190:             m = fit_on(sorted(set(groups) - test))
 191:             tf = time.time() - ts
 192:             te = np.isin(groups, list(test))
 193:             tp = np.full(n, -1)
 194:             tq = time.time()
 195:             tp[te] = m.predict(X1[:n][te], X2[:n][te])
 196:             r = {"test_pred": tp.tolist(), "fit_seconds": tf}
 197:             for kind, (o1, o2, oy) in outside.items():
 198:                 r[f"outside_{kind}"] = m.predict(o1, o2).tolist()
 199:             r["predict_seconds_per_photo"] = (time.time() - tq) / (te.sum() + 4500)
 200:             import io, joblib
 201:             buf = io.BytesIO(); joblib.dump(m, buf, compress=("xz", 9)); r["model_bytes"] = buf.tell()
 202:             rep["tests"][sid] = r
 203:             C.save_results(out, rep)
 204:             E.log(f"[{sid}] test {int(np.sum(tp[te] != y[te]))} wrong, outside clean "
 205:                   f"{np.mean(np.array(r['outside_clean']) == outside['clean'][2]):.4f}, damaged "
 206:                   f"{np.mean(np.array(r['outside_damaged']) == outside['damaged'][2]):.4f} ({time.time() - ts:.0f}s)")
 207:     rep["elapsed"] = time.time() - t0
 208:     C.save_results(out, rep)
 209: 
 210: 
 211: if __name__ == "__main__":
 212:     main()
FILE Techniques/round1.py
   1: """Round 1: classifier tuning on the shipped stage-1 features, then feature/preprocessing variants (stage-1 screen)."""
   2: import sys, pathlib
   3: sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
   4: from Techniques import screen as S, feats as F
   5: 
   6: B = F.BASE
   7: part = sys.argv[1] if len(sys.argv) > 1 else "clf"
   8: if part == "clf":
   9:     specs = [("svm", k, C, g, "rbf") for k in (64, 128, 192, 256, 384) for C in (3, 10, 30) for g in (0.5, 1, 2)]
  10:     specs += [("svm", 192, C, 1, "rbf") for C in (1, 100)] + [("svm", 192, 10, g, "rbf") for g in (0.25, 4)]
  11:     specs += [("svm", k, C, g, "poly") for k in (192,) for C in (1, 10) for g in (0.5, 1, 2)]
  12:     specs += [("logreg", k, C) for k in (96, 192, 384) for C in (0.001, 0.01, 0.1, 1)]
  13:     specs += [("linsvm", k, C) for k in (192, 384) for C in (0.001, 0.01, 0.1)]
  14:     specs += [("knn", k, n, w) for k in (32, 64, 128) for n in (1, 5, 15) for w in ("distance",)]
  15:     specs += [("lda_knn", k, n) for k in (64, 128, 192, 384) for n in (1, 5, 15)]
  16:     specs += [("lda", k, sh) for k in (128, 384) for sh in ("auto", 0.1, 0.5)]
  17:     specs += [("mlp", k, h, a) for k in (192,) for h in ((256,), (512,), (256, 128)) for a in (1e-4, 1e-2, 1)]
  18:     S.run("s1", B, specs, name="base")
  19:     S.run("s1", B, [("rf", "raw", 400, mf) for mf in ("sqrt", 0.05, 0.15)] + [("et", "raw", 400, mf) for mf in ("sqrt", 0.05, 0.15)], name="base", kmax=8)
  20:     S.run("s1", B, [("cat", 192, it, d, lr) for it, lr in ((300, .1), (800, .05)) for d in (4, 6)], name="base")
  21: 
  22: H, R, L = ("hog", "gray", 8, 18, True), ("hog", "red", 8, 18, True), ("lbp", 2, 4)
  23: SMALL = [("svm", 192, 10, 1, "rbf"), ("svm", 192, 3, 1, "rbf"), ("svm", 192, 30, 1, "rbf"),
  24:          ("svm", 192, 10, 0.5, "rbf"), ("svm", 256, 10, 1, "rbf"), ("svm", 128, 10, 1, "rbf")]
  25: VARIANTS = {
  26:     **{f"crop{c}": F.recipe(crop=c) for c in (0.10, 0.12, 0.18, 0.20)},
  27:     **{f"size{s}": F.recipe(size=s) for s in (40, 56, 64)},
  28:     **{f"contrast_{c}": F.recipe(contrast=c) for c in ("none", "clahe:2:4", "clahe:1:8", "clahe:4:4", "stretch", "eqclahe")},
  29:     **{f"denoise_{d}": F.recipe(denoise=d) for d in ("median", "bilateral", "gauss", "unsharp")},
  30:     "align_red": F.recipe(align="red"),
  31:     "hog_cell6": F.recipe(blocks=[("hog", "gray", 6, 18, True), ("hog", "red", 6, 18, True), L]),
  32:     "hog_bins12s": F.recipe(blocks=[("hog", "gray", 8, 12, True), ("hog", "red", 8, 12, True), L]),
  33:     "hog_bins9u": F.recipe(blocks=[("hog", "gray", 8, 9, False), ("hog", "red", 8, 9, False), L]),
  34:     "hog_cell12": F.recipe(blocks=[("hog", "gray", 12, 18, True), ("hog", "red", 12, 18, True), L]),
  35:     "red_to_sat": F.recipe(blocks=[H, ("hog", "sat", 8, 18, True), L]),
  36:     "red_to_laba": F.recipe(blocks=[H, ("hog", "laba", 8, 18, True), L]),
  37:     "plus_blue": F.recipe(blocks=[H, R, L, ("hog", "blue", 8, 9, False)]),
  38:     "plus_blackhat": F.recipe(blocks=[H, R, L, ("hog", "blackhat", 8, 9, False)]),
  39:     "lbp_r1": F.recipe(blocks=[H, R, ("lbp", 1, 4)]),
  40:     "lbp_r3": F.recipe(blocks=[H, R, ("lbp", 3, 4)]),
  41:     "lbp_g6": F.recipe(blocks=[H, R, ("lbp", 2, 6)]),
  42:     "lbp_multi": F.recipe(blocks=[H, R, ("lbp", 1, 4), ("lbp", 2, 4), ("lbp", 3, 4)]),
  43:     **{f"ltp_t{t}": F.recipe(blocks=[H, R, ("ltp", 2, 4, t)]) for t in (2, 5, 10)},
  44:     "no_lbp": F.recipe(blocks=[H, R]),
  45:     "plus_chist_hsv2": F.recipe(blocks=[H, R, L, ("chist", "hsv", 8, 2)]),
  46:     "plus_chist_hsv4": F.recipe(blocks=[H, R, L, ("chist", "hsv", 8, 4)]),
  47:     "plus_chist_lab3": F.recipe(blocks=[H, R, L, ("chist", "lab", 8, 3)]),
  48:     "plus_gabor_2x4g4": F.recipe(blocks=[H, R, L, ("gabor", 2, 4, 4)]),
  49:     "plus_gabor_3x8g4": F.recipe(blocks=[H, R, L, ("gabor", 3, 8, 4)]),
  50:     "plus_gabor_3x6g6": F.recipe(blocks=[H, R, L, ("gabor", 3, 6, 6)]),
  51:     "plus_hu": F.recipe(blocks=[H, R, L, ("hu",)]),
  52:     "plus_zernike10": F.recipe(blocks=[H, R, L, ("zernike", 10)]),
  53:     "plus_thumb12": F.recipe(blocks=[H, R, L, ("thumb", "gray", 12)]),
  54:     "plus_redthumb12": F.recipe(blocks=[H, R, L, ("thumb", "red", 12)]),
  55:     "plus_proj16": F.recipe(blocks=[H, R, L, ("proj", "gray", 16)]),
  56: }
  57: if part == "feat":
  58:     for name, rec in VARIANTS.items():
  59:         S.run("s1", rec, SMALL, name=name)
  60: if part == "copies":               # does training on copies change the ranking? (base only)
  61:     S.run("s1", B, SMALL[:3], copies=True, name="base+copies")
  62: if part == "ring":
  63:     from exploration import codex_s1 as CX
  64:     S.run("s1", {"fn": "exploration.codex_s1.ring_aligned"}, SMALL, name="ring_aligned", feature_fn=CX.ring_aligned)
  65:     S.run("s1", {"fn": "exploration.codex_s1.phog"}, SMALL[:3], name="phog", feature_fn=CX.phog)
  66:     S.run("s1", {"fn": "exploration.codex_s1.cohog"}, SMALL[:3], name="cohog", feature_fn=CX.cohog)
FILE Techniques/round2.py
   1: """Round 2: the Speed 20 vs 30 specialist (pair screen, train on 20/30 originals + their copies)."""
   2: import sys, pathlib
   3: sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
   4: import numpy as np
   5: from Techniques import screen as S
   6: from exploration import opinions as O
   7: 
   8: def cat(*names):
   9:     fs = [getattr(O, n) for n in names]
  10:     return lambda img, crop=0.15: np.concatenate([np.asarray(f(img, crop=crop), np.float32).ravel() for f in fs])
  11: 
  12: GRID = [("svm", k, C, g, "rbf") for k in (64, 128, 192, 384) for C in (1, 10, 100) for g in (0.5, 1, 2)]
  13: GRID += [("logreg", k, C) for k in (64, 192) for C in (0.01, 0.1, 1)] + [("lda_knn", k, n) for k in (64, 192) for n in (5, 15)]
  14: GRID += [("svm", 192, C, 1, "poly") for C in (1, 10)] + [("mlp", 192, (256,), a) for a in (1e-2, 1)]
  15: SMALL = [("svm", k, C, 1, "rbf") for k in (128, 192) for C in (3, 10, 30)] + [("svm", 192, 10, g, "rbf") for g in (0.5, 2)]
  16: FEATS = {"digit": ("digit",), "anchor": ("anchor_feat",), "blackhat": ("blackhat_feat",), "struct": ("struct_feat",),
  17:          "lbpleft": ("lbpleft_feat",), "gaborleft": ("gabor_left_feat",), "digit80": ("digit80_feat",),
  18:          "s1": ("s1_feat",), "digit+anchor": ("digit_feat", "anchor_feat"),
  19:          "digit+blackhat": ("digit_feat", "blackhat_feat"), "digit+anchor+blackhat": ("digit_feat", "anchor_feat", "blackhat_feat"),
  20:          "digit+anchor+struct": ("digit_feat", "anchor_feat", "struct_feat"), "digit+s1": ("digit_feat", "s1_feat"),
  21:          "digit+lbpleft": ("digit_feat", "lbpleft_feat"), "digit+anchor+lbpleft": ("digit_feat", "anchor_feat", "lbpleft_feat")}
  22: for name, parts in FEATS.items():
  23:     parts = ("digit_feat",) if parts == ("digit",) else parts
  24:     S.run("pair", {"opinions": list(parts)}, GRID if name in ("digit", "digit+anchor") else SMALL,
  25:           copies=True, name=name, feature_fn=cat(*parts))
FILE Techniques/configs.json
   1: {
   2:  "shipped": {
   3:   "s1_recipe": {
   4:    "crop": 0.15,
   5:    "size": 48,
   6:    "contrast": "eq",
   7:    "denoise": null,
   8:    "align": null,
   9:    "blocks": [
  10:     [
  11:      "hog",
  12:      "gray",
  13:      8,
  14:      18,
  15:      true
  16:     ],
  17:     [
  18:      "hog",
  19:      "red",
  20:      8,
  21:      18,
  22:      true
  23:     ],
  24:     [
  25:      "lbp",
  26:      2,
  27:      4
  28:     ]
  29:    ]
  30:   },
  31:   "s1_model": {
  32:    "pca": 192,
  33:    "C": 10.0,
  34:    "gamma": 1.0
  35:   },
  36:   "s2_feats": [
  37:    "digit_feat"
  38:   ],
  39:   "s2_model": {
  40:    "pca": 192,
  41:    "C": 10.0,
  42:    "gamma": 1.0
  43:   }
  44:  }
  45: }

exec
"C:\\WINDOWS\\System32\\WindowsPowerShell\\v1.0\\powershell.exe" -Command '$files=@('"'train.py','comparison/run_abdallah.py','pipeline/features.py','pipeline/classifier.py','pipeline/config.py'); foreach("'$f in $files){Write-Output "FILE $f"; $i=0; Get-Content -LiteralPath $f | ForEach-Object {$i++; '"'{0,4}: {1}' -f "'$i,$_}}' in G:\Study\CMP31\Image Processing\Project\-CMPG431--Image-Processing-Project\Abdallah
exec
"C:\\WINDOWS\\System32\\WindowsPowerShell\\v1.0\\powershell.exe" -Command '$files=@('"'Techniques/screen.py','exploration/common.py'); foreach("'$f in $files){Write-Output "FILE $f"; $i=0; Get-Content -LiteralPath $f | ForEach-Object {$i++; '"'{0,4}: {1}' -f "'$i,$_}}' in G:\Study\CMP31\Image Processing\Project\-CMPG431--Image-Processing-Project\Abdallah
exec
"C:\\WINDOWS\\System32\\WindowsPowerShell\\v1.0\\powershell.exe" -Command '$files=@('"'exploration/opinions.py','comparison/common.py','pipeline/training.py','pipeline/data.py','pipeline/augment.py','pipeline/images.py','Techniques/SPLITS.md'); foreach("'$f in $files){Write-Output "FILE $f"; $i=0; Get-Content -LiteralPath $f | ForEach-Object {$i++; '"'{0,4}: {1}' -f "'$i,$_}}' in G:\Study\CMP31\Image Processing\Project\-CMPG431--Image-Processing-Project\Abdallah
 succeeded in 232ms:
FILE Techniques/screen.py
   1: """
   2: screen.py - fold-only screening on the 5 chosen splits (seed 20261122, see SPLITS.md).
   3: 
   4: Stage-1 screen ("s1"): 5-class model on originals (+ optional train copies) of the 4 training folds,
   5: predicts the 5th fold. Scores: total mistakes and mistakes outside the 20/30 pair.
   6: Pair screen ("pair"): 20-vs-30 model on true Speed 20/30 photos only; scores pair mistakes.
   7: One PCA per (feature, split, fold) is shared by every classifier tried on it.
   8: Test photos of each split are never touched here.
   9: """
  10: import hashlib
  11: import json
  12: import os
  13: import pathlib
  14: import sys
  15: import time
  16: 
  17: HERE = pathlib.Path(__file__).resolve().parent
  18: sys.path.insert(0, str(HERE.parent))
  19: os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
  20: from exploration import common as E  # noqa: E402  (sets thread limits)
  21: import numpy as np  # noqa: E402
  22: 
  23: SPLITS = ['ali_08', 'locked_s2', 'new04_s0', 'new06_s0', 'new08_s0']
  24: OUT = HERE / "results" / "screen"
  25: OUT.mkdir(parents=True, exist_ok=True)
  26: 
  27: 
  28: def model(spec):
  29:     from sklearn.svm import SVC, LinearSVC
  30:     from sklearn.linear_model import LogisticRegression
  31:     from sklearn.neighbors import KNeighborsClassifier
  32:     from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
  33:     from sklearn.neural_network import MLPClassifier
  34:     t = spec[0]
  35:     if t == "svm":            # ("svm", k, C, gamma_mult, kernel)
  36:         return SVC(C=spec[2], kernel=spec[4], gamma="scale", class_weight="balanced", cache_size=200), spec[3]
  37:     if t == "linsvm":
  38:         return LinearSVC(C=spec[2], class_weight="balanced", max_iter=5000), None
  39:     if t == "logreg":
  40:         return LogisticRegression(C=spec[2], class_weight="balanced", max_iter=3000), None
  41:     if t == "knn":
  42:         return KNeighborsClassifier(spec[2], weights=spec[3]), None
  43:     if t == "rf":
  44:         return RandomForestClassifier(spec[2], max_features=spec[3], class_weight="balanced_subsample", n_jobs=4, random_state=0), None
  45:     if t == "et":
  46:         return ExtraTreesClassifier(spec[2], max_features=spec[3], class_weight="balanced_subsample", n_jobs=4, random_state=0), None
  47:     if t == "mlp":
  48:         return MLPClassifier(spec[2], alpha=spec[3], max_iter=400, early_stopping=False, random_state=0), None
  49:     if t == "cat":
  50:         from catboost import CatBoostClassifier
  51:         return CatBoostClassifier(iterations=spec[2], depth=spec[3], learning_rate=spec[4], auto_class_weights="SqrtBalanced",
  52:                                   thread_count=6, verbose=0, random_seed=0), None
  53:     raise ValueError(t)
  54: 
  55: 
  56: def fit_predict(spec, Ztr, ytr, Zva):
  57:     k = spec[1]
  58:     A, B = (Ztr, Zva) if k is None else (Ztr[:, :k], Zva[:, :k])
  59:     if spec[0] == "lda_knn":                      # ("lda_knn", k, n_neighbors)
  60:         from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
  61:         from sklearn.neighbors import KNeighborsClassifier
  62:         lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(A, ytr)
  63:         return KNeighborsClassifier(spec[2]).fit(lda.transform(A), ytr).predict(lda.transform(B))
  64:     if spec[0] == "lda":
  65:         from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
  66:         return LinearDiscriminantAnalysis(solver="eigen", shrinkage=spec[2]).fit(A, ytr).predict(B)
  67:     m, gm = model(spec)
  68:     if spec[0] in ("logreg", "linsvm", "knn", "mlp"):
  69:         sd = A.std(0) + 1e-6
  70:         A, B = A / sd, B / sd
  71:     if gm is not None:
  72:         m.set_params(gamma=gm / (A.shape[1] * A.var()))
  73:     m.fit(A, ytr)
  74:     return np.asarray(m.predict(B)).ravel().astype(int)
  75: 
  76: 
  77: def tag(kind, rec, spec, copies):
  78:     s = json.dumps([kind, rec, spec, copies], sort_keys=True, default=str)
  79:     return hashlib.md5(s.encode()).hexdigest()[:12]
  80: 
  81: 
  82: def run(kind, rec, specs, copies=False, name="", kmax=384, feature_fn=None):
  83:     """Evaluate all classifier specs on one feature recipe; skips specs already stored."""
  84:     from Techniques import feats as FE
  85:     todo = [s for s in specs if not (OUT / f"{tag(kind, rec, s, copies)}.json").exists()]
  86:     if not todo:
  87:         return
  88:     t0 = time.time()
  89:     images, y, groups, _ = E.photos()
  90:     fn = feature_fn or FE.build(rec)
  91:     pair = kind == "pair"
  92:     keep = np.isin(y, E.PAIR) if pair else np.ones(len(y), bool)
  93:     idx = np.flatnonzero(keep)
  94:     from joblib import Parallel, delayed
  95:     X = np.stack(Parallel(8, backend="threading")(delayed(fn)(images[i]) for i in idx)).astype(np.float32)
  96:     if copies:
  97:         src, extra, _ = E.copies()
  98:         ce = np.flatnonzero(np.isin(y[src], E.PAIR)) if pair else np.arange(len(src))
  99:         XC = np.stack(Parallel(8, backend="threading")(delayed(fn)(extra[j]) for j in ce)).astype(np.float32)
 100:         csrc = src[ce]
 101:     t_feat = time.time() - t0
 102:     preds = {tuple(s): {} for s in todo}
 103:     for sid, sp in E.split_by_id(SPLITS).items():
 104:         fop = E.fold_of_photo(sp, groups)[idx]
 105:         for k in range(1, 6):
 106:             tr, va = np.flatnonzero((fop > 0) & (fop != k)), np.flatnonzero(fop == k)
 107:             Xtr, ytr = X[tr], y[idx][tr]
 108:             if copies:
 109:                 ctr = np.isin(groups[csrc], groups[idx][tr])
 110:                 Xtr, ytr = np.vstack([Xtr, XC[ctr]]), np.concatenate([ytr, y[csrc][ctr]])
 111:             p = E.LeanPCA(min(kmax, X.shape[1])).fit(Xtr, np.arange(len(Xtr)))
 112:             Ztr, Zva = p.transform(Xtr), p.transform(X[va])
 113:             raw = any(s[1] == "raw" for s in todo)
 114:             if raw:
 115:                 mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
 116:             for s in todo:
 117:                 if s[1] == "raw":
 118:                     pr = fit_predict(tuple([s[0], None] + list(s[2:])), (Xtr - mu) / sd, ytr, (X[va] - mu) / sd)
 119:                 else:
 120:                     pr = fit_predict(s, Ztr, ytr, Zva)
 121:                 d = preds[tuple(s)].setdefault(sid, np.full(len(idx), -1))
 122:                 d[va] = pr
 123:         E.log(f"  {name} {sid} done ({time.time() - t0:.0f}s)")
 124:     for s in todo:
 125:         res = {"kind": kind, "name": name, "recipe": rec, "spec": list(s), "copies": copies, "splits": {},
 126:                "feat_dims": X.shape[1], "feat_seconds": t_feat}
 127:         tot = out = 0
 128:         for sid, pr in preds[tuple(s)].items():
 129:             m = pr >= 0
 130:             yt = y[idx][m]
 131:             wrong = pr[m] != yt
 132:             pairswap = np.isin(yt, E.PAIR) & np.isin(pr[m], E.PAIR)
 133:             res["splits"][sid] = {"errors": int(wrong.sum()), "outside_pair": int((wrong & ~pairswap).sum()),
 134:                                   "wrong_idx": idx[m][wrong].tolist(), "wrong_pred": pr[m][wrong].tolist()}
 135:             tot += int(wrong.sum()); out += int((wrong & ~pairswap).sum())
 136:         res["errors_mean"] = tot / len(SPLITS)
 137:         res["outside_mean"] = out / len(SPLITS)
 138:         res["seconds"] = time.time() - t0
 139:         (OUT / f"{tag(kind, rec, s, copies)}.json").write_text(json.dumps(res, default=str))
 140:         E.log(f"{kind} {name} {s}: errors {res['errors_mean']:.1f}, outside pair {res['outside_mean']:.1f}")
 141: 
 142: 
 143: def table(kind=None):
 144:     rows = [json.loads(p.read_text()) for p in OUT.glob("*.json")]
 145:     return [r for r in rows if kind is None or r["kind"] == kind]
FILE exploration/common.py
   1: """
   2: common.py - what every exploration script shares (Task 2: look for a pipeline that beats today's).
   3: 
   4: Rules this code keeps (see exploration/README.md):
   5: - Every split is by physical sign. A fold or test model trains only on rows (originals AND their
   6:   copies) whose sign is in its training part.
   7: - Copies are drawn ONCE for all 6,960 photos with train.py's own recipe and seeds
   8:   (pipeline.training.build_augmented, seed 0), exactly as comparison/run_abdallah.py does, so the
   9:   rows are the same ones the baseline run uses.
  10: - Nothing here reads a split's test photos or the outside test; those are scored only by
  11:   exploration/final_scores.py, after CHOICE.md is written.
  12: 
  13: Memory: the laptop often has < 2 GB free, so feature blocks are kept as float16 and the
  14: scaler + PCA step can be done in chunks (LeanPCA) instead of sklearn's copy-heavy version.
  15: """
  16: import functools
  17: import json
  18: import os
  19: import pathlib
  20: import sys
  21: import threading
  22: import time
  23: 
  24: os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
  25: for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
  26:     os.environ.setdefault(_v, "4")
  27: sys.dont_write_bytecode = True
  28: 
  29: HERE = pathlib.Path(__file__).resolve().parent
  30: ABD = HERE.parent
  31: if str(ABD) not in sys.path:
  32:     sys.path.insert(0, str(ABD))
  33: 
  34: import numpy as np                                   # noqa: E402
  35: from threadpoolctl import threadpool_limits          # noqa: E402
  36: 
  37: threadpool_limits(int(os.environ.get("OPENBLAS_NUM_THREADS", "4")))   # also works if numpy was imported first
  38: from joblib import Parallel, delayed                 # noqa: E402
  39: from scipy.linalg import eigh                        # noqa: E402
  40: from sklearn.svm import SVC                          # noqa: E402
  41: 
  42: from pipeline.config import MULTI_CROPS, PAIR        # noqa: E402
  43: from pipeline.data import load_training_set          # noqa: E402
  44: from pipeline.training import build_augmented        # noqa: E402
  45: 
  46: SPLITS_FILE = ABD / "comparison" / "splits" / "all_splits.json"
  47: TRAIN_DIR = ABD / "images" / "training_set"
  48: CACHE = HERE / "cache"
  49: RESULTS = HERE / "results"
  50: 
  51: # Screening sets: fold scores only. 'P10' = 10 splits used to screen 20/30 ideas,
  52: # 'S4' = 4 splits for the (heavier) 5-class screens. Chosen before any result, to mix families.
  53: SCREEN_SETS = {
  54:     "P10": ["new01_s0", "new02_s0", "new03_s0", "new04_s0", "new05_s0", "locked_s0",
  55:             "ali_01", "ali_02", "ali_03", "ali_04"],
  56:     "S4": ["new01_s0", "new02_s0", "locked_s0", "ali_01"],
  57: }
  58: 
  59: 
  60: def log(*a):
  61:     print(time.strftime("%H:%M:%S"), *a, flush=True)
  62: 
  63: 
  64: # ----------------------------------------------------------------------------- data
  65: @functools.lru_cache(maxsize=1)
  66: def photos():
  67:     """(images, y, groups, names) of the 6,960 training photos, in load order."""
  68:     images, y, groups, names = load_training_set(TRAIN_DIR)
  69:     assert len(y) == 6960
  70:     return images, y, groups, names
  71: 
  72: 
  73: @functools.lru_cache(maxsize=1)
  74: def copies():
  75:     """(src, extra_images, kind) = train.py's copies, drawn once for all 6,960 photos (seed 0).
  76:     src[i] = index of the original each extra copy was made from."""
  77:     images, y, _, _ = photos()
  78:     return build_augmented(images, y)
  79: 
  80: 
  81: def all_splits():
  82:     return json.loads(SPLITS_FILE.read_text(encoding="utf-8"))["splits"]
  83: 
  84: 
  85: def split_by_id(ids=None):
  86:     s = {d["id"]: d for d in all_splits()}
  87:     return s if ids is None else {i: s[i] for i in ids}
  88: 
  89: 
  90: def fold_of_photo(split, groups):
  91:     """1-5 for pool photos, 0 for the split's test photos."""
  92:     f = split["fold_of_track"]
  93:     return np.array([f.get(g, 0) for g in groups])
  94: 
  95: 
  96: # ----------------------------------------------------------------------------- rows
  97: def row_table(labels=None, crops=MULTI_CROPS, all_originals=True):
  98:     """Describe every training row as (source photo index, which image, crop).
  99:     Order = train.training_rows: originals, extra copies, then each multi-crop of the originals.
 100:     labels: keep only copies whose class is in `labels` (e.g. PAIR). Originals: all 6,960 if
 101:     all_originals (routed photos of any class may need scoring), else only those classes.
 102:     Returns dict of arrays: src (photo index), kind ('orig'|'extra'|'crop'), ref (index into the
 103:     image list of that kind), crop (border fraction)."""
 104:     _, y, _, _ = photos()
 105:     src_x, _, _ = copies()
 106:     n = len(y)
 107:     o_all = np.arange(n) if labels is None else np.flatnonzero(np.isin(y, labels))
 108:     o = np.arange(n) if all_originals else o_all
 109:     src, kind, ref, crop = [o], [np.full(len(o), "orig")], [o], [np.full(len(o), 0.15)]
 110:     keep = np.ones(len(src_x), bool) if labels is None else np.isin(y[src_x], labels)
 111:     e = np.flatnonzero(keep)
 112:     src.append(src_x[e]); kind.append(np.full(len(e), "extra")); ref.append(e); crop.append(np.full(len(e), 0.15))
 113:     for c in crops:
 114:         src.append(o_all); kind.append(np.full(len(o_all), "crop")); ref.append(o_all); crop.append(np.full(len(o_all), c))
 115:     return {"src": np.concatenate(src), "kind": np.concatenate(kind), "ref": np.concatenate(ref),
 116:             "crop": np.concatenate(crop)}
 117: 
 118: 
 119: def extract_rows(feature_fn, table, n_jobs=8, dtype=np.float16, batch=1000):
 120:     """feature_fn(img, crop=...) for every row of `table` -> (rows x dims) array of `dtype`.
 121:     Filled in batches so the float32 intermediate never exceeds `batch` rows."""
 122:     images, _, _, _ = photos()
 123:     _, extra, _ = copies()
 124: 
 125:     def one(i):
 126:         img = extra[table["ref"][i]] if table["kind"][i] == "extra" else images[table["ref"][i]]
 127:         return feature_fn(img, crop=float(table["crop"][i]))
 128: 
 129:     n = len(table["src"])
 130:     first = np.asarray(one(0), np.float32).ravel()
 131:     out = np.empty((n, first.size), dtype)
 132:     with Parallel(n_jobs=n_jobs, backend="threading") as par:
 133:         for s in range(0, n, batch):
 134:             idx = range(s, min(n, s + batch))
 135:             out[s:s + len(idx)] = np.stack([np.asarray(v, np.float32).ravel() for v in
 136:                                             par(delayed(one)(i) for i in idx)]).astype(dtype)
 137:     return out
 138: 
 139: 
 140: _ROWS = {}
 141: 
 142: 
 143: def rows(name, feature_fn, labels=None, crops=MULTI_CROPS, all_originals=True, **kw):
 144:     """Feature rows for `feature_fn`, kept in memory for this process only (no disk cache:
 145:     the disk is nearly full). Returns (X float16, table)."""
 146:     key = (name, None if labels is None else tuple(labels), tuple(crops), all_originals)
 147:     if key not in _ROWS:
 148:         t = time.time()
 149:         table = row_table(labels, crops, all_originals)
 150:         X = extract_rows(feature_fn, table, **kw)
 151:         _ROWS[key] = (X, table)
 152:         log(f"rows {name}: {X.shape}, {X.nbytes / 1e6:.0f} MB in memory ({time.time() - t:.0f}s)")
 153:     return _ROWS[key]
 154: 
 155: 
 156: def drop_rows():
 157:     _ROWS.clear()
 158: 
 159: 
 160: # ----------------------------------------------------------------------------- lean scaler + PCA + SVM
 161: BLAS_LOCK = threading.RLock()     # concurrent LAPACK/BLAS calls from several Python threads crashed (access violation)
 162: 
 163: 
 164: class LeanPCA:
 165:     """StandardScaler + exact PCA computed in row chunks (low memory). Same maths as
 166:     make_pipeline(StandardScaler(), PCA(k)) up to the randomized-vs-exact PCA solver."""
 167: 
 168:     def __init__(self, k=192, chunk=3000):
 169:         self.k, self.chunk = k, chunk
 170: 
 171:     def fit(self, X, rows):
 172:         with BLAS_LOCK:
 173:             return self._fit(X, rows)
 174: 
 175:     def _fit(self, X, rows):
 176:         d = X.shape[1]
 177:         s1 = np.zeros(d); s2 = np.zeros(d)
 178:         for c in range(0, len(rows), self.chunk):
 179:             A = np.asarray(X[rows[c:c + self.chunk]], np.float32)
 180:             s1 += A.sum(0, dtype=np.float64)
 181:             s2 += (A * A).sum(0, dtype=np.float64)
 182:         n = len(rows)
 183:         self.mean_ = (s1 / n).astype(np.float32)
 184:         var = np.maximum(s2 / n - (s1 / n) ** 2, 0)
 185:         sd = np.sqrt(var)
 186:         sd[sd < 1e-12] = 1.0
 187:         self.scale_ = sd.astype(np.float32)
 188:         cov = np.zeros((d, d), np.float32)
 189:         for c in range(0, len(rows), self.chunk):
 190:             Z = (np.asarray(X[rows[c:c + self.chunk]], np.float32) - self.mean_) / self.scale_
 191:             cov += Z.T @ Z
 192:             del Z
 193:         cov /= max(n - 1, 1)
 194:         k = min(self.k, d)
 195:         if d <= 1200:
 196:             w, V = eigh(cov, subset_by_index=[d - k, d - 1], overwrite_a=True, check_finite=False)
 197:             w, V = w[::-1], V[:, ::-1]
 198:         else:                                        # randomized subspace iteration on the covariance
 199:             rng = np.random.default_rng(0)
 200:             Q = rng.standard_normal((d, k + 32)).astype(np.float32)
 201:             for _ in range(7):
 202:                 Q, _ = np.linalg.qr(cov @ Q)
 203:             w, U = np.linalg.eigh(Q.T @ (cov @ Q))
 204:             w, V = w[::-1][:k], (Q @ U)[:, ::-1][:, :k]
 205:         del cov
 206:         self.components_ = np.ascontiguousarray(V, np.float32)       # d x k, strongest first
 207:         self.explained_ = w
 208:         return self
 209: 
 210:     def transform(self, X, rows=None):
 211:         with BLAS_LOCK:
 212:             return self._transform(X, rows)
 213: 
 214:     def _transform(self, X, rows=None):
 215:         rows = np.arange(len(X)) if rows is None else rows
 216:         out = np.empty((len(rows), self.components_.shape[1]), np.float32)
 217:         for c in range(0, len(rows), self.chunk):
 218:             Z = (np.asarray(X[rows[c:c + self.chunk]], np.float32) - self.mean_) / self.scale_
 219:             out[c:c + len(Z)] = Z @ self.components_
 220:         return out
 221: 
 222: 
 223: class LeanSVM:
 224:     """LeanPCA -> RBF SVC(C, gamma='scale', balanced). fit(X, rows, labels)."""
 225: 
 226:     def __init__(self, k=192, C=10.0, cache_size=100, class_weight="balanced", gamma="scale", **svc):
 227:         self.pca = LeanPCA(k)
 228:         self.svc = SVC(C=C, gamma=gamma, class_weight=class_weight, cache_size=cache_size, **svc)
 229: 
 230:     def fit(self, X, rows, labels):
 231:         self.pca.fit(X, rows)
 232:         self.svc.fit(self.pca.transform(X, rows), labels)
 233:         return self
 234: 
 235:     def decision_function(self, X, rows=None):
 236:         return self.svc.decision_function(self.pca.transform(X, rows))
 237: 
 238:     def predict(self, X, rows=None):
 239:         return self.svc.predict(self.pca.transform(X, rows))
 240: 
 241: 
 242: def pair_score_ovo(svc, Z):
 243:     """The (0, 1) one-vs-one score of a fitted 5-class SVC (positive leans Speed 20)."""
 244:     old = svc.decision_function_shape
 245:     svc.decision_function_shape = "ovo"
 246:     try:
 247:         return svc.decision_function(Z)[:, 0]
 248:     finally:
 249:         svc.decision_function_shape = old
 250: 
 251: 
 252: # ----------------------------------------------------------------------------- scoring
 253: def weighted_f1(y, p):
 254:     from sklearn.metrics import f1_score
 255:     return float(f1_score(y, p, average="weighted"))
 256: 
 257: 
 258: def free_commit_gb():
 259:     """Free commit charge (GB) on Windows, or None. Used to back off when memory is short."""
 260:     try:
 261:         import ctypes
 262: 
 263:         class MS(ctypes.Structure):
 264:             _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
 265:                         ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
 266:                         ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
 267:                         ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
 268:                         ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
 269:         m = MS(); m.dwLength = ctypes.sizeof(MS)
 270:         ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
 271:         return m.ullAvailPageFile / 1e9, m.ullAvailPhys / 1e9
 272:     except Exception:
 273:         return None
 274: 
 275: 
 276: def wait_for_memory(min_commit_gb=1.2, poll=30):
 277:     """Block until at least `min_commit_gb` of commit charge is free."""
 278:     while True:
 279:         r = free_commit_gb()
 280:         if r is None or r[0] >= min_commit_gb:
 281:             return
 282:         log(f"waiting for memory: commit free {r[0]:.2f} GB, RAM free {r[1]:.2f} GB")
 283:         time.sleep(poll)

 succeeded in 343ms:
FILE train.py
   1: """Train with a fixed stratified track holdout and five-fold CV on training data.
   2: 
   3:     python train.py --data ../Training_Set
   4: 
   5: The default split reserves 20% of physical signs as test data. Five-fold grouped
   6: cross-validation uses only the remaining signs. The saved model is fitted only
   7: on that training partition; test images and their copies never enter training.
   8: """
   9: import argparse
  10: import csv
  11: import functools
  12: import io
  13: import json
  14: import os
  15: import pathlib
  16: import shutil
  17: import time
  18: 
  19: import joblib
  20: import numpy as np
  21: from sklearn.linear_model import LogisticRegression
  22: from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
  23: from sklearn.model_selection import StratifiedGroupKFold, train_test_split
  24: 
  25: from pipeline.classifier import TwoStageSignClassifier, make_svm, pair_score
  26: from pipeline.config import COMBINER_C, MULTI_CROPS, PAIR
  27: from pipeline.data import load_training_set
  28: from pipeline.features import digit_features, stage1_features
  29: from pipeline.training import build_augmented, extract
  30: 
  31: HERE = pathlib.Path(__file__).resolve().parent
  32: 
  33: 
  34: def training_rows(images, y, groups):
  35:     """Originals + augmented copies + multi-crop copies, as feature matrices.
  36:     Every copy keeps the label and the track (group) of its source image."""
  37:     src, extra, _ = build_augmented(images, y)
  38:     X1 = [extract(images, stage1_features), extract(extra, stage1_features)]
  39:     X2 = [extract(images, digit_features), extract(extra, digit_features)]
  40:     Y, G = [y, y[src]], [groups, groups[src]]
  41:     for c in MULTI_CROPS:
  42:         X1.append(extract(images, functools.partial(stage1_features, crop=c)))
  43:         X2.append(extract(images, functools.partial(digit_features, crop=c)))
  44:         Y.append(y); G.append(groups)
  45:     return np.vstack(X1), np.vstack(X2), np.concatenate(Y), np.concatenate(G)
  46: 
  47: 
  48: def fit_combiner(X1, X2, Y, G, y, groups):
  49:     """Fit the combiner on 5-fold track-grouped out-of-fold pair scores."""
  50:     orig = np.flatnonzero(np.isin(y, PAIR))
  51:     scores, is30 = [], []
  52:     for _, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(orig, y[orig], groups[orig]):
  53:         keep = ~np.isin(G, groups[orig[te]])
  54:         stage1 = make_svm().fit(X1[keep], Y[keep])
  55:         pair = keep & np.isin(Y, PAIR)
  56:         stage2 = make_svm().fit(X2[pair], Y[pair])
  57:         rows = orig[te]
  58:         scores.append(np.c_[pair_score(stage1, X1[rows]), stage2.decision_function(X2[rows])])
  59:         is30.append(y[rows] == PAIR[1])
  60:     return LogisticRegression(C=COMBINER_C).fit(np.vstack(scores), np.concatenate(is30).astype(int))
  61: 
  62: 
  63: def fit_model(X1, X2, Y, G, y, groups):
  64:     combiner = fit_combiner(X1, X2, Y, G, y, groups)
  65:     pair = np.isin(Y, PAIR)
  66:     return TwoStageSignClassifier(combiner).fit(X1, Y, X2[pair], Y[pair])
  67: 
  68: 
  69: def metrics(y, pred):
  70:     return {
  71:         "accuracy": float(accuracy_score(y, pred)),
  72:         "weighted_f1": float(f1_score(y, pred, average="weighted")),
  73:         "macro_f1": float(f1_score(y, pred, average="macro")),
  74:         "errors": int(np.count_nonzero(y != pred)),
  75:         "n_images": len(y),
  76:         "confusion_matrix": confusion_matrix(y, pred, labels=range(5)).tolist(),
  77:         "per_class": classification_report(y, pred, labels=range(5), output_dict=True, zero_division=0),
  78:     }
  79: 
  80: 
  81: def main():
  82:     ap = argparse.ArgumentParser(description=__doc__)
  83:     ap.add_argument("--data", required=True)
  84:     ap.add_argument("--out", type=pathlib.Path, default=HERE / "model.joblib")
  85:     ap.add_argument("--results", type=pathlib.Path, default=HERE / "research/results/train_holdout_cv.json")
  86:     ap.add_argument("--test-size", type=float, default=0.2)
  87:     ap.add_argument("--seed", type=int, default=42)
  88:     ap.add_argument("--dry-run", action="store_true", help="train and evaluate without writing files")
  89:     args = ap.parse_args()
  90:     if not 0 < args.test_size < 1:
  91:         ap.error("--test-size must be between 0 and 1")
  92: 
  93:     t0 = time.time()
  94:     images, y, groups, names = load_training_set(args.data)
  95: 
  96:     # Split physical signs, stratifying their labels. All frames and copies
  97:     # from a sign belong to the same partition. No test augmentation is made.
  98:     tracks, first = np.unique(groups, return_index=True)
  99:     train_tracks, test_tracks = train_test_split(
 100:         tracks, test_size=args.test_size, stratify=y[first], random_state=args.seed
 101:     )
 102:     tr = np.flatnonzero(np.isin(groups, train_tracks))
 103:     te = np.flatnonzero(np.isin(groups, test_tracks))
 104:     assert not set(groups[tr]) & set(groups[te])
 105:     train_images = [images[i] for i in tr]
 106:     train_y, train_groups = y[tr], groups[tr]
 107:     print(f"Split: {len(tr)} training images ({len(train_tracks)} signs), "
 108:           f"{len(te)} test images ({len(test_tracks)} signs); seed {args.seed}", flush=True)
 109: 
 110:     X1, X2, Y, G = training_rows(train_images, train_y, train_groups)
 111:     assert not set(G) & set(test_tracks)
 112:     print(f"Features ready: {len(Y)} training rows ({time.time()-t0:.0f}s)", flush=True)
 113: 
 114:     report = {
 115:         "status": "running",
 116:         "protocol": "Random stratified physical-sign holdout; 5-fold StratifiedGroupKFold on training only; 5-fold inner grouped combiner fitting",
 117:         "seed": args.seed,
 118:         "test_size_requested": args.test_size,
 119:         "data_path": str(pathlib.Path(args.data).resolve()),
 120:         "split": {
 121:             "training_images": len(tr), "test_images": len(te),
 122:             "training_tracks": sorted(train_tracks.tolist()), "test_tracks": sorted(test_tracks.tolist()),
 123:             "training_class_counts": {str(c): int(np.count_nonzero(train_y == c)) for c in range(5)},
 124:             "test_class_counts": {str(c): int(np.count_nonzero(y[te] == c)) for c in range(5)},
 125:         },
 126:         "training_rows": len(Y),
 127:         "folds": [],
 128:     }
 129: 
 130:     def save_results():
 131:         if not args.dry_run:
 132:             args.results.parent.mkdir(parents=True, exist_ok=True)
 133:             args.results.write_text(json.dumps(report, indent=2), encoding="utf-8")
 134: 
 135:     # All learned scaling, PCA, SVM and combiner fitting happens inside each
 136:     # fold. Precomputed augmentations are filtered by their source track.
 137:     pred = np.empty_like(train_y)
 138:     fold_id = np.empty(len(train_y), dtype=int)
 139:     cv = StratifiedGroupKFold(5, shuffle=True, random_state=args.seed)
 140:     for number, (ft, fv) in enumerate(cv.split(train_y, train_y, train_groups), 1):
 141:         started = time.time()
 142:         keep = np.isin(G, train_groups[ft])
 143:         assert not set(G[keep]) & set(train_groups[fv])
 144:         print(f"CV fold {number}/5: {len(ft)} train, {len(fv)} validation", flush=True)
 145:         clf = fit_model(X1[keep], X2[keep], Y[keep], G[keep], train_y[ft], train_groups[ft])
 146:         pred[fv] = clf.predict_features(X1[fv], X2[fv])
 147:         fold_id[fv] = number
 148:         fold = {
 149:             "fold": number, "training_images": len(ft), "validation_images": len(fv),
 150:             "validation_tracks": sorted(set(train_groups[fv].tolist())),
 151:             "seconds": time.time() - started, **metrics(train_y[fv], pred[fv]),
 152:         }
 153:         report["folds"].append(fold)
 154:         save_results()
 155:         print(f"Fold {number}: accuracy {fold['accuracy']:.6f}, weighted F1 "
 156:               f"{fold['weighted_f1']:.6f}, errors {fold['errors']} ({time.time()-t0:.0f}s)", flush=True)
 157:         del clf
 158: 
 159:     report["cross_validation"] = metrics(train_y, pred)
 160:     report["mean_fold_accuracy"] = float(np.mean([f["accuracy"] for f in report["folds"]]))
 161:     report["mean_fold_weighted_f1"] = float(np.mean([f["weighted_f1"] for f in report["folds"]]))
 162:     report["validation_predictions"] = [
 163:         {"file_name": names[i], "true": int(y[i]), "predicted": int(p), "fold": int(f)}
 164:         for i, p, f in zip(tr, pred, fold_id)
 165:     ]
 166:     save_results()
 167: 
 168:     print(f"Fitting final model on {len(tr)} training images; test remains excluded", flush=True)
 169:     model = fit_model(X1, X2, Y, G, train_y, train_groups)
 170:     report["training_fit"] = metrics(train_y, model.predict_features(X1[:len(tr)], X2[:len(tr)]))
 171:     test_pred = model.predict([images[i] for i in te])
 172:     report["test"] = metrics(y[te], test_pred)
 173:     report["test_predictions"] = [
 174:         {"file_name": names[i], "true": int(y[i]), "predicted": int(p)}
 175:         for i, p in zip(te, test_pred)
 176:     ]
 177: 
 178:     buf = io.BytesIO()
 179:     joblib.dump(model, buf, compress=("xz", 9))
 180:     report["model_bytes"] = buf.tell()
 181:     report["model_path"] = str(args.out.resolve())
 182:     if not args.dry_run:
 183:         args.out.parent.mkdir(parents=True, exist_ok=True)
 184:         backup = args.out.with_name(args.out.stem + "_before_holdout" + args.out.suffix)
 185:         if args.out.exists() and not backup.exists():
 186:             shutil.copy2(args.out, backup)
 187:         temporary = args.out.with_suffix(args.out.suffix + ".tmp")
 188:         temporary.write_bytes(buf.getvalue())
 189:         os.replace(temporary, args.out)
 190:         csv_path = args.results.with_suffix(".predictions.csv")
 191:         with csv_path.open("w", newline="", encoding="utf-8") as stream:
 192:             writer = csv.writer(stream)
 193:             writer.writerow(["file_name", "true_class", "predicted_class", "partition", "fold"])
 194:             for i, p, f in zip(tr, pred, fold_id):
 195:                 writer.writerow([names[i], int(y[i]), int(p), "validation", int(f)])
 196:             for i, p in zip(te, test_pred):
 197:                 writer.writerow([names[i], int(y[i]), int(p), "test", ""])
 198:         report["predictions_csv"] = str(csv_path.resolve())
 199: 
 200:     report["status"] = "complete"
 201:     report["elapsed_seconds"] = time.time() - t0
 202:     save_results()
 203:     for key in ("cross_validation", "test"):
 204:         value = report[key]
 205:         print(f"{key}: accuracy {value['accuracy']:.6f}, weighted F1 "
 206:               f"{value['weighted_f1']:.6f}, errors {value['errors']}/{value['n_images']}", flush=True)
 207:     print(f"Mean fold weighted F1: {report['mean_fold_weighted_f1']:.6f}", flush=True)
 208:     if not args.dry_run:
 209:         print(f"Saved model: {args.out}\nResults: {args.results}", flush=True)
 210: 
 211: 
 212: if __name__ == "__main__":
 213:     main()
FILE comparison/run_abdallah.py
   1: """
   2: run_abdallah.py - today's shipped pipeline (train.py recipe, unchanged) on the 23 active splits + the outside test.
   3: 
   4:     py -3.13 -m comparison.run_abdallah            (from Abdallah/; resumes if stopped)
   5: 
   6: - Features of all 6,960 photos and their training copies are made ONCE (train.training_rows:
   7:   originals + Speed 20 jitter + one damaged copy + 12%/18% crop copies). Every copy keeps its
   8:   source sign, so a fold or test model trains only on rows whose sign is in its training part.
   9:   (train.py makes the copies per run; here the same recipe is drawn once for all splits.)
  10: - Per split: 5 fold models (train.fit_model, including its inner combiner fit) -> every pool
  11:   photo predicted by the model that never saw its sign.
  12: - Per test id: one model on all non-test signs -> its test photos + all 4,500 outside photos.
  13: Writes comparison/results/abdallah_runs.json (layout in comparison/common.py).
  14: """
  15: import time
  16: 
  17: import numpy as np
  18: 
  19: import train as T
  20: from comparison import common as C
  21: from pipeline.data import load_training_set
  22: from pipeline.features import digit_features, stage1_features
  23: from pipeline.images import decode_image
  24: from pipeline.training import extract
  25: 
  26: OUT = C.RESULTS / "abdallah_runs.json"
  27: 
  28: 
  29: def fit_on(tracks, X1, X2, Y, G, y, groups):
  30:     rows = np.isin(G, list(tracks))
  31:     orig = np.isin(groups, list(tracks))
  32:     return T.fit_model(X1[rows], X2[rows], Y[rows], G[rows], y[orig], groups[orig])
  33: 
  34: 
  35: def main():
  36:     t0 = time.time()
  37:     C.RESULTS.mkdir(parents=True, exist_ok=True)
  38:     splits = C.active_splits()
  39:     images, y, groups, names = load_training_set(C.TRAIN_DIR)
  40:     assert len(y) == 6960
  41:     X1, X2, Y, G = T.training_rows(images, y, groups)
  42:     del images
  43:     n = len(y)
  44:     assert (G[:n] == groups).all()                        # first rows = the originals, in load order
  45:     print(f"training rows {len(Y)} ({time.time() - t0:.0f}s)", flush=True)
  46:     out_feats = {}
  47:     for kind in ("clean", "damaged"):
  48:         files, oy, onames = C.outside_files(kind)
  49:         ims = [decode_image(p.read_bytes()) for p in files]
  50:         out_feats[kind] = (extract(ims, stage1_features), extract(ims, digit_features), oy, onames)
  51:     print(f"outside features ready ({time.time() - t0:.0f}s)", flush=True)
  52: 
  53:     rep = C.load_results(OUT) or {
  54:         "pipeline": "Abdallah", "about": __doc__.strip().splitlines()[0],
  55:         "photos": {"names": names, "labels": y.tolist(), "tracks": groups.tolist()},
  56:         "outside": {k: {"names": v[3], "labels": v[2].tolist()} for k, v in out_feats.items()},
  57:         "splits": {}, "tests": {}}
  58:     assert rep["photos"]["names"] == names
  59: 
  60:     fits_total = sum(5 * len(sh) + 1 for _, sh in C.order(splits))
  61:     fits_done = sum(5 for s in rep["splits"]) + len(rep["tests"])
  62:     started = time.time()
  63:     fits_now = 0
  64:     for test_id, shuffles in C.order(splits):
  65:         test = set(shuffles[0]["test_tracks"])
  66:         pool = sorted(set(groups) - test)
  67:         if test_id not in rep["tests"]:
  68:             ts = time.time()
  69:             clf = fit_on(pool, X1, X2, Y, G, y, groups)
  70:             te = np.isin(groups, list(test))
  71:             tp = np.full(n, -1)
  72:             tp[te] = clf.predict_features(X1[:n][te], X2[:n][te])
  73:             r = {"test_pred": tp.tolist(), "seconds": 0}
  74:             for kind, (o1, o2, oy, _) in out_feats.items():
  75:                 r[f"outside_{kind}"] = clf.predict_features(o1, o2).tolist()
  76:             r["seconds"] = time.time() - ts
  77:             rep["tests"][test_id] = r
  78:             C.save_results(OUT, rep)
  79:             del clf
  80:             fits_now += 1
  81:             acc = np.mean(tp[te] == y[te])
  82:             oc = np.mean(np.array(r["outside_clean"]) == out_feats["clean"][2])
  83:             od = np.mean(np.array(r["outside_damaged"]) == out_feats["damaged"][2])
  84:             print(f"[{test_id}] test {acc:.4f} ({int(np.sum(tp[te] != y[te]))} wrong), outside clean {oc:.4f}, "
  85:                   f"damaged {od:.4f} ({r['seconds']:.0f}s)", flush=True)
  86:         for s in shuffles:
  87:             if s["id"] in rep["splits"]:
  88:                 continue
  89:             ts = time.time()
  90:             fold_of = s["fold_of_track"]
  91:             fop = np.array([fold_of.get(g, 0) for g in groups])
  92:             pred = np.full(n, -1)
  93:             for k in range(1, 6):
  94:                 val = fop == k
  95:                 tr = [t for t, f in fold_of.items() if f != k]
  96:                 clf = fit_on(tr, X1, X2, Y, G, y, groups)
  97:                 pred[val] = clf.predict_features(X1[:n][val], X2[:n][val])
  98:                 del clf
  99:                 fits_now += 1
 100:             rep["splits"][s["id"]] = {"fold_pred": pred.tolist(), "fold_of_photo": fop.tolist(),
 101:                                       "seconds": time.time() - ts}
 102:             C.save_results(OUT, rep)
 103:             pool_m = fop > 0
 104:             done = fits_done + fits_now
 105:             eta = (time.time() - started) / fits_now * (fits_total - done) / 60
 106:             print(f"[{s['id']}] folds {np.mean(pred[pool_m] == y[pool_m]):.4f} "
 107:                   f"({int(np.sum(pred[pool_m] != y[pool_m]))} wrong of {int(pool_m.sum())}) "
 108:                   f"({time.time() - ts:.0f}s) | {done}/{fits_total} fits, ~{eta:.0f} min left", flush=True)
 109:     rep["elapsed_seconds_last_run"] = time.time() - t0
 110:     C.save_results(OUT, rep)
 111:     print(f"done in {time.time() - t0:.0f}s -> {OUT}")
 112: 
 113: 
 114: if __name__ == "__main__":
 115:     main()
FILE pipeline/features.py
   1: """
   2: features.py â€” turn one sign image into the numbers the classifiers see.
   3: 
   4: Stage 1, all 5 classes: 4,544 numbers from the 48 x 48 sign
   5:     1. signed HOG of the histogram-equalised gray image      1,800
   6:     2. signed HOG of the redness map                         1,800
   7:     3. LBP texture of the equalised gray image                  944
   8: Stage 2, Speed 20 vs Speed 30 only: 4,260 numbers from the 64 x 64 sign
   9:     4. HOG of the LEFT digit (the "2" or the "3")              432
  10:     5. 24 x 14 thumbnail of the digit band                      336
  11:     6. fine HOG of the sign centre                            2,916
  12:     7. 24 x 24 thumbnail of the sign centre                     576
  13: 
  14: HOG = histogram of edge directions in small cells. "Signed" = 18 directions over
  15: 0-360 degrees, so a dark-to-light edge differs from a light-to-dark one.
  16: LBP = for each pixel, which of 8 neighbours is brighter, counted per cell.
  17: Everything is deterministic, so running twice gives the same predictions.
  18: """
  19: 
  20: import cv2
  21: import numpy as np
  22: 
  23: from .config import CROP, DIGIT_SIZE, SIGN_SIZE
  24: from .images import prepare_sign, redness
  25: 
  26: 
  27: def _hog(window, cell, bins, signed=False):
  28:     """HOG with blocks of 2 x 2 cells moving one cell at a time (OpenCV's argument order)."""
  29:     return cv2.HOGDescriptor(window, (2 * cell, 2 * cell), (cell, cell), (cell, cell), bins,
  30:                              1, -1.0, 0, 0.2, False, 64, signed)
  31: 
  32: 
  33: _HOG_SIGN = _hog((SIGN_SIZE, SIGN_SIZE), cell=8, bins=18, signed=True)    # 1,800 numbers
  34: _HOG_DIGIT = _hog((32, 40), cell=8, bins=9)                              #   432
  35: _HOG_CENTRE = _hog((40, 40), cell=4, bins=9)                             # 2,916
  36: 
  37: 
  38: # ----------------------------------------------------------------------------- LBP texture
  39: def _uniform_lut():
  40:     """Map each 8-bit LBP code to one of the 58 "uniform" patterns (at most 2 bit flips
  41:     around the circle: edges, corners, line ends) or to bin 58 for everything else."""
  42:     lut = np.full(256, 58, np.uint8)
  43:     k = 0
  44:     for v in range(256):
  45:         bits = [(v >> i) & 1 for i in range(8)]
  46:         if sum(bits[i] != bits[(i + 1) % 8] for i in range(8)) <= 2:
  47:             lut[v] = k
  48:             k += 1
  49:     return lut
  50: 
  51: 
  52: UNIFORM_LUT = _uniform_lut()
  53: 
  54: 
  55: def lbp_histograms(gray, radius=2, grid=4):
  56:     """Compare each pixel with its 8 neighbours on a square `radius` px out (diagonals are
  57:     radius * 1.41 px away; no interpolation, unlike circular LBP). 1 = neighbour as bright or
  58:     brighter. Count the 59 pattern types in each cell of a grid x grid layout -> 59 * grid^2."""
  59:     r = radius
  60:     g = gray.astype(np.int16)
  61:     centre = g[r:-r, r:-r]
  62:     H, W = g.shape
  63:     neighbours = [(-r, -r), (-r, 0), (-r, r), (0, r), (r, r), (r, 0), (r, -r), (0, -r)]
  64:     code = np.zeros_like(centre, dtype=np.uint8)
  65:     for i, (dy, dx) in enumerate(neighbours):
  66:         code |= (g[r + dy:H - r + dy, r + dx:W - r + dx] >= centre).astype(np.uint8) << i
  67:     patterns = UNIFORM_LUT[code]
  68:     h, w = patterns.shape
  69:     hists = []
  70:     for gy in range(grid):
  71:         for gx in range(grid):
  72:             cell = patterns[gy * h // grid:(gy + 1) * h // grid, gx * w // grid:(gx + 1) * w // grid]
  73:             hist = np.bincount(cell.ravel(), minlength=59).astype(np.float32)
  74:             hists.append(hist / max(hist.sum(), 1))
  75:     e = np.concatenate(hists)
  76:     return e / (np.linalg.norm(e) + 1e-6) * np.sqrt(len(e))     # same overall scale as a HOG block
  77: 
  78: 
  79: # ----------------------------------------------------------------------------- stage 1
  80: def stage1_features(img, crop=CROP):
  81:     """Shape, colour and texture of the whole sign -> 4,544 numbers."""
  82:     sign = prepare_sign(img, SIGN_SIZE, crop, cv2.INTER_AREA)
  83:     gray = cv2.equalizeHist(cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY))    # stretch dark / washed-out photos
  84:     return np.concatenate([_HOG_SIGN.compute(gray).ravel(),
  85:                            _HOG_SIGN.compute(redness(sign)).ravel(),
  86:                            lbp_histograms(gray)]).astype(np.float32)
  87: 
  88: 
  89: # ----------------------------------------------------------------------------- stage 2
  90: def _unit(a):
  91:     """Stretch to the range 0..1 (min -> 0, max -> 1)."""
  92:     return cv2.normalize(a.astype(np.float32), None, 0, 1, cv2.NORM_MINMAX)
  93: 
  94: 
  95: def _u8(a01):
  96:     return (a01 * 255).astype(np.uint8)
  97: 
  98: 
  99: def digit_features(img, crop=CROP):
 100:     """The digits and the centre symbol, zoomed in -> 4,260 numbers.
 101: 
 102:     Speed 20 and Speed 30 differ only in the left digit, so it gets its own HOG.
 103:     """
 104:     S = DIGIT_SIZE
 105:     sign = prepare_sign(img, S, crop, cv2.INTER_CUBIC)                 # cubic: most signs are enlarged
 106:     gray = cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY)
 107: 
 108:     band = _unit(cv2.equalizeHist(gray[int(.2 * S):int(.8 * S), int(.08 * S):int(.92 * S)]))  # digit band
 109:     left = band[:, :band.shape[1] // 2 + 2]                            # left digit, +2 px margin
 110:     left_hog = _HOG_DIGIT.compute(_u8(cv2.resize(left, (32, 40)))).ravel()
 111:     band_thumb = cv2.resize(band, (24, 14), interpolation=cv2.INTER_AREA).ravel()
 112: 
 113:     centre = _unit(gray[int(.2 * S):int(.8 * S), int(.2 * S):int(.8 * S)])   # digits or truck/car
 114:     centre_hog = _HOG_CENTRE.compute(_u8(cv2.resize(centre, (40, 40)))).ravel()
 115:     centre_thumb = cv2.resize(centre, (24, 24), interpolation=cv2.INTER_AREA).ravel()
 116: 
 117:     return np.concatenate([left_hog, band_thumb, centre_hog, centre_thumb]).astype(np.float32)
FILE pipeline/classifier.py
   1: """
   2: classifier.py â€” the two-stage classifier that is saved inside model.joblib.
   3: 
   4: Stage 1: stage-1 features -> scaler -> PCA 192 -> RBF SVM, all 5 classes.
   5: Stage 2: every image stage 1 calls Speed 20 or Speed 30 is re-decided. Two opinions are
   6:          weighed by a small logistic model (the "combiner"):
   7:            - stage 1's own Speed 20 vs 30 score (the part of its SVM that separates those two)
   8:            - the score of a specialist SVM trained on those two classes, on digit features
   9:          train.py fits the combiner on out-of-fold scores, so it learns how far to trust each.
  10: """
  11: 
  12: import numpy as np
  13: from sklearn.decomposition import PCA
  14: from sklearn.pipeline import make_pipeline
  15: from sklearn.preprocessing import StandardScaler
  16: from sklearn.svm import SVC
  17: 
  18: from .config import PAIR, PCA_DIMS, SVM_C
  19: from .features import digit_features, stage1_features
  20: 
  21: 
  22: def make_svm(C=SVM_C, pca=PCA_DIMS):
  23:     """scaler -> PCA -> RBF SVM. "balanced" weights stop the rare Speed 20 class being ignored.
  24:     The randomized PCA solver is fixed on purpose: the automatic choice crashed under threads."""
  25:     return make_pipeline(StandardScaler(),
  26:                          PCA(n_components=pca, svd_solver="randomized", random_state=0),
  27:                          SVC(C=C, gamma="scale", class_weight="balanced"))
  28: 
  29: 
  30: def pair_score(stage1, X1):
  31:     """Stage 1's own Speed 20 vs 30 score. A 5-class SVM is 10 two-class SVMs (one per pair of
  32:     classes); this is the one trained on classes 0 and 1 only. Positive leans Speed 20."""
  33:     svc = stage1[-1]
  34:     old = svc.decision_function_shape
  35:     svc.decision_function_shape = "ovo"                      # one column per pair; (0, 1) comes first
  36:     try:
  37:         return stage1.decision_function(X1)[:, 0]
  38:     finally:
  39:         svc.decision_function_shape = old
  40: 
  41: 
  42: class TwoStageSignClassifier:
  43:     def __init__(self, combiner):
  44:         self.combiner = combiner          # logistic model: [stage-1 score, specialist score] -> 1 = Speed 30
  45: 
  46:     def fit(self, X1, y, X2, y2):
  47:         """X1, y: stage-1 features of all training rows.
  48:         X2, y2: digit features of the Speed 20 / Speed 30 rows only."""
  49:         self.stage1 = make_svm().fit(X1, y)
  50:         self.stage2 = make_svm().fit(X2, y2)
  51:         return self
  52: 
  53:     def pair_scores(self, X1, X2):
  54:         return np.c_[pair_score(self.stage1, X1), self.stage2.decision_function(X2)]
  55: 
  56:     def predict_features(self, X1, X2):
  57:         pred = self.stage1.predict(X1).astype(int)
  58:         routed = np.isin(pred, PAIR)                     # stage 1 said 20 or 30
  59:         if routed.any():
  60:             is30 = self.combiner.predict(self.pair_scores(X1[routed], X2[routed]))
  61:             pred[routed] = np.where(is30 == 1, PAIR[1], PAIR[0])
  62:         return pred
  63: 
  64:     def predict(self, images):
  65:         """Raw BGR images in, labels 0-4 out."""
  66:         X1 = np.stack([stage1_features(im) for im in images])
  67:         X2 = np.stack([digit_features(im) for im in images])
  68:         return self.predict_features(X1, X2)
FILE pipeline/config.py
   1: """
   2: config.py â€” every setting of the final pipeline, in one place.
   3: 
   4: Each value was chosen by experiment; the evidence is in Docs/agents.md (sections 3 and 7).
   5: """
   6: 
   7: CLASS_NAMES = {
   8:     0: "Speed limit 20",
   9:     1: "Speed limit 30",
  10:     2: "No heavy trucks",
  11:     3: "Priority at intersection",
  12:     4: "Go straight",
  13: }
  14: 
  15: # ---------------------------------------------------------------- preprocessing
  16: CROP = 0.15          # fraction cut from EACH edge: GTSRB keeps ~10% background around the sign
  17: SIGN_SIZE = 48       # stage 1 looks at the whole sign at 48 x 48 pixels
  18: DIGIT_SIZE = 64      # stage 2 zooms the sign to 64 x 64 to read the digits
  19: 
  20: # ---------------------------------------------------------------- classifier
  21: SVM_C = 10.0         # RBF SVM regularisation, both stages
  22: PCA_DIMS = 192       # numbers kept by PCA before each SVM
  23: PAIR = (0, 1)        # stage 2 re-decides every image stage 1 calls Speed 20 or Speed 30
  24: FALLBACK_LABEL = 1   # label for an unreadable image: Speed 30, the most common class
  25: COMBINER_C = 1.0     # regularisation of the logistic model weighing stage 1 vs the specialist
  26: 
  27: # ---------------------------------------------------------------- training data
  28: K_RARE = 10                  # extra jittered copies of each Speed 20 image (only 7 real signs)
  29: K_DEFECT = 1                 # copies of every image with one synthetic defect (glare, blur, ...)
  30: MULTI_CROPS = (0.12, 0.18)   # every image again with a smaller and a larger border crop

 succeeded in 373ms:
FILE exploration/opinions.py
   1: """
   2: opinions.py - "opinions" for the Speed 20 vs Speed 30 decision, screened by pair_screen.py.
   3: 
   4: An opinion = a feature function + a model that gives one score per photo, POSITIVE = Speed 30.
   5: Today's referee uses two opinions: stage 1's own 20-vs-30 score ('s1pair') and the digit
   6: specialist ('digit'), weighed by a logistic combiner. Any set of opinions can be combined.
   7: 
   8: Each entry of OPINIONS is a dict:
   9:     feature(img, crop=0.15) -> 1-D vector  (None for 'meta' opinions computed per photo)
  10:     fit(X, rows, labels, ctx) -> model     (ctx: per-row 'src', 'kind', 'group', 'y' arrays;
  11:                                             labels = ctx['y'][rows])
  12:     score(model, X, rows) -> scores
  13:     labels: which classes' training copies it needs (PAIR for all pair opinions)
  14: """
  15: import cv2
  16: import numpy as np
  17: from sklearn.linear_model import LogisticRegression
  18: from sklearn.neighbors import KNeighborsClassifier
  19: 
  20: from exploration.common import LeanPCA, LeanSVM, PAIR
  21: from pipeline import features as F
  22: from pipeline.images import prepare_sign
  23: from research import exp_digit_anchor as ANC
  24: from research import methods as M
  25: 
  26: OPINIONS = {}
  27: 
  28: 
  29: def opinion(name, feature, fit=None, score=None, labels=PAIR, about=""):
  30:     OPINIONS[name] = dict(name=name, feature=feature, labels=labels, about=about,
  31:                           fit=fit or svm_fit(192), score=score or svm_score)
  32: 
  33: 
  34: def svm_fit(k=192, C=10.0, **kw):
  35:     def fit(X, rows, labels, ctx):
  36:         return LeanSVM(k=k, C=C, **kw).fit(X, rows, labels)
  37:     return fit
  38: 
  39: 
  40: def svm_score(model, X, rows):
  41:     return model.decision_function(X, rows)
  42: 
  43: 
  44: # ----------------------------------------------------------------------------- today's two opinions
  45: def s1_feat(img, crop=0.15):
  46:     return F.stage1_features(img, crop)
  47: 
  48: 
  49: def digit_feat(img, crop=0.15):
  50:     return F.digit_features(img, crop)
  51: 
  52: 
  53: opinion("s1pair", s1_feat, about="binary SVM on stage-1 features of 20/30 rows (proxy of stage 1's own pair score)")
  54: opinion("digit", digit_feat, about="today's digit specialist")
  55: 
  56: 
  57: # ----------------------------------------------------------------------------- earlier research leads
  58: def anchor_feat(img, crop=0.15):
  59:     """The zero-aligned left digit (research/exp_digit_anchor.py) WITHOUT the base digit block."""
  60:     aligned = ANC.left_ink(img, crop)
  61:     hog = ANC.ANCHOR_HOG.compute(np.uint8(aligned * 255)).ravel()
  62:     thumb = cv2.resize(aligned, (12, 16), interpolation=cv2.INTER_AREA)
  63:     rows_ = thumb.reshape(16, 3, 4).mean(axis=2)
  64:     cols_ = thumb.reshape(4, 4, 12).mean(axis=1)
  65:     return np.concatenate([hog, thumb.ravel(), rows_.ravel(), cols_.ravel()]).astype(np.float32)
  66: 
  67: 
  68: opinion("anchor", anchor_feat, fit=svm_fit(128), about="zero-aligned left digit (earlier session's lead)")
  69: 
  70: 
  71: def ink_thumb(img, crop=0.15):
  72:     return cv2.resize(ANC.left_ink(img, crop), (12, 16), interpolation=cv2.INTER_AREA).ravel().astype(np.float32)
  73: 
  74: 
  75: class _Templates:
  76:     """Occlusion-tolerant template match of the aligned left digit (research/exp_digit_templates)."""
  77: 
  78:     def __init__(self, X, rows, labels, ctx):
  79:         from research.exp_digit_templates import TemplateMatcher
  80:         o = rows[ctx["kind"][rows] == "orig"]
  81:         self.m = TemplateMatcher(np.asarray(X[o], np.float32), labels[np.isin(rows, o)], ctx["group"][o])
  82: 
  83: 
  84: opinion("templates", ink_thumb,
  85:         fit=lambda X, rows, labels, ctx: _Templates(X, rows, labels, ctx),
  86:         score=lambda m, X, rows: m.m.decision_function(np.asarray(X[rows], np.float32)),
  87:         about="occlusion-tolerant templates of the aligned left digit (earlier session)")
  88: 
  89: _HOG48S = F._hog((48, 48), cell=8, bins=18, signed=True)
  90: 
  91: 
  92: def blackhat_feat(img, crop=0.15):
  93:     sign = prepare_sign(img, 48, crop, cv2.INTER_AREA)
  94:     gray = cv2.equalizeHist(cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY))
  95:     return _HOG48S.compute(M.blackhat(gray)).ravel()
  96: 
  97: 
  98: opinion("blackhat", blackhat_feat, about="signed HOG of the black-hat (thin dark strokes) of the whole sign (round-3 Q5)")
  99: 
 100: 
 101: # ----------------------------------------------------------------------------- new opinions
 102: def _lin_fit(k=192, C=0.05):
 103:     def fit(X, rows, labels, ctx):
 104:         p = LeanPCA(k).fit(X, rows)
 105:         Z = p.transform(X, rows)
 106:         sd = Z.std(0) + 1e-6
 107:         lr = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(Z / sd, labels)
 108:         return (p, sd, lr)
 109:     return fit
 110: 
 111: 
 112: def _lin_score(m, X, rows):
 113:     p, sd, lr = m
 114:     return lr.decision_function(p.transform(X, rows) / sd)
 115: 
 116: 
 117: opinion("digit_lr", digit_feat, fit=_lin_fit(), score=_lin_score, about="linear (logistic) digit specialist")
 118: opinion("anchor_lr", anchor_feat, fit=_lin_fit(128), score=_lin_score, about="linear model on the aligned digit")
 119: 
 120: 
 121: def _knn_fit(k=64, n=15):
 122:     def fit(X, rows, labels, ctx):
 123:         o = rows[ctx["kind"][rows] != "extra"]                  # originals + crops, no defect copies
 124:         p = LeanPCA(k).fit(X, rows)
 125:         Z = p.transform(X, o)
 126:         sd = Z.std(0) + 1e-6
 127:         knn = KNeighborsClassifier(n_neighbors=n, weights="distance").fit(Z / sd, ctx["y"][o])
 128:         return (p, sd, knn)
 129:     return fit
 130: 
 131: 
 132: def _knn_score(m, X, rows):
 133:     p, sd, knn = m
 134:     pr = knn.predict_proba(p.transform(X, rows) / sd)[:, 1]
 135:     return np.log((pr + .02) / (1.02 - pr))
 136: 
 137: 
 138: opinion("anchor_knn", anchor_feat, fit=_knn_fit(), score=_knn_score, about="15-NN vote on the aligned digit (PCA 64)")
 139: 
 140: 
 141: # Robust part voting: the left-digit window is cut into patches; each patch gets its own linear
 142: # model; the photo's score is the MEDIAN of the patch scores, so a few occluded patches cannot
 143: # overturn the others.
 144: _PATCH_HOG = F._hog((16, 16), cell=8, bins=9)
 145: 
 146: 
 147: def patch_feat(img, crop=0.15):
 148:     a = np.uint8(ANC.left_ink(img, crop) * 255)                 # 24 x 32 aligned left digit
 149:     pads = cv2.copyMakeBorder(a, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=0)   # 32 x 40
 150:     out = []
 151:     for yy in range(0, 40 - 16 + 1, 8):
 152:         for xx in range(0, 32 - 16 + 1, 8):
 153:             out.append(_PATCH_HOG.compute(pads[yy:yy + 16, xx:xx + 16]).ravel())
 154:     return np.concatenate(out).astype(np.float32)              # 4 x 3 patches x 36 = 432
 155: 
 156: 
 157: class _PatchVote:
 158:     def __init__(self, X, rows, labels, ctx, n_patch=12, d=36):
 159:         A = np.asarray(X[rows], np.float32).reshape(len(rows), n_patch, d)
 160:         self.models = []
 161:         for j in range(n_patch):
 162:             Z = A[:, j]
 163:             mu, sd = Z.mean(0), Z.std(0) + 1e-6
 164:             lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000).fit((Z - mu) / sd, labels)
 165:             self.models.append((mu, sd, lr))
 166:         self.n, self.d = n_patch, d
 167: 
 168:     def score(self, X, rows):
 169:         A = np.asarray(X[rows], np.float32).reshape(len(rows), self.n, self.d)
 170:         s = np.stack([lr.decision_function((A[:, j] - mu) / sd) for j, (mu, sd, lr) in enumerate(self.models)], 1)
 171:         return np.median(s, axis=1)
 172: 
 173: 
 174: opinion("patchvote", patch_feat, fit=lambda X, rows, labels, ctx: _PatchVote(X, rows, labels, ctx),
 175:         score=lambda m, X, rows: m.score(X, rows),
 176:         about="median of 12 per-patch linear votes on the aligned digit (occlusion-robust)")
 177: 
 178: 
 179: # Digit specialist at a larger zoom (80 px; round-1 sweep: zoom 80 helped a little alone).
 180: def digit80_feat(img, crop=0.15):
 181:     S = 80
 182:     sign = prepare_sign(img, S, crop, cv2.INTER_CUBIC)
 183:     gray = cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY)
 184:     band = F._unit(cv2.equalizeHist(gray[int(.2 * S):int(.8 * S), int(.08 * S):int(.92 * S)]))
 185:     left = band[:, :band.shape[1] // 2 + 2]
 186:     left_hog = F._HOG_DIGIT.compute(F._u8(cv2.resize(left, (32, 40)))).ravel()
 187:     centre = F._unit(gray[int(.2 * S):int(.8 * S), int(.2 * S):int(.8 * S)])
 188:     centre_hog = F._HOG_CENTRE.compute(F._u8(cv2.resize(centre, (40, 40)))).ravel()
 189:     return np.concatenate([left_hog, centre_hog]).astype(np.float32)
 190: 
 191: 
 192: opinion("digit80", digit80_feat, about="digit + centre HOG at 80 px zoom")
 193: 
 194: 
 195: # Meta opinion: how big the photo is (small photos fail ~10x as often). Lets the combiner learn
 196: # to trust each opinion differently on tiny photos (used with interactions in pair_screen).
 197: def size_of(img):
 198:     return float(np.log(min(img.shape[:2])))
 199: 
 200: 
 201: OPINIONS["logsize"] = dict(name="logsize", feature=None, meta=size_of, labels=PAIR,
 202:                            about="log of the photo's smaller side (combiner input only)")
 203: 
 204: 
 205: # ----------------------------------------------------------------------------- batch 2
 206: def _windows(img, crop=0.15):
 207:     """Black-hat ink of the sign (64 px), the zero found by the anchor's template match, and two
 208:     aligned 24 x 32 windows: the left digit and the zero itself (same scale)."""
 209:     sign = prepare_sign(img, 64, crop, cv2.INTER_CUBIC)
 210:     gray = cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY)
 211:     ink = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, ANC.CLOSING_KERNEL).astype(np.float32)
 212:     right = ink[12:54, 30:58]
 213:     best = (.28, 42.0, 33.0, 1.0)
 214:     for template in ANC.ZERO_TEMPLATES:
 215:         h, w = template.shape
 216:         sc = cv2.matchTemplate(right, template, cv2.TM_CCOEFF_NORMED)
 217:         yy, xx = np.indices(sc.shape)
 218:         cx, cy = xx + 30 + w // 2, yy + 12 + h // 2
 219:         sc -= .002 * ((cx - 42) ** 2 + (cy - 33) ** 2)
 220:         _, s, _, (x, y) = cv2.minMaxLoc(sc)
 221:         if s > best[0]:
 222:             best = (s, float(cx[y, x]), float(cy[y, x]), h / 27.0)
 223:     match, cx, cy, scale = best
 224: 
 225:     def window(centre_x):
 226:         M = np.float32([[scale, 0, centre_x - 11.5 * scale], [0, scale, cy - 15.5 * scale]])
 227:         return cv2.warpAffine(ink, M, (24, 32), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
 228: 
 229:     left, zero = window(cx - 17 * scale), window(cx)
 230:     norm = max(4.0, np.percentile(zero, 95))            # the zero's own ink strength sets the scale
 231:     return np.clip(left / norm, 0, 1.5), np.clip(zero / norm, 0, 1.5), match
 232: 
 233: 
 234: _HOG_W = F._hog((24, 32), cell=4, bins=9)
 235: 
 236: 
 237: def selfref_feat(img, crop=0.15):
 238:     """The left digit judged against the sign's OWN zero: both share the photo's blur, lighting
 239:     and resolution. HOG of the left digit (scaled by the zero's ink), HOG of the difference
 240:     left - zero, thumbnails, correlations of the left digit with the zero (whole / right half)."""
 241:     left, zero, match = _windows(img, crop)
 242:     u8 = lambda a: np.uint8(np.clip(a, 0, 1) * 255)
 243:     diff = np.clip(0.5 + 0.5 * (left - zero), 0, 1)
 244: 
 245:     def ncc(a, b):
 246:         a, b = a - a.mean(), b - b.mean()
 247:         return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))
 248: 
 249:     th = lambda a: cv2.resize(a, (12, 16), interpolation=cv2.INTER_AREA).ravel()
 250:     scal = [ncc(left, zero), ncc(left[:, 12:], zero[:, 12:]), ncc(left[:, :12], zero[:, :12]),
 251:             ncc(left[16:], zero[16:]), ncc(left[:16], zero[:16]), match, left.mean(), zero.mean()]
 252:     return np.concatenate([_HOG_W.compute(u8(left)).ravel(), _HOG_W.compute(u8(diff)).ravel(),
 253:                            th(left), th(diff), np.array(scal) * 4]).astype(np.float32)
 254: 
 255: 
 256: opinion("selfref", selfref_feat, fit=svm_fit(128),
 257:         about="left digit compared with the sign's own zero (shared blur / light / size)")
 258: 
 259: 
 260: def struct_feat(img, crop=0.15):
 261:     """Classic OCR 'zoning + crossings' of the aligned left digit: ink per row and per column,
 262:     3 x 4 zone means, how many ink strokes a line crosses at 6 heights and 4 widths, centroid and
 263:     spread. Coarse on purpose: survives blur and low resolution."""
 264:     left, _, _ = _windows(img, crop)
 265:     a = np.clip(left, 0, 1)
 266:     b = (a > 0.45).astype(np.int8)
 267:     rows_ = a.mean(1)
 268:     cols_ = a.mean(0)
 269:     zones = a.reshape(4, 8, 3, 8).mean((1, 3)).ravel()
 270:     cross_r = [np.count_nonzero(np.diff(b[r]) == 1) for r in (4, 9, 14, 18, 23, 28)]
 271:     cross_c = [np.count_nonzero(np.diff(b[:, c]) == 1) for c in (4, 9, 14, 19)]
 272:     yy, xx = np.mgrid[0:32, 0:24]
 273:     s = a.sum() + 1e-6
 274:     cy, cx = (a * yy).sum() / s, (a * xx).sum() / s
 275:     sy, sx = np.sqrt((a * (yy - cy) ** 2).sum() / s), np.sqrt((a * (xx - cx) ** 2).sum() / s)
 276:     return np.concatenate([rows_, cols_, zones, cross_r, cross_c, [cy / 32, cx / 24, sy / 32, sx / 24, a.mean()]]).astype(np.float32)
 277: 
 278: 
 279: opinion("struct", struct_feat, fit=svm_fit(48), about="zoning + stroke crossings of the aligned left digit (OCR-style)")
 280: 
 281: 
 282: def lbpleft_feat(img, crop=0.15):
 283:     """LBP texture of the aligned left digit (radius 1, 2 x 2 grid)."""
 284:     left, _, _ = _windows(img, crop)
 285:     g = np.uint8(np.clip(left, 0, 1) * 255)
 286:     return F.lbp_histograms(g, radius=1, grid=2)
 287: 
 288: 
 289: opinion("lbpleft", lbpleft_feat, fit=svm_fit(96), about="LBP of the aligned left digit")
 290: 
 291: 
 292: # ----------------------------------------------------------------------------- batch 3
 293: class _Bag:
 294:     """Average of several specialist SVMs, each trained on a random 70% of the training SIGNS.
 295:     With only 5-6 Speed 20 signs per fold, one model leans on whichever signs it saw; the bag
 296:     averages that out."""
 297: 
 298:     def __init__(self, X, rows, labels, ctx, n=5, frac=0.7, k=192):
 299:         rng = np.random.default_rng(0)
 300:         g = ctx["group"][rows]
 301:         tracks = np.unique(g)
 302:         self.models = []
 303:         for _ in range(n):
 304:             # sample per class so every bag keeps both classes
 305:             keep = []
 306:             for c in (0, 1):
 307:                 tc = np.unique(g[labels == c])
 308:                 keep += list(rng.choice(tc, max(2, int(round(frac * len(tc)))), replace=False))
 309:             r = rows[np.isin(g, keep)]
 310:             self.models.append(LeanSVM(k=k).fit(X, r, ctx["y"][r]))
 311: 
 312:     def score(self, X, rows):
 313:         return np.mean([m.decision_function(X, rows) for m in self.models], axis=0)
 314: 
 315: 
 316: opinion("digit_bag", digit_feat, fit=lambda X, rows, labels, ctx: _Bag(X, rows, labels, ctx),
 317:         score=lambda m, X, rows: m.score(X, rows), about="bag of 5 digit specialists, each on 70% of the signs")
 318: 
 319: 
 320: def _dsift():
 321:     return cv2.SIFT_create()
 322: 
 323: 
 324: _SIFT = None
 325: 
 326: 
 327: def dsift_left_feat(img, crop=0.15):
 328:     """Dense SIFT on the aligned left digit (upsampled x2 to 48 x 64): 2 x 3 grid of 16-px patches."""
 329:     global _SIFT
 330:     if _SIFT is None:
 331:         _SIFT = _dsift()
 332:     left, _, _ = _windows(img, crop)
 333:     g = cv2.resize(np.uint8(np.clip(left, 0, 1) * 255), (48, 64), interpolation=cv2.INTER_LINEAR)
 334:     kps = [cv2.KeyPoint(float(x), float(y), 16) for y in (12, 32, 52) for x in (14, 34)]
 335:     _, d = _SIFT.compute(g, kps)
 336:     d = np.zeros((6, 128), np.float32) if d is None or len(d) != 6 else d
 337:     d = np.sqrt(d / (d.sum(1, keepdims=True) + 1e-6))      # RootSIFT
 338:     return d.ravel().astype(np.float32)
 339: 
 340: 
 341: opinion("dsift_left", dsift_left_feat, fit=svm_fit(128), about="dense RootSIFT of the aligned left digit")
 342: 
 343: 
 344: def _gabor_bank():
 345:     ks = []
 346:     for lam in (6.0, 10.0):
 347:         for th in np.arange(4) * np.pi / 4:
 348:             k = cv2.getGaborKernel((11, 11), 0.5 * lam, th, lam, 0.6, 0)
 349:             ks.append((k - k.mean()).astype(np.float32))
 350:     return ks
 351: 
 352: 
 353: _GABOR = _gabor_bank()
 354: 
 355: 
 356: def gabor_left_feat(img, crop=0.15):
 357:     """8 Gabor filters (2 scales x 4 orientations) on the aligned left digit, |response| pooled 4 x 3."""
 358:     left, _, _ = _windows(img, crop)
 359:     a = np.clip(left, 0, 1).astype(np.float32)
 360:     out = []
 361:     for k in _GABOR:
 362:         r = np.abs(cv2.filter2D(a, cv2.CV_32F, k))
 363:         out.append(r.reshape(4, 8, 3, 8).mean((1, 3)).ravel())
 364:     return np.concatenate(out).astype(np.float32)
 365: 
 366: 
 367: opinion("gabor_left", gabor_left_feat, fit=svm_fit(64), about="Gabor bank on the aligned left digit")
 368: 
 369: 
 370: def leftmc_feat(img, crop=0.15):
 371:     """Left-digit HOG + band thumbnail at three crops (crop-0.03, crop, crop+0.03): scale variety in one vector."""
 372:     S = 64
 373:     out = []
 374:     for c in (crop - 0.03, crop, crop + 0.03):
 375:         sign = prepare_sign(img, S, c, cv2.INTER_CUBIC)
 376:         gray = cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY)
 377:         band = F._unit(cv2.equalizeHist(gray[int(.2 * S):int(.8 * S), int(.08 * S):int(.92 * S)]))
 378:         left = band[:, :band.shape[1] // 2 + 2]
 379:         out.append(F._HOG_DIGIT.compute(F._u8(cv2.resize(left, (32, 40)))).ravel())
 380:         out.append(cv2.resize(band, (24, 14), interpolation=cv2.INTER_AREA).ravel())
 381:     return np.concatenate(out).astype(np.float32)
 382: 
 383: 
 384: opinion("leftmc", leftmc_feat, about="left digit at three crops in one vector")
 385: 
 386: 
 387: # ----------------------------------------------------------------------------- 30 vs trucks (second referee)
 388: # Stage 1's own mistakes are mostly Speed 30 <-> No trucks on tiny, glared photos. Same idea as the
 389: # 20/30 referee: specialists trained on classes 1 and 2 only (score positive = No trucks).
 390: opinion("digit12", digit_feat, labels=(1, 2), about="digit/centre specialist, Speed 30 vs No trucks")
 391: opinion("selfref12", selfref_feat, fit=svm_fit(128), labels=(1, 2),
 392:         about="zero-aligned windows + zero match score, Speed 30 vs No trucks")
FILE comparison/common.py
   1: """
   2: common.py - what both comparison runners share: the splits, the photo lists and the result-file layout.
   3: 
   4: Result file (comparison/results/<pipeline>_runs.json), the same for every pipeline:
   5:     photos        the 6,960 training photo names (load order), labels, track of each
   6:     outside       {"clean"|"damaged": {"names", "labels"}}  (2,250 GTSRB test photos each)
   7:     splits        {split id: {"fold_pred": [label or -1 per photo], "fold_of_photo": [1-5 or 0], "seconds"}}
   8:                   fold_pred = each pool photo predicted by the model of the fold that held it out;
   9:                   -1 = the photo is in this split's test.
  10:     tests         {test id: {"test_pred": [label or -1 per photo], "outside_clean": [...],
  11:                    "outside_damaged": [...], "seconds"}}
  12:                   one model per test id, trained on ALL of that split's non-test signs
  13:                   (shuffles sharing a test id share this model).
  14: """
  15: import json
  16: import pathlib
  17: 
  18: import numpy as np
  19: 
  20: ABD = pathlib.Path(__file__).resolve().parent.parent
  21: REPO = ABD.parent
  22: SPLITS = ABD / "comparison" / "splits" / "all_splits.json"
  23: RESULTS = ABD / "comparison" / "results"
  24: TRAIN_DIR = ABD / "images" / "training_set"
  25: OUTSIDE = ABD / "images" / "outside_tests"
  26: 
  27: 
  28: def load_splits():
  29:     """All 43 splits in all_splits.json (kept for the record)."""
  30:     return json.loads(SPLITS.read_text(encoding="utf-8"))["splits"]
  31: 
  32: 
  33: def active_splits():
  34:     """The 23 splits actually run. 2026-11-20 the user cut the run time: the 10 new tests keep only
  35:     their first fold shuffle (s0); Ali's 10 splits and the locked test's 3 shuffles all stay.
  36:     Every one of the 11 own tests is still scored, so the test sets still vary."""
  37:     return [s for s in load_splits() if not (s["family"] == "new" and s["shuffle"] > 0)]
  38: 
  39: 
  40: def outside_files(kind):
  41:     """Sorted (path, label, 'class/name') of an outside folder."""
  42:     files = sorted((OUTSIDE / kind).rglob("*.png"))
  43:     return files, np.array([int(p.parent.name) for p in files]), [f"{p.parent.name}/{p.name}" for p in files]
  44: 
  45: 
  46: def track_of(name):
  47:     """'00010_00033_00006.png' with label 2 -> '2_00033' (the id used in all_splits.json)."""
  48:     return name.split("_")[1]
  49: 
  50: 
  51: def load_results(path):
  52:     if path.exists():
  53:         return json.loads(path.read_text(encoding="utf-8"))
  54:     return None
  55: 
  56: 
  57: def save_results(path, rep):
  58:     tmp = path.with_suffix(".tmp")
  59:     tmp.write_text(json.dumps(rep, separators=(",", ":")), encoding="utf-8")
  60:     tmp.replace(path)
  61: 
  62: 
  63: def order(splits):
  64:     """Run order: one test id after another, so a partial run already covers whole tests."""
  65:     seen, out = [], {}
  66:     for s in splits:
  67:         if s["test_id"] not in out:
  68:             seen.append(s["test_id"])
  69:             out[s["test_id"]] = []
  70:         out[s["test_id"]].append(s)
  71:     return [(t, out[t]) for t in seen]
FILE pipeline/training.py
   1: """
   2: training.py â€” helpers train.py needs (research/ reuses them too).
   3: 
   4:     build_augmented()   extra training images, made once from the originals
   5:     extract()           one feature function over many images, in parallel
   6: """
   7: 
   8: import numpy as np
   9: from joblib import Parallel, delayed
  10: 
  11: from . import augment as A
  12: from .config import K_DEFECT, K_RARE
  13: 
  14: 
  15: def build_augmented(images, y, k_rare=K_RARE, k_defect=K_DEFECT, seed=0, defect_fn=A.training_defect):
  16:     """Return (source index, image, kind) for every extra training image.
  17: 
  18:     - k_rare jittered copies of each Speed 20 image (kind "rare"): only 7 real signs exist.
  19:     - k_defect copies of EVERY image with one random defect (kind "defect"), so the model
  20:       has seen occluders, glare, blur, low resolution, noise, darkness and uneven light.
  21:       defect_fn=augment.corrupt gives the pre-round-4 recipe (research uses it to reproduce
  22:       older results).
  23:     The source index lets cross-validation keep each copy on its original's side of a split.
  24:     """
  25:     rng = np.random.default_rng(seed)
  26:     src, out, kind = [], [], []
  27:     for i, (im, lab) in enumerate(zip(images, y)):
  28:         for _ in range(k_rare if lab == 0 else 0):
  29:             src.append(i); out.append(A.jitter(im, rng)); kind.append("rare")
  30:         for _ in range(k_defect):
  31:             base = A.jitter(im, rng) if lab == 0 else im
  32:             src.append(i); out.append(defect_fn(base, rng)); kind.append("defect")
  33:     return np.array(src), out, np.array(kind)
  34: 
  35: 
  36: def extract(images, feature_fn, n_jobs=10):
  37:     """feature_fn applied to every image -> one row per image (threads; OpenCV releases the GIL)."""
  38:     return np.stack(Parallel(n_jobs=n_jobs, backend="threading")(delayed(feature_fn)(im) for im in images))
FILE pipeline/data.py
   1: """
   2: data.py â€” load the training set from either the original zip or an extracted folder.
   3: 
   4: Layout expected (both forms):   <root>/<label>/<signId>_<trackId>_<frameId>.png
   5: `track` = one physical sign filmed over 30 consecutive frames. Frames of one
   6: track are near-duplicates, so they must never be split between train and
   7: validation (that would leak and inflate scores). We return a group id per image.
   8: """
   9: 
  10: import pathlib
  11: import zipfile
  12: 
  13: import numpy as np
  14: 
  15: from .images import decode_image
  16: 
  17: 
  18: def _decode(buf):
  19:     img = decode_image(buf)                 # same decoder as predict.py
  20:     assert img is not None
  21:     return img
  22: 
  23: 
  24: def load_training_set(path):
  25:     """Return (images, labels, groups, names). `path` = zip file or folder."""
  26:     path = pathlib.Path(path)
  27:     items = []                                      # (relative name, bytes)
  28:     if path.is_file() and path.suffix.lower() == ".zip":
  29:         with zipfile.ZipFile(path) as zf:
  30:             for n in sorted(zf.namelist()):
  31:                 if n.lower().endswith(".png"):
  32:                     items.append((n, zf.read(n)))
  33:     else:
  34:         for p in sorted(path.rglob("*.png")):
  35:             items.append((p.relative_to(path).as_posix(), p.read_bytes()))
  36: 
  37:     images, labels, groups, names = [], [], [], []
  38:     for n, buf in items:
  39:         parts = n.split("/")
  40:         label = int(parts[-2])
  41:         track = parts[-1].split("_")[1]
  42:         images.append(_decode(buf))
  43:         labels.append(label)
  44:         groups.append(f"{label}_{track}")
  45:         names.append(parts[-1])
  46:     return images, np.array(labels), np.array(groups), names
FILE pipeline/augment.py
   1: """
   2: augment.py â€” synthetic image variations, used ONLY at training time.
   3: 
   4: Two uses:
   5:   * jitter(): small, realistic changes (pose, light, blur) to multiply the rare
   6:     Speed 20 class, which has only 7 physical signs in the training set.
   7:   * corrupt(): the defects named in the brief (uneven lighting, glare, partial
   8:     occlusion, blur, noise, darkness), used both as extra training data and as a
   9:     stress test of the trained model (research/evaluate.py).
  10: All functions take a numpy Generator so results are reproducible.
  11: """
  12: 
  13: import cv2
  14: import numpy as np
  15: 
  16: 
  17: def jitter(img, rng):
  18:     """Small rotation / scale / shift + gamma + optional light blur."""
  19:     h, w = img.shape[:2]
  20:     M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-8, 8), rng.uniform(0.92, 1.08))
  21:     M[0, 2] += rng.uniform(-1, 1) * 0.04 * w            # explicit shift, up to 4%
  22:     M[1, 2] += rng.uniform(-1, 1) * 0.04 * h
  23:     out = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
  24:     out = gamma(out, rng.uniform(0.6, 1.6))
  25:     if rng.random() < 0.3:
  26:         out = cv2.GaussianBlur(out, (3, 3), rng.uniform(0.5, 1.2))
  27:     return out
  28: 
  29: 
  30: # ----------------------------------------------------------------------------- defects
  31: def gamma(img, g):
  32:     lut = np.clip(255.0 * (np.arange(256) / 255.0) ** g, 0, 255).astype(np.uint8)
  33:     return cv2.LUT(img, lut)
  34: 
  35: 
  36: def uneven_light(img, rng):
  37:     """Multiply by a linear brightness ramp in a random direction (0.35x .. 1.3x)."""
  38:     h, w = img.shape[:2]
  39:     a = rng.uniform(0, 2 * np.pi)
  40:     yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
  41:     t = (np.cos(a) * (xx / w - .5) + np.sin(a) * (yy / h - .5)) + .5     # 0..1 across the image
  42:     lo, hi = rng.uniform(0.35, 0.7), rng.uniform(1.0, 1.3)
  43:     gain = lo + (hi - lo) * np.clip(t, 0, 1)
  44:     return np.clip(img.astype(np.float32) * gain[..., None], 0, 255).astype(np.uint8)
  45: 
  46: 
  47: def glare(img, rng):
  48:     """Add a bright, soft white blob (specular reflection)."""
  49:     h, w = img.shape[:2]
  50:     cx, cy = rng.uniform(.2, .8) * w, rng.uniform(.2, .8) * h
  51:     r = rng.uniform(.12, .3) * min(h, w)
  52:     yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
  53:     blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r)) * rng.uniform(0.6, 1.0)
  54:     out = img.astype(np.float32) * (1 - blob[..., None]) + 255.0 * blob[..., None]
  55:     return np.clip(out, 0, 255).astype(np.uint8)
  56: 
  57: 
  58: def occlude(img, rng):
  59:     """Cover 10-25% of the sign (the central 70% box) with a flat rectangle
  60:     entering from one side, like a branch, pole or another sign."""
  61:     h, w = img.shape[:2]
  62:     out = img.copy()
  63:     x0, y0, sw, sh = int(.15 * w), int(.15 * h), int(.7 * w), int(.7 * h)   # sign box
  64:     frac = rng.uniform(0.10, 0.25)
  65:     colour = rng.integers(0, 256, 3).tolist()
  66:     side = rng.integers(4)                          # 0 top, 1 bottom, 2 left, 3 right
  67:     if side < 2:
  68:         bh = max(1, int(round(frac * sh)))
  69:         ys = y0 if side == 0 else y0 + sh - bh
  70:         out[ys:ys + bh, x0:x0 + sw] = colour
  71:     else:
  72:         bw = max(1, int(round(frac * sw)))
  73:         xs = x0 if side == 2 else x0 + sw - bw
  74:         out[y0:y0 + sh, xs:xs + bw] = colour
  75:     return out
  76: 
  77: 
  78: def blur(img, rng):
  79:     if rng.random() < 0.5:                   # out of focus
  80:         s = rng.uniform(0.8, 1.6) * max(img.shape[:2]) / 40
  81:         return cv2.GaussianBlur(img, (0, 0), s)
  82:     k = max(3, int(rng.uniform(.08, .16) * max(img.shape[:2])) | 1)   # motion blur
  83:     ker = np.zeros((k, k), np.float32)
  84:     ker[k // 2, :] = 1.0 / k
  85:     M = cv2.getRotationMatrix2D((k / 2 - .5, k / 2 - .5), rng.uniform(0, 180), 1)
  86:     ker = cv2.warpAffine(ker, M, (k, k))
  87:     return cv2.filter2D(img, -1, ker / max(ker.sum(), 1e-6))
  88: 
  89: 
  90: def noise(img, rng):
  91:     n = rng.normal(0, rng.uniform(6, 16), img.shape)
  92:     return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)
  93: 
  94: 
  95: def dark(img, rng):
  96:     return gamma(img, rng.uniform(1.6, 2.6))
  97: 
  98: 
  99: DEFECTS = {"uneven_light": uneven_light, "glare": glare, "occlusion": occlude,
 100:            "blur": blur, "noise": noise, "dark": dark}
 101: 
 102: 
 103: def corrupt(img, rng, name=None):
 104:     """Apply one named defect, or a random one if `name` is None."""
 105:     if name is None:
 106:         name = list(DEFECTS)[rng.integers(len(DEFECTS))]
 107:     return DEFECTS[name](img, rng)
 108: 
 109: 
 110: # ----------------------------------------------------------------------------- realistic defects
 111: # Added in round 4 (Docs/agents.md 7.15): the dataset's own occluders are polygons across
 112: # the sign, glare is often clipped, and far-away signs are tiny. These copy that.
 113: 
 114: def polygon_occluder(img, rng):
 115:     """Dark convex polygon over the sign centre."""
 116:     h, w = img.shape[:2]
 117:     s = min(h, w)
 118:     cx, cy = w / 2 + rng.uniform(-.12, .12) * w, h / 2 + rng.uniform(-.12, .12) * h
 119:     half = rng.uniform(.15, .25) * s
 120:     pts = np.stack([cx + rng.uniform(-half, half, 6), cy + rng.uniform(-half, half, 6)], 1).astype(np.int32)
 121:     out = img.copy()
 122:     cv2.fillConvexPoly(out, cv2.convexHull(pts), tuple(int(v) for v in rng.integers(0, 70, 3)))
 123:     return out
 124: 
 125: 
 126: def thin_bars(img, rng):
 127:     """1-2 straight dark bars across the sign (poles, wires)."""
 128:     h, w = img.shape[:2]
 129:     s = min(h, w)
 130:     out = img.copy()
 131:     for _ in range(int(rng.integers(1, 3))):
 132:         a = rng.uniform(0, np.pi)
 133:         cx, cy = w / 2 + rng.uniform(-.2, .2) * s, h / 2 + rng.uniform(-.2, .2) * s
 134:         d = np.array([np.cos(a), np.sin(a)]) * s
 135:         cv2.line(out, (int(cx - d[0]), int(cy - d[1])), (int(cx + d[0]), int(cy + d[1])),
 136:                  tuple(int(v) for v in rng.integers(0, 60, 3)), max(1, int(round(rng.uniform(.02, .05) * s))))
 137:     return out
 138: 
 139: 
 140: def hard_glare(img, rng):
 141:     """Clipped, nearly opaque bright disc (glare() above is a soft blend)."""
 142:     h, w = img.shape[:2]
 143:     s = min(h, w)
 144:     mask = np.zeros((h, w), np.float32)
 145:     centre = (int(w / 2 + rng.uniform(-.25, .25) * s), int(h / 2 + rng.uniform(-.25, .25) * s))
 146:     cv2.circle(mask, centre, max(1, int(rng.uniform(.08, .18) * s)), 1.0, -1)
 147:     a = cv2.GaussianBlur(mask, (0, 0), 1.0)[..., None]
 148:     return np.clip(img.astype(np.float32) * (1 - a) + rng.uniform(235, 255) * a, 0, 255).astype(np.uint8)
 149: 
 150: 
 151: def low_res(img, rng):
 152:     """Shrink to a 14-24 px sign and enlarge again: a far-away sign."""
 153:     h, w = img.shape[:2]
 154:     t = int(rng.integers(14, 25))
 155:     if min(h, w) <= t:
 156:         return img
 157:     f = t / min(h, w)
 158:     small = cv2.resize(img, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)
 159:     return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
 160: 
 161: 
 162: def training_defect(img, rng):
 163:     """The defect given to each training copy: half the time one of the 6 defects above,
 164:     otherwise a polygon occluder, thin bars, hard glare, low resolution, or low resolution
 165:     followed by glare / noise / uneven light."""
 166:     if rng.random() < 0.5:
 167:         return corrupt(img, rng)
 168:     k = int(rng.integers(5))
 169:     if k == 4:
 170:         return DEFECTS[("glare", "noise", "uneven_light")[int(rng.integers(3))]](low_res(img, rng), rng)
 171:     return (polygon_occluder, thin_bars, hard_glare, low_res)[k](img, rng)
FILE pipeline/images.py
   1: """
   2: images.py â€” reading an image and the basic operations both stages share.
   3: """
   4: 
   5: import cv2
   6: import numpy as np
   7: 
   8: from .config import CROP
   9: 
  10: 
  11: def decode_image(buf):
  12:     """Image file bytes -> 8-bit BGR array, or None if unreadable.
  13:     Used by training AND predict.py, so gray / transparent / 16-bit files are handled the same."""
  14:     img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
  15:     return None if img is None or img.size == 0 else img
  16: 
  17: 
  18: def to_bgr(img):
  19:     """Accept a gray, BGR or BGRA array and always return 3-channel BGR."""
  20:     if img.ndim == 2:
  21:         return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
  22:     if img.shape[2] == 4:
  23:         return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
  24:     return img
  25: 
  26: 
  27: def crop_border(img, frac=CROP):
  28:     """Remove `frac` of the height and width from every edge."""
  29:     h, w = img.shape[:2]
  30:     dy, dx = int(round(frac * h)), int(round(frac * w))
  31:     return img[dy:h - dy, dx:w - dx]
  32: 
  33: 
  34: def prepare_sign(img, size, crop=CROP, interpolation=cv2.INTER_AREA):
  35:     """Crop the border and resize to size x size: the sign then fills the frame."""
  36:     return cv2.resize(crop_border(to_bgr(img), crop), (size, size), interpolation=interpolation)
  37: 
  38: 
  39: def redness(bgr):
  40:     """How red each pixel is, 0..255: (R - max(G, B)) / (R + G + B), boosted x3.
  41: 
  42:     Dividing by the brightness R + G + B makes it insensitive to how bright the photo
  43:     is, so a red ring scores about the same in shade and in sun.
  44:     """
  45:     f = bgr.astype(np.float32)
  46:     b, g, r = f[..., 0], f[..., 1], f[..., 2]
  47:     v = (r - np.maximum(g, b)) / (b + g + r + 1.0) * 3.0
  48:     return (np.clip(v, 0.0, 1.0) * 255).astype(np.uint8)
FILE Techniques/SPLITS.md
   1: # The 5 splits (picked before any result)
   2: `random.Random(20261122).sample(<23 active split ids in all_splits.json order>, 5)` ->
   3: ali_08, locked_s2, new04_s0, new06_s0, new08_s0. Same grouped 5-fold assignment per split as the comparison (`fold_of_track`).

exec
"C:\\WINDOWS\\System32\\WindowsPowerShell\\v1.0\\powershell.exe" -Command '$files=@('"'train.py','comparison/run_abdallah.py'); foreach("'$f in $files){Write-Output "FILE $f"; $i=0; Get-Content -LiteralPath $f | ForEach-Object {$i++; '"'{0,4}: {1}' -f "'$i,$_}}' in G:\Study\CMP31\Image Processing\Project\-CMPG431--Image-Processing-Project\Abdallah
 succeeded in 117ms:
FILE train.py
   1: """Train with a fixed stratified track holdout and five-fold CV on training data.
   2: 
   3:     python train.py --data ../Training_Set
   4: 
   5: The default split reserves 20% of physical signs as test data. Five-fold grouped
   6: cross-validation uses only the remaining signs. The saved model is fitted only
   7: on that training partition; test images and their copies never enter training.
   8: """
   9: import argparse
  10: import csv
  11: import functools
  12: import io
  13: import json
  14: import os
  15: import pathlib
  16: import shutil
  17: import time
  18: 
  19: import joblib
  20: import numpy as np
  21: from sklearn.linear_model import LogisticRegression
  22: from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
  23: from sklearn.model_selection import StratifiedGroupKFold, train_test_split
  24: 
  25: from pipeline.classifier import TwoStageSignClassifier, make_svm, pair_score
  26: from pipeline.config import COMBINER_C, MULTI_CROPS, PAIR
  27: from pipeline.data import load_training_set
  28: from pipeline.features import digit_features, stage1_features
  29: from pipeline.training import build_augmented, extract
  30: 
  31: HERE = pathlib.Path(__file__).resolve().parent
  32: 
  33: 
  34: def training_rows(images, y, groups):
  35:     """Originals + augmented copies + multi-crop copies, as feature matrices.
  36:     Every copy keeps the label and the track (group) of its source image."""
  37:     src, extra, _ = build_augmented(images, y)
  38:     X1 = [extract(images, stage1_features), extract(extra, stage1_features)]
  39:     X2 = [extract(images, digit_features), extract(extra, digit_features)]
  40:     Y, G = [y, y[src]], [groups, groups[src]]
  41:     for c in MULTI_CROPS:
  42:         X1.append(extract(images, functools.partial(stage1_features, crop=c)))
  43:         X2.append(extract(images, functools.partial(digit_features, crop=c)))
  44:         Y.append(y); G.append(groups)
  45:     return np.vstack(X1), np.vstack(X2), np.concatenate(Y), np.concatenate(G)
  46: 
  47: 
  48: def fit_combiner(X1, X2, Y, G, y, groups):
  49:     """Fit the combiner on 5-fold track-grouped out-of-fold pair scores."""
  50:     orig = np.flatnonzero(np.isin(y, PAIR))
  51:     scores, is30 = [], []
  52:     for _, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(orig, y[orig], groups[orig]):
  53:         keep = ~np.isin(G, groups[orig[te]])
  54:         stage1 = make_svm().fit(X1[keep], Y[keep])
  55:         pair = keep & np.isin(Y, PAIR)
  56:         stage2 = make_svm().fit(X2[pair], Y[pair])
  57:         rows = orig[te]
  58:         scores.append(np.c_[pair_score(stage1, X1[rows]), stage2.decision_function(X2[rows])])
  59:         is30.append(y[rows] == PAIR[1])
  60:     return LogisticRegression(C=COMBINER_C).fit(np.vstack(scores), np.concatenate(is30).astype(int))
  61: 
  62: 
  63: def fit_model(X1, X2, Y, G, y, groups):
  64:     combiner = fit_combiner(X1, X2, Y, G, y, groups)
  65:     pair = np.isin(Y, PAIR)
  66:     return TwoStageSignClassifier(combiner).fit(X1, Y, X2[pair], Y[pair])
  67: 
  68: 
  69: def metrics(y, pred):
  70:     return {
  71:         "accuracy": float(accuracy_score(y, pred)),
  72:         "weighted_f1": float(f1_score(y, pred, average="weighted")),
  73:         "macro_f1": float(f1_score(y, pred, average="macro")),
  74:         "errors": int(np.count_nonzero(y != pred)),
  75:         "n_images": len(y),
  76:         "confusion_matrix": confusion_matrix(y, pred, labels=range(5)).tolist(),
  77:         "per_class": classification_report(y, pred, labels=range(5), output_dict=True, zero_division=0),
  78:     }
  79: 
  80: 
  81: def main():
  82:     ap = argparse.ArgumentParser(description=__doc__)
  83:     ap.add_argument("--data", required=True)
  84:     ap.add_argument("--out", type=pathlib.Path, default=HERE / "model.joblib")
  85:     ap.add_argument("--results", type=pathlib.Path, default=HERE / "research/results/train_holdout_cv.json")
  86:     ap.add_argument("--test-size", type=float, default=0.2)
  87:     ap.add_argument("--seed", type=int, default=42)
  88:     ap.add_argument("--dry-run", action="store_true", help="train and evaluate without writing files")
  89:     args = ap.parse_args()
  90:     if not 0 < args.test_size < 1:
  91:         ap.error("--test-size must be between 0 and 1")
  92: 
  93:     t0 = time.time()
  94:     images, y, groups, names = load_training_set(args.data)
  95: 
  96:     # Split physical signs, stratifying their labels. All frames and copies
  97:     # from a sign belong to the same partition. No test augmentation is made.
  98:     tracks, first = np.unique(groups, return_index=True)
  99:     train_tracks, test_tracks = train_test_split(
 100:         tracks, test_size=args.test_size, stratify=y[first], random_state=args.seed
 101:     )
 102:     tr = np.flatnonzero(np.isin(groups, train_tracks))
 103:     te = np.flatnonzero(np.isin(groups, test_tracks))
 104:     assert not set(groups[tr]) & set(groups[te])
 105:     train_images = [images[i] for i in tr]
 106:     train_y, train_groups = y[tr], groups[tr]
 107:     print(f"Split: {len(tr)} training images ({len(train_tracks)} signs), "
 108:           f"{len(te)} test images ({len(test_tracks)} signs); seed {args.seed}", flush=True)
 109: 
 110:     X1, X2, Y, G = training_rows(train_images, train_y, train_groups)
 111:     assert not set(G) & set(test_tracks)
 112:     print(f"Features ready: {len(Y)} training rows ({time.time()-t0:.0f}s)", flush=True)
 113: 
 114:     report = {
 115:         "status": "running",
 116:         "protocol": "Random stratified physical-sign holdout; 5-fold StratifiedGroupKFold on training only; 5-fold inner grouped combiner fitting",
 117:         "seed": args.seed,
 118:         "test_size_requested": args.test_size,
 119:         "data_path": str(pathlib.Path(args.data).resolve()),
 120:         "split": {
 121:             "training_images": len(tr), "test_images": len(te),
 122:             "training_tracks": sorted(train_tracks.tolist()), "test_tracks": sorted(test_tracks.tolist()),
 123:             "training_class_counts": {str(c): int(np.count_nonzero(train_y == c)) for c in range(5)},
 124:             "test_class_counts": {str(c): int(np.count_nonzero(y[te] == c)) for c in range(5)},
 125:         },
 126:         "training_rows": len(Y),
 127:         "folds": [],
 128:     }
 129: 
 130:     def save_results():
 131:         if not args.dry_run:
 132:             args.results.parent.mkdir(parents=True, exist_ok=True)
 133:             args.results.write_text(json.dumps(report, indent=2), encoding="utf-8")
 134: 
 135:     # All learned scaling, PCA, SVM and combiner fitting happens inside each
 136:     # fold. Precomputed augmentations are filtered by their source track.
 137:     pred = np.empty_like(train_y)
 138:     fold_id = np.empty(len(train_y), dtype=int)
 139:     cv = StratifiedGroupKFold(5, shuffle=True, random_state=args.seed)
 140:     for number, (ft, fv) in enumerate(cv.split(train_y, train_y, train_groups), 1):
 141:         started = time.time()
 142:         keep = np.isin(G, train_groups[ft])
 143:         assert not set(G[keep]) & set(train_groups[fv])
 144:         print(f"CV fold {number}/5: {len(ft)} train, {len(fv)} validation", flush=True)
 145:         clf = fit_model(X1[keep], X2[keep], Y[keep], G[keep], train_y[ft], train_groups[ft])
 146:         pred[fv] = clf.predict_features(X1[fv], X2[fv])
 147:         fold_id[fv] = number
 148:         fold = {
 149:             "fold": number, "training_images": len(ft), "validation_images": len(fv),
 150:             "validation_tracks": sorted(set(train_groups[fv].tolist())),
 151:             "seconds": time.time() - started, **metrics(train_y[fv], pred[fv]),
 152:         }
 153:         report["folds"].append(fold)
 154:         save_results()
 155:         print(f"Fold {number}: accuracy {fold['accuracy']:.6f}, weighted F1 "
 156:               f"{fold['weighted_f1']:.6f}, errors {fold['errors']} ({time.time()-t0:.0f}s)", flush=True)
 157:         del clf
 158: 
 159:     report["cross_validation"] = metrics(train_y, pred)
 160:     report["mean_fold_accuracy"] = float(np.mean([f["accuracy"] for f in report["folds"]]))
 161:     report["mean_fold_weighted_f1"] = float(np.mean([f["weighted_f1"] for f in report["folds"]]))
 162:     report["validation_predictions"] = [
 163:         {"file_name": names[i], "true": int(y[i]), "predicted": int(p), "fold": int(f)}
 164:         for i, p, f in zip(tr, pred, fold_id)
 165:     ]
 166:     save_results()
 167: 
 168:     print(f"Fitting final model on {len(tr)} training images; test remains excluded", flush=True)
 169:     model = fit_model(X1, X2, Y, G, train_y, train_groups)
 170:     report["training_fit"] = metrics(train_y, model.predict_features(X1[:len(tr)], X2[:len(tr)]))
 171:     test_pred = model.predict([images[i] for i in te])
 172:     report["test"] = metrics(y[te], test_pred)
 173:     report["test_predictions"] = [
 174:         {"file_name": names[i], "true": int(y[i]), "predicted": int(p)}
 175:         for i, p in zip(te, test_pred)
 176:     ]
 177: 
 178:     buf = io.BytesIO()
 179:     joblib.dump(model, buf, compress=("xz", 9))
 180:     report["model_bytes"] = buf.tell()
 181:     report["model_path"] = str(args.out.resolve())
 182:     if not args.dry_run:
 183:         args.out.parent.mkdir(parents=True, exist_ok=True)
 184:         backup = args.out.with_name(args.out.stem + "_before_holdout" + args.out.suffix)
 185:         if args.out.exists() and not backup.exists():
 186:             shutil.copy2(args.out, backup)
 187:         temporary = args.out.with_suffix(args.out.suffix + ".tmp")
 188:         temporary.write_bytes(buf.getvalue())
 189:         os.replace(temporary, args.out)
 190:         csv_path = args.results.with_suffix(".predictions.csv")
 191:         with csv_path.open("w", newline="", encoding="utf-8") as stream:
 192:             writer = csv.writer(stream)
 193:             writer.writerow(["file_name", "true_class", "predicted_class", "partition", "fold"])
 194:             for i, p, f in zip(tr, pred, fold_id):
 195:                 writer.writerow([names[i], int(y[i]), int(p), "validation", int(f)])
 196:             for i, p in zip(te, test_pred):
 197:                 writer.writerow([names[i], int(y[i]), int(p), "test", ""])
 198:         report["predictions_csv"] = str(csv_path.resolve())
 199: 
 200:     report["status"] = "complete"
 201:     report["elapsed_seconds"] = time.time() - t0
 202:     save_results()
 203:     for key in ("cross_validation", "test"):
 204:         value = report[key]
 205:         print(f"{key}: accuracy {value['accuracy']:.6f}, weighted F1 "
 206:               f"{value['weighted_f1']:.6f}, errors {value['errors']}/{value['n_images']}", flush=True)
 207:     print(f"Mean fold weighted F1: {report['mean_fold_weighted_f1']:.6f}", flush=True)
 208:     if not args.dry_run:
 209:         print(f"Saved model: {args.out}\nResults: {args.results}", flush=True)
 210: 
 211: 
 212: if __name__ == "__main__":
 213:     main()
FILE comparison/run_abdallah.py
   1: """
   2: run_abdallah.py - today's shipped pipeline (train.py recipe, unchanged) on the 23 active splits + the outside test.
   3: 
   4:     py -3.13 -m comparison.run_abdallah            (from Abdallah/; resumes if stopped)
   5: 
   6: - Features of all 6,960 photos and their training copies are made ONCE (train.training_rows:
   7:   originals + Speed 20 jitter + one damaged copy + 12%/18% crop copies). Every copy keeps its
   8:   source sign, so a fold or test model trains only on rows whose sign is in its training part.
   9:   (train.py makes the copies per run; here the same recipe is drawn once for all splits.)
  10: - Per split: 5 fold models (train.fit_model, including its inner combiner fit) -> every pool
  11:   photo predicted by the model that never saw its sign.
  12: - Per test id: one model on all non-test signs -> its test photos + all 4,500 outside photos.
  13: Writes comparison/results/abdallah_runs.json (layout in comparison/common.py).
  14: """
  15: import time
  16: 
  17: import numpy as np
  18: 
  19: import train as T
  20: from comparison import common as C
  21: from pipeline.data import load_training_set
  22: from pipeline.features import digit_features, stage1_features
  23: from pipeline.images import decode_image
  24: from pipeline.training import extract
  25: 
  26: OUT = C.RESULTS / "abdallah_runs.json"
  27: 
  28: 
  29: def fit_on(tracks, X1, X2, Y, G, y, groups):
  30:     rows = np.isin(G, list(tracks))
  31:     orig = np.isin(groups, list(tracks))
  32:     return T.fit_model(X1[rows], X2[rows], Y[rows], G[rows], y[orig], groups[orig])
  33: 
  34: 
  35: def main():
  36:     t0 = time.time()
  37:     C.RESULTS.mkdir(parents=True, exist_ok=True)
  38:     splits = C.active_splits()
  39:     images, y, groups, names = load_training_set(C.TRAIN_DIR)
  40:     assert len(y) == 6960
  41:     X1, X2, Y, G = T.training_rows(images, y, groups)
  42:     del images
  43:     n = len(y)
  44:     assert (G[:n] == groups).all()                        # first rows = the originals, in load order
  45:     print(f"training rows {len(Y)} ({time.time() - t0:.0f}s)", flush=True)
  46:     out_feats = {}
  47:     for kind in ("clean", "damaged"):
  48:         files, oy, onames = C.outside_files(kind)
  49:         ims = [decode_image(p.read_bytes()) for p in files]
  50:         out_feats[kind] = (extract(ims, stage1_features), extract(ims, digit_features), oy, onames)
  51:     print(f"outside features ready ({time.time() - t0:.0f}s)", flush=True)
  52: 
  53:     rep = C.load_results(OUT) or {
  54:         "pipeline": "Abdallah", "about": __doc__.strip().splitlines()[0],
  55:         "photos": {"names": names, "labels": y.tolist(), "tracks": groups.tolist()},
  56:         "outside": {k: {"names": v[3], "labels": v[2].tolist()} for k, v in out_feats.items()},
  57:         "splits": {}, "tests": {}}
  58:     assert rep["photos"]["names"] == names
  59: 
  60:     fits_total = sum(5 * len(sh) + 1 for _, sh in C.order(splits))
  61:     fits_done = sum(5 for s in rep["splits"]) + len(rep["tests"])
  62:     started = time.time()
  63:     fits_now = 0
  64:     for test_id, shuffles in C.order(splits):
  65:         test = set(shuffles[0]["test_tracks"])
  66:         pool = sorted(set(groups) - test)
  67:         if test_id not in rep["tests"]:
  68:             ts = time.time()
  69:             clf = fit_on(pool, X1, X2, Y, G, y, groups)
  70:             te = np.isin(groups, list(test))
  71:             tp = np.full(n, -1)
  72:             tp[te] = clf.predict_features(X1[:n][te], X2[:n][te])
  73:             r = {"test_pred": tp.tolist(), "seconds": 0}
  74:             for kind, (o1, o2, oy, _) in out_feats.items():
  75:                 r[f"outside_{kind}"] = clf.predict_features(o1, o2).tolist()
  76:             r["seconds"] = time.time() - ts
  77:             rep["tests"][test_id] = r
  78:             C.save_results(OUT, rep)
  79:             del clf
  80:             fits_now += 1
  81:             acc = np.mean(tp[te] == y[te])
  82:             oc = np.mean(np.array(r["outside_clean"]) == out_feats["clean"][2])
  83:             od = np.mean(np.array(r["outside_damaged"]) == out_feats["damaged"][2])
  84:             print(f"[{test_id}] test {acc:.4f} ({int(np.sum(tp[te] != y[te]))} wrong), outside clean {oc:.4f}, "
  85:                   f"damaged {od:.4f} ({r['seconds']:.0f}s)", flush=True)
  86:         for s in shuffles:
  87:             if s["id"] in rep["splits"]:
  88:                 continue
  89:             ts = time.time()
  90:             fold_of = s["fold_of_track"]
  91:             fop = np.array([fold_of.get(g, 0) for g in groups])
  92:             pred = np.full(n, -1)
  93:             for k in range(1, 6):
  94:                 val = fop == k
  95:                 tr = [t for t, f in fold_of.items() if f != k]
  96:                 clf = fit_on(tr, X1, X2, Y, G, y, groups)
  97:                 pred[val] = clf.predict_features(X1[:n][val], X2[:n][val])
  98:                 del clf
  99:                 fits_now += 1
 100:             rep["splits"][s["id"]] = {"fold_pred": pred.tolist(), "fold_of_photo": fop.tolist(),
 101:                                       "seconds": time.time() - ts}
 102:             C.save_results(OUT, rep)
 103:             pool_m = fop > 0
 104:             done = fits_done + fits_now
 105:             eta = (time.time() - started) / fits_now * (fits_total - done) / 60
 106:             print(f"[{s['id']}] folds {np.mean(pred[pool_m] == y[pool_m]):.4f} "
 107:                   f"({int(np.sum(pred[pool_m] != y[pool_m]))} wrong of {int(pool_m.sum())}) "
 108:                   f"({time.time() - ts:.0f}s) | {done}/{fits_total} fits, ~{eta:.0f} min left", flush=True)
 109:     rep["elapsed_seconds_last_run"] = time.time() - t0
 110:     C.save_results(OUT, rep)
 111:     print(f"done in {time.time() - t0:.0f}s -> {OUT}")
 112: 
 113: 
 114: if __name__ == "__main__":
 115:     main()

exec
"C:\\WINDOWS\\System32\\WindowsPowerShell\\v1.0\\powershell.exe" -Command '$files=@('"'pipeline/features.py','pipeline/classifier.py','pipeline/config.py'); foreach("'$f in $files){Write-Output "FILE $f"; $i=0; Get-Content -LiteralPath $f | ForEach-Object {$i++; '"'{0,4}: {1}' -f "'$i,$_}}' in G:\Study\CMP31\Image Processing\Project\-CMPG431--Image-Processing-Project\Abdallah
 succeeded in 118ms:
FILE pipeline/features.py
   1: """
   2: features.py â€” turn one sign image into the numbers the classifiers see.
   3: 
   4: Stage 1, all 5 classes: 4,544 numbers from the 48 x 48 sign
   5:     1. signed HOG of the histogram-equalised gray image      1,800
   6:     2. signed HOG of the redness map                         1,800
   7:     3. LBP texture of the equalised gray image                  944
   8: Stage 2, Speed 20 vs Speed 30 only: 4,260 numbers from the 64 x 64 sign
   9:     4. HOG of the LEFT digit (the "2" or the "3")              432
  10:     5. 24 x 14 thumbnail of the digit band                      336
  11:     6. fine HOG of the sign centre                            2,916
  12:     7. 24 x 24 thumbnail of the sign centre                     576
  13: 
  14: HOG = histogram of edge directions in small cells. "Signed" = 18 directions over
  15: 0-360 degrees, so a dark-to-light edge differs from a light-to-dark one.
  16: LBP = for each pixel, which of 8 neighbours is brighter, counted per cell.
  17: Everything is deterministic, so running twice gives the same predictions.
  18: """
  19: 
  20: import cv2
  21: import numpy as np
  22: 
  23: from .config import CROP, DIGIT_SIZE, SIGN_SIZE
  24: from .images import prepare_sign, redness
  25: 
  26: 
  27: def _hog(window, cell, bins, signed=False):
  28:     """HOG with blocks of 2 x 2 cells moving one cell at a time (OpenCV's argument order)."""
  29:     return cv2.HOGDescriptor(window, (2 * cell, 2 * cell), (cell, cell), (cell, cell), bins,
  30:                              1, -1.0, 0, 0.2, False, 64, signed)
  31: 
  32: 
  33: _HOG_SIGN = _hog((SIGN_SIZE, SIGN_SIZE), cell=8, bins=18, signed=True)    # 1,800 numbers
  34: _HOG_DIGIT = _hog((32, 40), cell=8, bins=9)                              #   432
  35: _HOG_CENTRE = _hog((40, 40), cell=4, bins=9)                             # 2,916
  36: 
  37: 
  38: # ----------------------------------------------------------------------------- LBP texture
  39: def _uniform_lut():
  40:     """Map each 8-bit LBP code to one of the 58 "uniform" patterns (at most 2 bit flips
  41:     around the circle: edges, corners, line ends) or to bin 58 for everything else."""
  42:     lut = np.full(256, 58, np.uint8)
  43:     k = 0
  44:     for v in range(256):
  45:         bits = [(v >> i) & 1 for i in range(8)]
  46:         if sum(bits[i] != bits[(i + 1) % 8] for i in range(8)) <= 2:
  47:             lut[v] = k
  48:             k += 1
  49:     return lut
  50: 
  51: 
  52: UNIFORM_LUT = _uniform_lut()
  53: 
  54: 
  55: def lbp_histograms(gray, radius=2, grid=4):
  56:     """Compare each pixel with its 8 neighbours on a square `radius` px out (diagonals are
  57:     radius * 1.41 px away; no interpolation, unlike circular LBP). 1 = neighbour as bright or
  58:     brighter. Count the 59 pattern types in each cell of a grid x grid layout -> 59 * grid^2."""
  59:     r = radius
  60:     g = gray.astype(np.int16)
  61:     centre = g[r:-r, r:-r]
  62:     H, W = g.shape
  63:     neighbours = [(-r, -r), (-r, 0), (-r, r), (0, r), (r, r), (r, 0), (r, -r), (0, -r)]
  64:     code = np.zeros_like(centre, dtype=np.uint8)
  65:     for i, (dy, dx) in enumerate(neighbours):
  66:         code |= (g[r + dy:H - r + dy, r + dx:W - r + dx] >= centre).astype(np.uint8) << i
  67:     patterns = UNIFORM_LUT[code]
  68:     h, w = patterns.shape
  69:     hists = []
  70:     for gy in range(grid):
  71:         for gx in range(grid):
  72:             cell = patterns[gy * h // grid:(gy + 1) * h // grid, gx * w // grid:(gx + 1) * w // grid]
  73:             hist = np.bincount(cell.ravel(), minlength=59).astype(np.float32)
  74:             hists.append(hist / max(hist.sum(), 1))
  75:     e = np.concatenate(hists)
  76:     return e / (np.linalg.norm(e) + 1e-6) * np.sqrt(len(e))     # same overall scale as a HOG block
  77: 
  78: 
  79: # ----------------------------------------------------------------------------- stage 1
  80: def stage1_features(img, crop=CROP):
  81:     """Shape, colour and texture of the whole sign -> 4,544 numbers."""
  82:     sign = prepare_sign(img, SIGN_SIZE, crop, cv2.INTER_AREA)
  83:     gray = cv2.equalizeHist(cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY))    # stretch dark / washed-out photos
  84:     return np.concatenate([_HOG_SIGN.compute(gray).ravel(),
  85:                            _HOG_SIGN.compute(redness(sign)).ravel(),
  86:                            lbp_histograms(gray)]).astype(np.float32)
  87: 
  88: 
  89: # ----------------------------------------------------------------------------- stage 2
  90: def _unit(a):
  91:     """Stretch to the range 0..1 (min -> 0, max -> 1)."""
  92:     return cv2.normalize(a.astype(np.float32), None, 0, 1, cv2.NORM_MINMAX)
  93: 
  94: 
  95: def _u8(a01):
  96:     return (a01 * 255).astype(np.uint8)
  97: 
  98: 
  99: def digit_features(img, crop=CROP):
 100:     """The digits and the centre symbol, zoomed in -> 4,260 numbers.
 101: 
 102:     Speed 20 and Speed 30 differ only in the left digit, so it gets its own HOG.
 103:     """
 104:     S = DIGIT_SIZE
 105:     sign = prepare_sign(img, S, crop, cv2.INTER_CUBIC)                 # cubic: most signs are enlarged
 106:     gray = cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY)
 107: 
 108:     band = _unit(cv2.equalizeHist(gray[int(.2 * S):int(.8 * S), int(.08 * S):int(.92 * S)]))  # digit band
 109:     left = band[:, :band.shape[1] // 2 + 2]                            # left digit, +2 px margin
 110:     left_hog = _HOG_DIGIT.compute(_u8(cv2.resize(left, (32, 40)))).ravel()
 111:     band_thumb = cv2.resize(band, (24, 14), interpolation=cv2.INTER_AREA).ravel()
 112: 
 113:     centre = _unit(gray[int(.2 * S):int(.8 * S), int(.2 * S):int(.8 * S)])   # digits or truck/car
 114:     centre_hog = _HOG_CENTRE.compute(_u8(cv2.resize(centre, (40, 40)))).ravel()
 115:     centre_thumb = cv2.resize(centre, (24, 24), interpolation=cv2.INTER_AREA).ravel()
 116: 
 117:     return np.concatenate([left_hog, band_thumb, centre_hog, centre_thumb]).astype(np.float32)
FILE pipeline/classifier.py
   1: """
   2: classifier.py â€” the two-stage classifier that is saved inside model.joblib.
   3: 
   4: Stage 1: stage-1 features -> scaler -> PCA 192 -> RBF SVM, all 5 classes.
   5: Stage 2: every image stage 1 calls Speed 20 or Speed 30 is re-decided. Two opinions are
   6:          weighed by a small logistic model (the "combiner"):
   7:            - stage 1's own Speed 20 vs 30 score (the part of its SVM that separates those two)
   8:            - the score of a specialist SVM trained on those two classes, on digit features
   9:          train.py fits the combiner on out-of-fold scores, so it learns how far to trust each.
  10: """
  11: 
  12: import numpy as np
  13: from sklearn.decomposition import PCA
  14: from sklearn.pipeline import make_pipeline
  15: from sklearn.preprocessing import StandardScaler
  16: from sklearn.svm import SVC
  17: 
  18: from .config import PAIR, PCA_DIMS, SVM_C
  19: from .features import digit_features, stage1_features
  20: 
  21: 
  22: def make_svm(C=SVM_C, pca=PCA_DIMS):
  23:     """scaler -> PCA -> RBF SVM. "balanced" weights stop the rare Speed 20 class being ignored.
  24:     The randomized PCA solver is fixed on purpose: the automatic choice crashed under threads."""
  25:     return make_pipeline(StandardScaler(),
  26:                          PCA(n_components=pca, svd_solver="randomized", random_state=0),
  27:                          SVC(C=C, gamma="scale", class_weight="balanced"))
  28: 
  29: 
  30: def pair_score(stage1, X1):
  31:     """Stage 1's own Speed 20 vs 30 score. A 5-class SVM is 10 two-class SVMs (one per pair of
  32:     classes); this is the one trained on classes 0 and 1 only. Positive leans Speed 20."""
  33:     svc = stage1[-1]
  34:     old = svc.decision_function_shape
  35:     svc.decision_function_shape = "ovo"                      # one column per pair; (0, 1) comes first
  36:     try:
  37:         return stage1.decision_function(X1)[:, 0]
  38:     finally:
  39:         svc.decision_function_shape = old
  40: 
  41: 
  42: class TwoStageSignClassifier:
  43:     def __init__(self, combiner):
  44:         self.combiner = combiner          # logistic model: [stage-1 score, specialist score] -> 1 = Speed 30
  45: 
  46:     def fit(self, X1, y, X2, y2):
  47:         """X1, y: stage-1 features of all training rows.
  48:         X2, y2: digit features of the Speed 20 / Speed 30 rows only."""
  49:         self.stage1 = make_svm().fit(X1, y)
  50:         self.stage2 = make_svm().fit(X2, y2)
  51:         return self
  52: 
  53:     def pair_scores(self, X1, X2):
  54:         return np.c_[pair_score(self.stage1, X1), self.stage2.decision_function(X2)]
  55: 
  56:     def predict_features(self, X1, X2):
  57:         pred = self.stage1.predict(X1).astype(int)
  58:         routed = np.isin(pred, PAIR)                     # stage 1 said 20 or 30
  59:         if routed.any():
  60:             is30 = self.combiner.predict(self.pair_scores(X1[routed], X2[routed]))
  61:             pred[routed] = np.where(is30 == 1, PAIR[1], PAIR[0])
  62:         return pred
  63: 
  64:     def predict(self, images):
  65:         """Raw BGR images in, labels 0-4 out."""
  66:         X1 = np.stack([stage1_features(im) for im in images])
  67:         X2 = np.stack([digit_features(im) for im in images])
  68:         return self.predict_features(X1, X2)
FILE pipeline/config.py
   1: """
   2: config.py â€” every setting of the final pipeline, in one place.
   3: 
   4: Each value was chosen by experiment; the evidence is in Docs/agents.md (sections 3 and 7).
   5: """
   6: 
   7: CLASS_NAMES = {
   8:     0: "Speed limit 20",
   9:     1: "Speed limit 30",
  10:     2: "No heavy trucks",
  11:     3: "Priority at intersection",
  12:     4: "Go straight",
  13: }
  14: 
  15: # ---------------------------------------------------------------- preprocessing
  16: CROP = 0.15          # fraction cut from EACH edge: GTSRB keeps ~10% background around the sign
  17: SIGN_SIZE = 48       # stage 1 looks at the whole sign at 48 x 48 pixels
  18: DIGIT_SIZE = 64      # stage 2 zooms the sign to 64 x 64 to read the digits
  19: 
  20: # ---------------------------------------------------------------- classifier
  21: SVM_C = 10.0         # RBF SVM regularisation, both stages
  22: PCA_DIMS = 192       # numbers kept by PCA before each SVM
  23: PAIR = (0, 1)        # stage 2 re-decides every image stage 1 calls Speed 20 or Speed 30
  24: FALLBACK_LABEL = 1   # label for an unreadable image: Speed 30, the most common class
  25: COMBINER_C = 1.0     # regularisation of the logistic model weighing stage 1 vs the specialist
  26: 
  27: # ---------------------------------------------------------------- training data
  28: K_RARE = 10                  # extra jittered copies of each Speed 20 image (only 7 real signs)
  29: K_DEFECT = 1                 # copies of every image with one synthetic defect (glare, blur, ...)
  30: MULTI_CROPS = (0.12, 0.18)   # every image again with a smaller and a larger border crop

exec
"C:\\WINDOWS\\System32\\WindowsPowerShell\\v1.0\\powershell.exe" -Command '$i=0; Get-Content exploration/opinions.py | ForEach-Object {$i++; '"'{0,4}: {1}' -f "'$i,$_}; Get-Content Techniques/run_all.sh; rg -n --hidden --no-ignore '"'full|outside_pair|GammaSVC|crop' Techniques/codex -g '*.py' -g '*.md'" in G:\Study\CMP31\Image Processing\Project\-CMPG431--Image-Processing-Project\Abdallah
 succeeded in 189ms:
   1: """
   2: opinions.py - "opinions" for the Speed 20 vs Speed 30 decision, screened by pair_screen.py.
   3: 
   4: An opinion = a feature function + a model that gives one score per photo, POSITIVE = Speed 30.
   5: Today's referee uses two opinions: stage 1's own 20-vs-30 score ('s1pair') and the digit
   6: specialist ('digit'), weighed by a logistic combiner. Any set of opinions can be combined.
   7: 
   8: Each entry of OPINIONS is a dict:
   9:     feature(img, crop=0.15) -> 1-D vector  (None for 'meta' opinions computed per photo)
  10:     fit(X, rows, labels, ctx) -> model     (ctx: per-row 'src', 'kind', 'group', 'y' arrays;
  11:                                             labels = ctx['y'][rows])
  12:     score(model, X, rows) -> scores
  13:     labels: which classes' training copies it needs (PAIR for all pair opinions)
  14: """
  15: import cv2
  16: import numpy as np
  17: from sklearn.linear_model import LogisticRegression
  18: from sklearn.neighbors import KNeighborsClassifier
  19: 
  20: from exploration.common import LeanPCA, LeanSVM, PAIR
  21: from pipeline import features as F
  22: from pipeline.images import prepare_sign
  23: from research import exp_digit_anchor as ANC
  24: from research import methods as M
  25: 
  26: OPINIONS = {}
  27: 
  28: 
  29: def opinion(name, feature, fit=None, score=None, labels=PAIR, about=""):
  30:     OPINIONS[name] = dict(name=name, feature=feature, labels=labels, about=about,
  31:                           fit=fit or svm_fit(192), score=score or svm_score)
  32: 
  33: 
  34: def svm_fit(k=192, C=10.0, **kw):
  35:     def fit(X, rows, labels, ctx):
  36:         return LeanSVM(k=k, C=C, **kw).fit(X, rows, labels)
  37:     return fit
  38: 
  39: 
  40: def svm_score(model, X, rows):
  41:     return model.decision_function(X, rows)
  42: 
  43: 
  44: # ----------------------------------------------------------------------------- today's two opinions
  45: def s1_feat(img, crop=0.15):
  46:     return F.stage1_features(img, crop)
  47: 
  48: 
  49: def digit_feat(img, crop=0.15):
  50:     return F.digit_features(img, crop)
  51: 
  52: 
  53: opinion("s1pair", s1_feat, about="binary SVM on stage-1 features of 20/30 rows (proxy of stage 1's own pair score)")
  54: opinion("digit", digit_feat, about="today's digit specialist")
  55: 
  56: 
  57: # ----------------------------------------------------------------------------- earlier research leads
  58: def anchor_feat(img, crop=0.15):
  59:     """The zero-aligned left digit (research/exp_digit_anchor.py) WITHOUT the base digit block."""
  60:     aligned = ANC.left_ink(img, crop)
  61:     hog = ANC.ANCHOR_HOG.compute(np.uint8(aligned * 255)).ravel()
  62:     thumb = cv2.resize(aligned, (12, 16), interpolation=cv2.INTER_AREA)
  63:     rows_ = thumb.reshape(16, 3, 4).mean(axis=2)
  64:     cols_ = thumb.reshape(4, 4, 12).mean(axis=1)
  65:     return np.concatenate([hog, thumb.ravel(), rows_.ravel(), cols_.ravel()]).astype(np.float32)
  66: 
  67: 
  68: opinion("anchor", anchor_feat, fit=svm_fit(128), about="zero-aligned left digit (earlier session's lead)")
  69: 
  70: 
  71: def ink_thumb(img, crop=0.15):
  72:     return cv2.resize(ANC.left_ink(img, crop), (12, 16), interpolation=cv2.INTER_AREA).ravel().astype(np.float32)
  73: 
  74: 
  75: class _Templates:
  76:     """Occlusion-tolerant template match of the aligned left digit (research/exp_digit_templates)."""
  77: 
  78:     def __init__(self, X, rows, labels, ctx):
  79:         from research.exp_digit_templates import TemplateMatcher
  80:         o = rows[ctx["kind"][rows] == "orig"]
  81:         self.m = TemplateMatcher(np.asarray(X[o], np.float32), labels[np.isin(rows, o)], ctx["group"][o])
  82: 
  83: 
  84: opinion("templates", ink_thumb,
  85:         fit=lambda X, rows, labels, ctx: _Templates(X, rows, labels, ctx),
  86:         score=lambda m, X, rows: m.m.decision_function(np.asarray(X[rows], np.float32)),
  87:         about="occlusion-tolerant templates of the aligned left digit (earlier session)")
  88: 
  89: _HOG48S = F._hog((48, 48), cell=8, bins=18, signed=True)
  90: 
  91: 
  92: def blackhat_feat(img, crop=0.15):
  93:     sign = prepare_sign(img, 48, crop, cv2.INTER_AREA)
  94:     gray = cv2.equalizeHist(cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY))
  95:     return _HOG48S.compute(M.blackhat(gray)).ravel()
  96: 
  97: 
  98: opinion("blackhat", blackhat_feat, about="signed HOG of the black-hat (thin dark strokes) of the whole sign (round-3 Q5)")
  99: 
 100: 
 101: # ----------------------------------------------------------------------------- new opinions
 102: def _lin_fit(k=192, C=0.05):
 103:     def fit(X, rows, labels, ctx):
 104:         p = LeanPCA(k).fit(X, rows)
 105:         Z = p.transform(X, rows)
 106:         sd = Z.std(0) + 1e-6
 107:         lr = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(Z / sd, labels)
 108:         return (p, sd, lr)
 109:     return fit
 110: 
 111: 
 112: def _lin_score(m, X, rows):
 113:     p, sd, lr = m
 114:     return lr.decision_function(p.transform(X, rows) / sd)
 115: 
 116: 
 117: opinion("digit_lr", digit_feat, fit=_lin_fit(), score=_lin_score, about="linear (logistic) digit specialist")
 118: opinion("anchor_lr", anchor_feat, fit=_lin_fit(128), score=_lin_score, about="linear model on the aligned digit")
 119: 
 120: 
 121: def _knn_fit(k=64, n=15):
 122:     def fit(X, rows, labels, ctx):
 123:         o = rows[ctx["kind"][rows] != "extra"]                  # originals + crops, no defect copies
 124:         p = LeanPCA(k).fit(X, rows)
 125:         Z = p.transform(X, o)
 126:         sd = Z.std(0) + 1e-6
 127:         knn = KNeighborsClassifier(n_neighbors=n, weights="distance").fit(Z / sd, ctx["y"][o])
 128:         return (p, sd, knn)
 129:     return fit
 130: 
 131: 
 132: def _knn_score(m, X, rows):
 133:     p, sd, knn = m
 134:     pr = knn.predict_proba(p.transform(X, rows) / sd)[:, 1]
 135:     return np.log((pr + .02) / (1.02 - pr))
 136: 
 137: 
 138: opinion("anchor_knn", anchor_feat, fit=_knn_fit(), score=_knn_score, about="15-NN vote on the aligned digit (PCA 64)")
 139: 
 140: 
 141: # Robust part voting: the left-digit window is cut into patches; each patch gets its own linear
 142: # model; the photo's score is the MEDIAN of the patch scores, so a few occluded patches cannot
 143: # overturn the others.
 144: _PATCH_HOG = F._hog((16, 16), cell=8, bins=9)
 145: 
 146: 
 147: def patch_feat(img, crop=0.15):
 148:     a = np.uint8(ANC.left_ink(img, crop) * 255)                 # 24 x 32 aligned left digit
 149:     pads = cv2.copyMakeBorder(a, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=0)   # 32 x 40
 150:     out = []
 151:     for yy in range(0, 40 - 16 + 1, 8):
 152:         for xx in range(0, 32 - 16 + 1, 8):
 153:             out.append(_PATCH_HOG.compute(pads[yy:yy + 16, xx:xx + 16]).ravel())
 154:     return np.concatenate(out).astype(np.float32)              # 4 x 3 patches x 36 = 432
 155: 
 156: 
 157: class _PatchVote:
 158:     def __init__(self, X, rows, labels, ctx, n_patch=12, d=36):
 159:         A = np.asarray(X[rows], np.float32).reshape(len(rows), n_patch, d)
 160:         self.models = []
 161:         for j in range(n_patch):
 162:             Z = A[:, j]
 163:             mu, sd = Z.mean(0), Z.std(0) + 1e-6
 164:             lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000).fit((Z - mu) / sd, labels)
 165:             self.models.append((mu, sd, lr))
 166:         self.n, self.d = n_patch, d
 167: 
 168:     def score(self, X, rows):
 169:         A = np.asarray(X[rows], np.float32).reshape(len(rows), self.n, self.d)
 170:         s = np.stack([lr.decision_function((A[:, j] - mu) / sd) for j, (mu, sd, lr) in enumerate(self.models)], 1)
 171:         return np.median(s, axis=1)
 172: 
 173: 
 174: opinion("patchvote", patch_feat, fit=lambda X, rows, labels, ctx: _PatchVote(X, rows, labels, ctx),
 175:         score=lambda m, X, rows: m.score(X, rows),
 176:         about="median of 12 per-patch linear votes on the aligned digit (occlusion-robust)")
 177: 
 178: 
 179: # Digit specialist at a larger zoom (80 px; round-1 sweep: zoom 80 helped a little alone).
 180: def digit80_feat(img, crop=0.15):
 181:     S = 80
 182:     sign = prepare_sign(img, S, crop, cv2.INTER_CUBIC)
 183:     gray = cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY)
 184:     band = F._unit(cv2.equalizeHist(gray[int(.2 * S):int(.8 * S), int(.08 * S):int(.92 * S)]))
 185:     left = band[:, :band.shape[1] // 2 + 2]
 186:     left_hog = F._HOG_DIGIT.compute(F._u8(cv2.resize(left, (32, 40)))).ravel()
 187:     centre = F._unit(gray[int(.2 * S):int(.8 * S), int(.2 * S):int(.8 * S)])
 188:     centre_hog = F._HOG_CENTRE.compute(F._u8(cv2.resize(centre, (40, 40)))).ravel()
 189:     return np.concatenate([left_hog, centre_hog]).astype(np.float32)
 190: 
 191: 
 192: opinion("digit80", digit80_feat, about="digit + centre HOG at 80 px zoom")
 193: 
 194: 
 195: # Meta opinion: how big the photo is (small photos fail ~10x as often). Lets the combiner learn
 196: # to trust each opinion differently on tiny photos (used with interactions in pair_screen).
 197: def size_of(img):
 198:     return float(np.log(min(img.shape[:2])))
 199: 
 200: 
 201: OPINIONS["logsize"] = dict(name="logsize", feature=None, meta=size_of, labels=PAIR,
 202:                            about="log of the photo's smaller side (combiner input only)")
 203: 
 204: 
 205: # ----------------------------------------------------------------------------- batch 2
 206: def _windows(img, crop=0.15):
 207:     """Black-hat ink of the sign (64 px), the zero found by the anchor's template match, and two
 208:     aligned 24 x 32 windows: the left digit and the zero itself (same scale)."""
 209:     sign = prepare_sign(img, 64, crop, cv2.INTER_CUBIC)
 210:     gray = cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY)
 211:     ink = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, ANC.CLOSING_KERNEL).astype(np.float32)
 212:     right = ink[12:54, 30:58]
 213:     best = (.28, 42.0, 33.0, 1.0)
 214:     for template in ANC.ZERO_TEMPLATES:
 215:         h, w = template.shape
 216:         sc = cv2.matchTemplate(right, template, cv2.TM_CCOEFF_NORMED)
 217:         yy, xx = np.indices(sc.shape)
 218:         cx, cy = xx + 30 + w // 2, yy + 12 + h // 2
 219:         sc -= .002 * ((cx - 42) ** 2 + (cy - 33) ** 2)
 220:         _, s, _, (x, y) = cv2.minMaxLoc(sc)
 221:         if s > best[0]:
 222:             best = (s, float(cx[y, x]), float(cy[y, x]), h / 27.0)
 223:     match, cx, cy, scale = best
 224: 
 225:     def window(centre_x):
 226:         M = np.float32([[scale, 0, centre_x - 11.5 * scale], [0, scale, cy - 15.5 * scale]])
 227:         return cv2.warpAffine(ink, M, (24, 32), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
 228: 
 229:     left, zero = window(cx - 17 * scale), window(cx)
 230:     norm = max(4.0, np.percentile(zero, 95))            # the zero's own ink strength sets the scale
 231:     return np.clip(left / norm, 0, 1.5), np.clip(zero / norm, 0, 1.5), match
 232: 
 233: 
 234: _HOG_W = F._hog((24, 32), cell=4, bins=9)
 235: 
 236: 
 237: def selfref_feat(img, crop=0.15):
 238:     """The left digit judged against the sign's OWN zero: both share the photo's blur, lighting
 239:     and resolution. HOG of the left digit (scaled by the zero's ink), HOG of the difference
 240:     left - zero, thumbnails, correlations of the left digit with the zero (whole / right half)."""
 241:     left, zero, match = _windows(img, crop)
 242:     u8 = lambda a: np.uint8(np.clip(a, 0, 1) * 255)
 243:     diff = np.clip(0.5 + 0.5 * (left - zero), 0, 1)
 244: 
 245:     def ncc(a, b):
 246:         a, b = a - a.mean(), b - b.mean()
 247:         return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))
 248: 
 249:     th = lambda a: cv2.resize(a, (12, 16), interpolation=cv2.INTER_AREA).ravel()
 250:     scal = [ncc(left, zero), ncc(left[:, 12:], zero[:, 12:]), ncc(left[:, :12], zero[:, :12]),
 251:             ncc(left[16:], zero[16:]), ncc(left[:16], zero[:16]), match, left.mean(), zero.mean()]
 252:     return np.concatenate([_HOG_W.compute(u8(left)).ravel(), _HOG_W.compute(u8(diff)).ravel(),
 253:                            th(left), th(diff), np.array(scal) * 4]).astype(np.float32)
 254: 
 255: 
 256: opinion("selfref", selfref_feat, fit=svm_fit(128),
 257:         about="left digit compared with the sign's own zero (shared blur / light / size)")
 258: 
 259: 
 260: def struct_feat(img, crop=0.15):
 261:     """Classic OCR 'zoning + crossings' of the aligned left digit: ink per row and per column,
 262:     3 x 4 zone means, how many ink strokes a line crosses at 6 heights and 4 widths, centroid and
 263:     spread. Coarse on purpose: survives blur and low resolution."""
 264:     left, _, _ = _windows(img, crop)
 265:     a = np.clip(left, 0, 1)
 266:     b = (a > 0.45).astype(np.int8)
 267:     rows_ = a.mean(1)
 268:     cols_ = a.mean(0)
 269:     zones = a.reshape(4, 8, 3, 8).mean((1, 3)).ravel()
 270:     cross_r = [np.count_nonzero(np.diff(b[r]) == 1) for r in (4, 9, 14, 18, 23, 28)]
 271:     cross_c = [np.count_nonzero(np.diff(b[:, c]) == 1) for c in (4, 9, 14, 19)]
 272:     yy, xx = np.mgrid[0:32, 0:24]
 273:     s = a.sum() + 1e-6
 274:     cy, cx = (a * yy).sum() / s, (a * xx).sum() / s
 275:     sy, sx = np.sqrt((a * (yy - cy) ** 2).sum() / s), np.sqrt((a * (xx - cx) ** 2).sum() / s)
 276:     return np.concatenate([rows_, cols_, zones, cross_r, cross_c, [cy / 32, cx / 24, sy / 32, sx / 24, a.mean()]]).astype(np.float32)
 277: 
 278: 
 279: opinion("struct", struct_feat, fit=svm_fit(48), about="zoning + stroke crossings of the aligned left digit (OCR-style)")
 280: 
 281: 
 282: def lbpleft_feat(img, crop=0.15):
 283:     """LBP texture of the aligned left digit (radius 1, 2 x 2 grid)."""
 284:     left, _, _ = _windows(img, crop)
 285:     g = np.uint8(np.clip(left, 0, 1) * 255)
 286:     return F.lbp_histograms(g, radius=1, grid=2)
 287: 
 288: 
 289: opinion("lbpleft", lbpleft_feat, fit=svm_fit(96), about="LBP of the aligned left digit")
 290: 
 291: 
 292: # ----------------------------------------------------------------------------- batch 3
 293: class _Bag:
 294:     """Average of several specialist SVMs, each trained on a random 70% of the training SIGNS.
 295:     With only 5-6 Speed 20 signs per fold, one model leans on whichever signs it saw; the bag
 296:     averages that out."""
 297: 
 298:     def __init__(self, X, rows, labels, ctx, n=5, frac=0.7, k=192):
 299:         rng = np.random.default_rng(0)
 300:         g = ctx["group"][rows]
 301:         tracks = np.unique(g)
 302:         self.models = []
 303:         for _ in range(n):
 304:             # sample per class so every bag keeps both classes
 305:             keep = []
 306:             for c in (0, 1):
 307:                 tc = np.unique(g[labels == c])
 308:                 keep += list(rng.choice(tc, max(2, int(round(frac * len(tc)))), replace=False))
 309:             r = rows[np.isin(g, keep)]
 310:             self.models.append(LeanSVM(k=k).fit(X, r, ctx["y"][r]))
 311: 
 312:     def score(self, X, rows):
 313:         return np.mean([m.decision_function(X, rows) for m in self.models], axis=0)
 314: 
 315: 
 316: opinion("digit_bag", digit_feat, fit=lambda X, rows, labels, ctx: _Bag(X, rows, labels, ctx),
 317:         score=lambda m, X, rows: m.score(X, rows), about="bag of 5 digit specialists, each on 70% of the signs")
 318: 
 319: 
 320: def _dsift():
 321:     return cv2.SIFT_create()
 322: 
 323: 
 324: _SIFT = None
 325: 
 326: 
 327: def dsift_left_feat(img, crop=0.15):
 328:     """Dense SIFT on the aligned left digit (upsampled x2 to 48 x 64): 2 x 3 grid of 16-px patches."""
 329:     global _SIFT
 330:     if _SIFT is None:
 331:         _SIFT = _dsift()
 332:     left, _, _ = _windows(img, crop)
 333:     g = cv2.resize(np.uint8(np.clip(left, 0, 1) * 255), (48, 64), interpolation=cv2.INTER_LINEAR)
 334:     kps = [cv2.KeyPoint(float(x), float(y), 16) for y in (12, 32, 52) for x in (14, 34)]
 335:     _, d = _SIFT.compute(g, kps)
 336:     d = np.zeros((6, 128), np.float32) if d is None or len(d) != 6 else d
 337:     d = np.sqrt(d / (d.sum(1, keepdims=True) + 1e-6))      # RootSIFT
 338:     return d.ravel().astype(np.float32)
 339: 
 340: 
 341: opinion("dsift_left", dsift_left_feat, fit=svm_fit(128), about="dense RootSIFT of the aligned left digit")
 342: 
 343: 
 344: def _gabor_bank():
 345:     ks = []
 346:     for lam in (6.0, 10.0):
 347:         for th in np.arange(4) * np.pi / 4:
 348:             k = cv2.getGaborKernel((11, 11), 0.5 * lam, th, lam, 0.6, 0)
 349:             ks.append((k - k.mean()).astype(np.float32))
 350:     return ks
 351: 
 352: 
 353: _GABOR = _gabor_bank()
 354: 
 355: 
 356: def gabor_left_feat(img, crop=0.15):
 357:     """8 Gabor filters (2 scales x 4 orientations) on the aligned left digit, |response| pooled 4 x 3."""
 358:     left, _, _ = _windows(img, crop)
 359:     a = np.clip(left, 0, 1).astype(np.float32)
 360:     out = []
 361:     for k in _GABOR:
 362:         r = np.abs(cv2.filter2D(a, cv2.CV_32F, k))
 363:         out.append(r.reshape(4, 8, 3, 8).mean((1, 3)).ravel())
 364:     return np.concatenate(out).astype(np.float32)
 365: 
 366: 
 367: opinion("gabor_left", gabor_left_feat, fit=svm_fit(64), about="Gabor bank on the aligned left digit")
 368: 
 369: 
 370: def leftmc_feat(img, crop=0.15):
 371:     """Left-digit HOG + band thumbnail at three crops (crop-0.03, crop, crop+0.03): scale variety in one vector."""
 372:     S = 64
 373:     out = []
 374:     for c in (crop - 0.03, crop, crop + 0.03):
 375:         sign = prepare_sign(img, S, c, cv2.INTER_CUBIC)
 376:         gray = cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY)
 377:         band = F._unit(cv2.equalizeHist(gray[int(.2 * S):int(.8 * S), int(.08 * S):int(.92 * S)]))
 378:         left = band[:, :band.shape[1] // 2 + 2]
 379:         out.append(F._HOG_DIGIT.compute(F._u8(cv2.resize(left, (32, 40)))).ravel())
 380:         out.append(cv2.resize(band, (24, 14), interpolation=cv2.INTER_AREA).ravel())
 381:     return np.concatenate(out).astype(np.float32)
 382: 
 383: 
 384: opinion("leftmc", leftmc_feat, about="left digit at three crops in one vector")
 385: 
 386: 
 387: # ----------------------------------------------------------------------------- 30 vs trucks (second referee)
 388: # Stage 1's own mistakes are mostly Speed 30 <-> No trucks on tiny, glared photos. Same idea as the
 389: # 20/30 referee: specialists trained on classes 1 and 2 only (score positive = No trucks).
 390: opinion("digit12", digit_feat, labels=(1, 2), about="digit/centre specialist, Speed 30 vs No trucks")
 391: opinion("selfref12", selfref_feat, fit=svm_fit(128), labels=(1, 2),
 392:         about="zero-aligned windows + zero match score, Speed 30 vs No trucks")
# one heavy job at a time, in order
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")"
for p in feat ring copies; do py -3.13 round1.py $p >> results/round1_$p.log 2>&1; done
py -3.13 round2.py >> results/round2.log 2>&1
Techniques/codex\brief2.md:1:Read-only code review. Files: Techniques/feats.py, Techniques/screen.py, Techniques/full.py, Techniques/round1.py, Techniques/round2.py
Techniques/codex\brief2.md:5:full.py must reproduce train.fit_model (comparison/run_abdallah.py protocol) when given the 'shipped' config in Techniques/configs.json.
Techniques/codex\brief2.md:6:Find real bugs only: leakage across folds/tests, wrong fold logic, wrong metric ("outside_pair" = errors that are not a 20<->30 swap),
Techniques/codex\brief2.md:7:gamma multiplier maths in screen.fit_predict vs full.GammaSVC, multi-crop offset handling in feats.build (crop param semantics vs pipeline.features),
Techniques/codex\brief2.md:8:anything making full.py differ from train.fit_model for the shipped config, and thread-safety issues. Give file:line, the concrete failure, and a fix.
Techniques/codex\brief1.md:2:(0 Speed 20, 1 Speed 30, 2 No heavy trucks, 3 Priority, 4 Go straight), 6,960 GTSRB crops of 232 physical signs (tracks). Speed 20 has only 7 signs.
Techniques/codex\brief1.md:5:Shipped pipeline: 15% crop, 48px, equalised gray signed HOG + redness HOG + LBP, PCA192, RBF SVM C=10; stage-2 digit specialist
Techniques/codex\brief1.md:6:for 20 vs 30 at 64px with logistic combiner; copies: Speed20 jitter x10, 1 defect copy each, 12%/18% crop copies. ~35 fold mistakes per split.
Techniques/codex\brief1.md:11:(P) the 20-vs-30 specialist on true 20/30 photos; then full two-stage confirmation for finalists.
Techniques/codex\review2.md:13:Read-only code review. Files: Techniques/feats.py, Techniques/screen.py, Techniques/full.py, Techniques/round1.py, Techniques/round2.py
Techniques/codex\review2.md:17:full.py must reproduce train.fit_model (comparison/run_abdallah.py protocol) when given the 'shipped' config in Techniques/configs.json.
Techniques/codex\review2.md:18:Find real bugs only: leakage across folds/tests, wrong fold logic, wrong metric ("outside_pair" = errors that are not a 20<->30 swap),
Techniques/codex\review2.md:19:gamma multiplier maths in screen.fit_predict vs full.GammaSVC, multi-crop offset handling in feats.build (crop param semantics vs pipeline.features),
Techniques/codex\review2.md:20:anything making full.py differ from train.fit_model for the shipped config, and thread-safety issues. Give file:line, the concrete failure, and a fix.
Techniques/codex\review2.md:28:"C:\\WINDOWS\\System32\\WindowsPowerShell\\v1.0\\powershell.exe" -Command "Get-Location; rg --files -g AGENTS.md -g CLAUDE.md -g claude.md -g '*feats.py' -g '*screen.py' -g '*full.py' -g '*round1.py' -g '*round2.py' -g '*common.py' -g '*opinions.py' -g '*train.py' -g '*run_abdallah.py' -g '*configs.json' -g 'pipeline/**'" in G:\Study\CMP31\Image Processing\Project\-CMPG431--Image-Processing-Project\Abdallah
Techniques/codex\review2.md:32:comparison\run_full.py
Techniques/codex\review2.md:234:-a----        11/22/2026   9:58 PM           8795 full.py                                                              
Techniques/codex\review2.md:245:"C:\\WINDOWS\\System32\\WindowsPowerShell\\v1.0\\powershell.exe" -Command '$files = @('"'Techniques/feats.py','Techniques/screen.py','Techniques/full.py','Techniques/round1.py','Techniques/round2.py','Techniques/configs.json'); foreach ("'$f in $files) { Write-Output "FILE $f"; $i=0; Get-Content -LiteralPath $f | ForEach-Object { $i++; '"'{0,4}: {1}' -f "'$i,$_ } }' in G:\Study\CMP31\Image Processing\Project\-CMPG431--Image-Processing-Project\Abdallah
Techniques/codex\review2.md:252:   5:     {"crop": .15, "size": 48, "contrast": "eq", "denoise": None,
Techniques/codex\review2.md:254:   7: build(recipe) returns feature_fn(img, crop=...) -> float32 vector.
Techniques/codex\review2.md:276:  29: from pipeline.images import crop_border, redness, to_bgr
Techniques/codex\review2.md:278:  31: BASE = {"crop": .15, "size": 48, "contrast": "eq", "denoise": None, "align": None,
Techniques/codex\review2.md:329:  82:     """'red': shift the crop so the redness centre of mass is in the middle (scale unchanged)."""
Techniques/codex\review2.md:486: 239:     def fn(img, crop=None):
Techniques/codex\review2.md:487: 240:         c = r["crop"] if crop is None else (r["crop"] + crop - 0.15)   # multi-crop copies keep their offset
Techniques/codex\review2.md:488: 241:         sign = cv2.resize(crop_border(to_bgr(img), c), (size, size), interpolation=cv2.INTER_AREA)
Techniques/codex\review2.md:646: 121:                 d = preds[tuple(s)].setdefault(sid, np.full(len(idx), -1))
Techniques/codex\review2.md:658: 133:             res["splits"][sid] = {"errors": int(wrong.sum()), "outside_pair": int((wrong & ~pairswap).sum()),
Techniques/codex\review2.md:671:FILE Techniques/full.py
Techniques/codex\review2.md:673:   2: full.py - a candidate pipeline end to end, same protocol as comparison/run_abdallah.py, on the 5 splits.
Techniques/codex\review2.md:675:   4:     py -3.13 -m Techniques.full <config name> [--tests]        (from Abdallah/)
Techniques/codex\review2.md:677:   6: Training rows = train.py recipe: originals + Speed 20 jitter x10 + one defect copy each + 12%/18% crop
Techniques/codex\review2.md:682:  11: Writes Techniques/results/full/<name>.json in the comparison layout.
Techniques/codex\review2.md:711:  40: OUT = HERE / "results" / "full"
Techniques/codex\review2.md:715:  44: class GammaSVC(SVC):
Techniques/codex\review2.md:735:  64:         steps.append(GammaSVC(spec.get("gamma", 1.0), spec.get("C", 10.0), spec.get("kernel", "rbf")))
Techniques/codex\review2.md:796: 125:     def fn(img, crop=0.15):
Techniques/codex\review2.md:797: 126:         return np.concatenate([np.asarray(p(img, crop=crop), np.float32).ravel() for p in parts])
Techniques/codex\review2.md:809: 138:         X1.append(ext(functools.partial(f1, crop=c), images))
Techniques/codex\review2.md:810: 139:         X2.append(ext(functools.partial(f2, crop=c), images))
Techniques/codex\review2.md:841: 170:         pred = np.full(n, -1)
Techniques/codex\review2.md:864: 193:             tp = np.full(n, -1)
Techniques/codex\review2.md:910:  26:     **{f"crop{c}": F.recipe(crop=c) for c in (0.10, 0.12, 0.18, 0.20)},
Techniques/codex\review2.md:961:  10:     return lambda img, crop=0.15: np.concatenate([np.asarray(f(img, crop=crop), np.float32).ravel() for f in fs])
Techniques/codex\review2.md:981:   4:    "crop": 0.15,
Techniques/codex\review2.md:1152: 121:                 d = preds[tuple(s)].setdefault(sid, np.full(len(idx), -1))
Techniques/codex\review2.md:1164: 133:             res["splits"][sid] = {"errors": int(wrong.sum()), "outside_pair": int((wrong & ~pairswap).sum()),
Techniques/codex\review2.md:1274:  97: def row_table(labels=None, crops=MULTI_CROPS, all_originals=True):
Techniques/codex\review2.md:1275:  98:     """Describe every training row as (source photo index, which image, crop).
Techniques/codex\review2.md:1276:  99:     Order = train.training_rows: originals, extra copies, then each multi-crop of the originals.
Techniques/codex\review2.md:1279: 102:     Returns dict of arrays: src (photo index), kind ('orig'|'extra'|'crop'), ref (index into the
Techniques/codex\review2.md:1280: 103:     image list of that kind), crop (border fraction)."""
Techniques/codex\review2.md:1286: 109:     src, kind, ref, crop = [o], [np.full(len(o), "orig")], [o], [np.full(len(o), 0.15)]
Techniques/codex\review2.md:1289: 112:     src.append(src_x[e]); kind.append(np.full(len(e), "extra")); ref.append(e); crop.append(np.full(len(e), 0.15))
Techniques/codex\review2.md:1290: 113:     for c in crops:
Techniques/codex\review2.md:1291: 114:         src.append(o_all); kind.append(np.full(len(o_all), "crop")); ref.append(o_all); crop.append(np.full(len(o_all), c))
Techniques/codex\review2.md:1293: 116:             "crop": np.concatenate(crop)}
Techniques/codex\review2.md:1297: 120:     """feature_fn(img, crop=...) for every row of `table` -> (rows x dims) array of `dtype`.
Techniques/codex\review2.md:1304: 127:         return feature_fn(img, crop=float(table["crop"][i]))
Techniques/codex\review2.md:1320: 143: def rows(name, feature_fn, labels=None, crops=MULTI_CROPS, all_originals=True, **kw):
Techniques/codex\review2.md:1322: 145:     the disk is nearly full). Returns (X float16, table)."""
Techniques/codex\review2.md:1323: 146:     key = (name, None if labels is None else tuple(labels), tuple(crops), all_originals)
Techniques/codex\review2.md:1326: 149:         table = row_table(labels, crops, all_originals)
Techniques/codex\review2.md:1498:  35:     """Originals + augmented copies + multi-crop copies, as feature matrices.
Techniques/codex\review2.md:1505:  42:         X1.append(extract(images, functools.partial(stage1_features, crop=c)))
Techniques/codex\review2.md:1506:  43:         X2.append(extract(images, functools.partial(digit_features, crop=c)))
Techniques/codex\review2.md:1684:   7:   originals + Speed 20 jitter + one damaged copy + 12%/18% crop copies). Every copy keeps its
Techniques/codex\review2.md:1748:  71:             tp = np.full(n, -1)
Techniques/codex\review2.md:1769:  92:             pred = np.full(n, -1)
Techniques/codex\review2.md:1835:  42:     lut = np.full(256, 58, np.uint8)
Techniques/codex\review2.md:1873:  80: def stage1_features(img, crop=CROP):
Techniques/codex\review2.md:1875:  82:     sign = prepare_sign(img, SIGN_SIZE, crop, cv2.INTER_AREA)
Techniques/codex\review2.md:1892:  99: def digit_features(img, crop=CROP):
Techniques/codex\review2.md:1898: 105:     sign = prepare_sign(img, S, crop, cv2.INTER_CUBIC)                 # cubic: most signs are enlarged
Techniques/codex\review2.md:2010:  30: MULTI_CROPS = (0.12, 0.18)   # every image again with a smaller and a larger border crop
Techniques/codex\review2.md:2022:   9:     feature(img, crop=0.15) -> 1-D vector  (None for 'meta' opinions computed per photo)
Techniques/codex\review2.md:2058:  45: def s1_feat(img, crop=0.15):
Techniques/codex\review2.md:2059:  46:     return F.stage1_features(img, crop)
Techniques/codex\review2.md:2062:  49: def digit_feat(img, crop=0.15):
Techniques/codex\review2.md:2063:  50:     return F.digit_features(img, crop)
Techniques/codex\review2.md:2071:  58: def anchor_feat(img, crop=0.15):
Techniques/codex\review2.md:2073:  60:     aligned = ANC.left_ink(img, crop)
Techniques/codex\review2.md:2084:  71: def ink_thumb(img, crop=0.15):
Techniques/codex\review2.md:2085:  72:     return cv2.resize(ANC.left_ink(img, crop), (12, 16), interpolation=cv2.INTER_AREA).ravel().astype(np.float32)
Techniques/codex\review2.md:2105:  92: def blackhat_feat(img, crop=0.15):
Techniques/codex\review2.md:2106:  93:     sign = prepare_sign(img, 48, crop, cv2.INTER_AREA)
Techniques/codex\review2.md:2136: 123:         o = rows[ctx["kind"][rows] != "extra"]                  # originals + crops, no defect copies
Techniques/codex\review2.md:2160: 147: def patch_feat(img, crop=0.15):
Techniques/codex\review2.md:2161: 148:     a = np.uint8(ANC.left_ink(img, crop) * 255)                 # 24 x 32 aligned left digit
Techniques/codex\review2.md:2193: 180: def digit80_feat(img, crop=0.15):
Techniques/codex\review2.md:2195: 182:     sign = prepare_sign(img, S, crop, cv2.INTER_CUBIC)
Techniques/codex\review2.md:2219: 206: def _windows(img, crop=0.15):
Techniques/codex\review2.md:2222: 209:     sign = prepare_sign(img, 64, crop, cv2.INTER_CUBIC)
Techniques/codex\review2.md:2250: 237: def selfref_feat(img, crop=0.15):
Techniques/codex\review2.md:2254: 241:     left, zero, match = _windows(img, crop)
Techniques/codex\review2.md:2273: 260: def struct_feat(img, crop=0.15):
Techniques/codex\review2.md:2277: 264:     left, _, _ = _windows(img, crop)
Techniques/codex\review2.md:2295: 282: def lbpleft_feat(img, crop=0.15):
Techniques/codex\review2.md:2297: 284:     left, _, _ = _windows(img, crop)
Techniques/codex\review2.md:2340: 327: def dsift_left_feat(img, crop=0.15):
Techniques/codex\review2.md:2345: 332:     left, _, _ = _windows(img, crop)
Techniques/codex\review2.md:2369: 356: def gabor_left_feat(img, crop=0.15):
Techniques/codex\review2.md:2371: 358:     left, _, _ = _windows(img, crop)
Techniques/codex\review2.md:2383: 370: def leftmc_feat(img, crop=0.15):
Techniques/codex\review2.md:2384: 371:     """Left-digit HOG + band thumbnail at three crops (crop-0.03, crop, crop+0.03): scale variety in one vector."""
Techniques/codex\review2.md:2387: 374:     for c in (crop - 0.03, crop, crop + 0.03):
Techniques/codex\review2.md:2397: 384: opinion("leftmc", leftmc_feat, about="left digit at three crops in one vector")
Techniques/codex\review2.md:2763:  27: def crop_border(img, frac=CROP):
Techniques/codex\review2.md:2770:  34: def prepare_sign(img, size, crop=CROP, interpolation=cv2.INTER_AREA):
Techniques/codex\review2.md:2772:  36:     return cv2.resize(crop_border(to_bgr(img), crop), (size, size), interpolation=interpolation)
Techniques/codex\review2.md:2828:  35:     """Originals + augmented copies + multi-crop copies, as feature matrices.
Techniques/codex\review2.md:2835:  42:         X1.append(extract(images, functools.partial(stage1_features, crop=c)))
Techniques/codex\review2.md:2836:  43:         X2.append(extract(images, functools.partial(digit_features, crop=c)))
Techniques/codex\review2.md:3014:   7:   originals + Speed 20 jitter + one damaged copy + 12%/18% crop copies). Every copy keeps its
Techniques/codex\review2.md:3078:  71:             tp = np.full(n, -1)
Techniques/codex\review2.md:3099:  92:             pred = np.full(n, -1)
Techniques/codex\review2.md:3169:  42:     lut = np.full(256, 58, np.uint8)
Techniques/codex\review2.md:3207:  80: def stage1_features(img, crop=CROP):
Techniques/codex\review2.md:3209:  82:     sign = prepare_sign(img, SIGN_SIZE, crop, cv2.INTER_AREA)
Techniques/codex\review2.md:3226:  99: def digit_features(img, crop=CROP):
Techniques/codex\review2.md:3232: 105:     sign = prepare_sign(img, S, crop, cv2.INTER_CUBIC)                 # cubic: most signs are enlarged
Techniques/codex\review2.md:3344:  30: MULTI_CROPS = (0.12, 0.18)   # every image again with a smaller and a larger border crop
Techniques/codex\review2.md:3347:"C:\\WINDOWS\\System32\\WindowsPowerShell\\v1.0\\powershell.exe" -Command '$i=0; Get-Content exploration/opinions.py | ForEach-Object {$i++; '"'{0,4}: {1}' -f "'$i,$_}; Get-Content Techniques/run_all.sh; rg -n --hidden --no-ignore '"'full|outside_pair|GammaSVC|crop' Techniques/codex -g '*.py' -g '*.md'" in G:\Study\CMP31\Image Processing\Project\-CMPG431--Image-Processing-Project\Abdallah
Techniques/codex\plan1.md:37:- Revisit the 30/truck referee only after full confirmation; its historical 0.07-error improvement does not justify adoption by itself.
Techniques/codex\plan1.md:42:- Use the existing nested pair path; nest the full evaluator too. Refit the reference identically before interpreting the exploration gain.
Techniques/codex\plan1.md:45:- S/P are screening proxies: restore the full augmentation recipe for finalists and measure actual routing, full weighted F1, total errors and Speed20 recall.
Techniques/codex\plan1.md:49:- Run one fit at a time; cache float32 features/projections and margins, cap SVM cache at 64–128 MB, and fingerprint caches with exact features, grids, crops and split IDs.

codex
The fold filters keep source tracks and their copies together, and `outside_pair` matches your definition. I found a reversed specialist decision and am checking whether crop arithmetic changes the shipped features.

Did: traced fold isolation, metrics, and model defaults.
exec
"C:\\WINDOWS\\System32\\WindowsPowerShell\\v1.0\\powershell.exe" -Command "Get-Command python,py -ErrorAction SilentlyContinue | Select-Object Name,Source; Get-ChildItem .venv-training/Scripts/python*.exe; rg -n 'rep\\[\"photos\"\\]|\\[\"fold_of_photo\"\\]|\\[\"test_id\"\\]|\\[\"pipeline\"\\]' comparison -g '*.py'; rg --files --hidden --no-ignore -g '*[Aa][Gg][Ee][Nn][Tt][Ss].[Mm][Dd]' -g '*[Cc][Ll][Aa][Uu][Dd][Ee].[Mm][Dd]' Techniques exploration pipeline comparison research" in G:\Study\CMP31\Image Processing\Project\-CMPG431--Image-Processing-Project\Abdallah
 exited 1 in 245ms:

comparison\run_abdallah.py:77:            rep["tests"][test_id] = r
comparison\run_ali.py:136:            rep["tests"][test_id] = r
Name        Source                                    
----        ------                                    
python.exe  G:\Programs\mingw64\mingw64\bin\python.exe
py.exe      C:\WINDOWS\py.exe                         
python.exe                                            
pythonw.exe                                           



exec
"C:\\WINDOWS\\System32\\WindowsPowerShell\\v1.0\\powershell.exe" -Command "@'
import ast
import json
from pathlib import Path
splits=json.loads(Path('comparison/splits/all_splits.json').read_text())['splits']
ids=['ali_08','locked_s2','new04_s0','new06_s0','new08_s0']
for s in splits:
    if s['id'] in ids:
        f=s['fold_of_track']; test=set(s['test_tracks'])
        print(s['id'], 'fold_values=',sorted(set(f.values())), 'test_overlap=',len(set(f)&test),'test_id=',s['test_id'])
for c in [.12,.18]:
    actual=.15+c-.15
    diffs=[(n,round(c*n),round(actual*n)) for n in range(10,251) if round(c*n)"'!=round(actual*n)]
    print('"'crop',repr(c),'actual',repr(actual),'different roundings',diffs[:12])
'@ | python -B -" in G:\Study\CMP31\Image Processing\Project\-CMPG431--Image-Processing-Project\Abdallah
 succeeded in 1442ms:
ali_08 fold_values= [1, 2, 3, 4, 5] test_overlap= 0 test_id= ali_08
locked_s2 fold_values= [1, 2, 3, 4, 5] test_overlap= 0 test_id= locked
new04_s0 fold_values= [1, 2, 3, 4, 5] test_overlap= 0 test_id= new04
new06_s0 fold_values= [1, 2, 3, 4, 5] test_overlap= 0 test_id= new06
new08_s0 fold_values= [1, 2, 3, 4, 5] test_overlap= 0 test_id= new08
crop 0.12 actual 0.12000000000000002 different roundings []
crop 0.18 actual 0.17999999999999997 different roundings [(75, 14, 13), (175, 32, 31)]

exec
"C:\\WINDOWS\\System32\\WindowsPowerShell\\v1.0\\powershell.exe" -Command "@'
import sys
import numpy as np
import cv2
import sklearn
print(sys.executable, 'numpy', np.__version__, 'cv2', cv2.__version__, 'sklearn', sklearn.__version__)
'@ | ./.venv-training/Scripts/python.exe -B -" in G:\Study\CMP31\Image Processing\Project\-CMPG431--Image-Processing-Project\Abdallah
exec
"C:\\WINDOWS\\System32\\WindowsPowerShell\\v1.0\\powershell.exe" -Command "rg -n 'fold_of_photo|test_id|\\[.photos.\\]|\\[.outside.\\]' comparison -g '*.py'; "'$i=0; Get-Content research/exp_digit_anchor.py | Select-Object -First 180 | ForEach-Object {$i++; '"'{0,4}: {1}' -f "'$i,$_}; $i=0; Get-Content exploration/common.py | Select-Object -Skip 215 | ForEach-Object {$i++; '"'{0,4}: {1}' -f ("'$i+215),$_}' in G:\Study\CMP31\Image Processing\Project\-CMPG431--Image-Processing-Project\Abdallah
 succeeded in 272ms:
comparison\splits_build.py:66:        splits.append({"id": f"ali_{i:02d}", "family": "ali", "test_id": f"ali_{i:02d}", "shuffle": 0,
comparison\splits_build.py:182:    ours = [{"id": f"locked_s{s['seed']}", "family": "locked", "test_id": "locked", "shuffle": s["seed"],
comparison\splits_build.py:189:            ours.append({"id": f"new{i:02d}_s{seed}", "family": "new", "test_id": f"new{i:02d}", "shuffle": seed,
comparison\splits_build.py:208:        rows.append({"id": s["id"], "family": s["family"], "test_id": s["test_id"],
comparison\splits_build.py:213:        tests_by_family.setdefault(s["family"], {})[s["test_id"]] = set(s["test_tracks"])
comparison\splits_build.py:240:        if r["test_id"] in seen and r["family"] != "ali":
comparison\splits_build.py:242:        seen.add(r["test_id"])
comparison\splits_build.py:244:        md.append(f"| {r['test_id']} | {r['test_signs']} | {r['test_photos']} | {r['per_class'][0]['signs']} | "
comparison\common.py:7:    splits        {split id: {"fold_pred": [label or -1 per photo], "fold_of_photo": [1-5 or 0], "seconds"}}
comparison\common.py:67:        if s["test_id"] not in out:
comparison\common.py:68:            seen.append(s["test_id"])
comparison\common.py:69:            out[s["test_id"]] = []
comparison\common.py:70:        out[s["test_id"]].append(s)
comparison\report_pdf.py:59:    y = np.array(run["photos"]["labels"])
comparison\report_pdf.py:61:    tfam = {s["test_id"]: s["family"] for s in splits}
comparison\report_pdf.py:66:        p, fo = np.array(r["fold_pred"]), np.array(r["fold_of_photo"])
comparison\report_pdf.py:79:            out[f"outside_{kind}"][tid] = cmat(np.array(run["outside"][kind]["labels"]), np.array(r[f"outside_{kind}"]))
comparison\report_pdf.py:123:    rows = {r["test_id"]: r for r in judge["splits"]}
comparison\report_pdf.py:157:    order_t = list(dict.fromkeys(s["test_id"] for s in splits if s["test_id"] in U["test"]))
comparison\report_pdf.py:211:    order_t = [t for t in dict.fromkeys(s["test_id"] for s in splits) if t in UA["test"] and t in UB["test"]]
comparison\report_pdf.py:281:        yt = np.array(rep["outside"][kind])
comparison\report_pdf.py:311:        clean = np.array([lab[n] for n in run["photos"]["names"]])
comparison\run_abdallah.py:58:    assert rep["photos"]["names"] == names
comparison\run_abdallah.py:64:    for test_id, shuffles in C.order(splits):
comparison\run_abdallah.py:67:        if test_id not in rep["tests"]:
comparison\run_abdallah.py:77:            rep["tests"][test_id] = r
comparison\run_abdallah.py:84:            print(f"[{test_id}] test {acc:.4f} ({int(np.sum(tp[te] != y[te]))} wrong), outside clean {oc:.4f}, "
comparison\run_abdallah.py:100:            rep["splits"][s["id"]] = {"fold_pred": pred.tolist(), "fold_of_photo": fop.tolist(),
comparison\run_ali.py:114:    assert rep["photos"]["names"] == names
comparison\run_ali.py:124:    for test_id, shuffles in C.order(splits):
comparison\run_ali.py:126:        if test_id not in rep["tests"]:
comparison\run_ali.py:136:            rep["tests"][test_id] = r
comparison\run_ali.py:139:            print(f"[{test_id}] test {np.mean(tp[te] == y[te]):.4f} ({int(np.sum(tp[te] != y[te]))} wrong), "
comparison\run_ali.py:154:            rep["splits"][s["id"]] = {"fold_pred": pred.tolist(), "fold_of_photo": fop.tolist(),
comparison\run_full.py:64:            yt, p = np.array(rep["outside"][kind]), np.array(rep[name][f"outside_{kind}"])
   1: """Give the Speed 20/30 referee a second digit opinion aligned on the shared zero."""
   2: 
   3: import json
   4: import time
   5: from unittest.mock import patch
   6: 
   7: import cv2
   8: import numpy as np
   9: from sklearn.linear_model import LogisticRegression
  10: from sklearn.model_selection import StratifiedGroupKFold
  11: 
  12: import train
  13: from pipeline import features
  14: from pipeline.classifier import TwoStageSignClassifier, make_svm, pair_score
  15: from pipeline.config import COMBINER_C, CROP, PAIR
  16: from pipeline.images import prepare_sign
  17: from research import fold_experiment as experiment
  18: 
  19: BASE_DIGIT_DIMS = 4260
  20: ANCHOR_HOG = features._hog((24, 32), cell=4, bins=9)
  21: CLOSING_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
  22: 
  23: 
  24: def zero_templates():
  25:     templates = []
  26:     for w, h in ((13, 23), (15, 27), (17, 31)):
  27:         y, x = np.mgrid[-h // 2 + 1:h // 2 + 1, -w // 2 + 1:w // 2 + 1].astype(np.float32)
  28:         radius = np.hypot(x / (w * .33), y / (h * .42))
  29:         template = np.exp(-.5 * ((radius - 1.0) / .22) ** 2)
  30:         templates.append(template.astype(np.float32))
  31:     return templates
  32: 
  33: 
  34: ZERO_TEMPLATES = zero_templates()
  35: 
  36: 
  37: def left_ink(img, crop):
  38:     sign = prepare_sign(img, 64, crop, cv2.INTER_CUBIC)
  39:     gray = cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY)
  40:     ink = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, CLOSING_KERNEL).astype(np.float32)
  41:     right = ink[12:54, 30:58]
  42:     best = (.28, 42.0, 33.0, 1.0)
  43:     for template in ZERO_TEMPLATES:
  44:         h, w = template.shape
  45:         scores = cv2.matchTemplate(right, template, cv2.TM_CCOEFF_NORMED)
  46:         yy, xx = np.indices(scores.shape)
  47:         cx, cy = xx + 30 + w // 2, yy + 12 + h // 2
  48:         # Prefer reasonable geometry when an occluder also resembles a ring.
  49:         scores -= .002 * ((cx - 42) ** 2 + (cy - 33) ** 2)
  50:         _, score, _, (x, y) = cv2.minMaxLoc(scores)
  51:         if score > best[0]:
  52:             best = (score, float(cx[y, x]), float(cy[y, x]), h / 27.0)
  53:     _, cx, cy, scale = best
  54:     left = cx - 17 * scale
  55:     sampling = np.float32([[scale, 0, left - 11.5 * scale], [0, scale, cy - 15.5 * scale]])
  56:     aligned = cv2.warpAffine(ink, sampling, (24, 32), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
  57:     return np.clip(aligned / max(4.0, np.percentile(aligned, 95)), 0, 1)
  58: 
  59: 
  60: def digit_features(img, crop=CROP):
  61:     aligned = left_ink(img, crop)
  62:     hog = ANCHOR_HOG.compute(np.uint8(aligned * 255)).ravel()
  63:     thumb = cv2.resize(aligned, (12, 16), interpolation=cv2.INTER_AREA)
  64:     row_profiles = thumb.reshape(16, 3, 4).mean(axis=2)
  65:     col_profiles = thumb.reshape(4, 4, 12).mean(axis=1)
  66:     return np.concatenate([features.digit_features(img, crop), hog, thumb.ravel(),
  67:                            row_profiles.ravel(), col_profiles.ravel()]).astype(np.float32)
  68: 
  69: 
  70: class AnchorClassifier(TwoStageSignClassifier):
  71:     def __init__(self, combiner, digit_extractor=digit_features):
  72:         super().__init__(combiner)
  73:         self.digit_extractor = digit_extractor
  74: 
  75:     def pair_scores(self, X1, X2):
  76:         scores = super().pair_scores(X1, X2[:, :BASE_DIGIT_DIMS])
  77:         return np.c_[scores, self.anchor.decision_function(X2[:, BASE_DIGIT_DIMS:])]
  78: 
  79:     def predict(self, images):
  80:         X1 = np.stack([features.stage1_features(image) for image in images])
  81:         X2 = np.stack([self.digit_extractor(image) for image in images])
  82:         return self.predict_features(X1, X2)
  83: 
  84: 
  85: def specialist_scores(X2, Y, tr, te):
  86:     original = make_svm().fit(X2[tr, :BASE_DIGIT_DIMS], Y[tr])
  87:     anchor = make_svm(pca=128).fit(X2[tr, BASE_DIGIT_DIMS:], Y[tr])
  88:     return np.c_[original.decision_function(X2[te, :BASE_DIGIT_DIMS]),
  89:                  anchor.decision_function(X2[te, BASE_DIGIT_DIMS:])]
  90: 
  91: 
  92: def fit_referee(X1, X2, Y, G, y, groups, auxiliary):
  93:     """Fit the standard referee with one added out-of-fold opinion."""
  94:     pair = np.isin(Y, PAIR)
  95:     orig = np.flatnonzero(np.isin(y, PAIR))
  96:     inner_scores, inner_labels = [], []
  97:     cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
  98:     for _, test in cv.split(orig, y[orig], groups[orig]):
  99:         rows = orig[test]
 100:         keep = ~np.isin(G, groups[rows])
 101:         judge = make_svm().fit(X1[keep], Y[keep])
 102:         take = keep & pair
 103:         specialist = make_svm().fit(X2[take, :BASE_DIGIT_DIMS], Y[take])
 104:         digits = specialist.decision_function(X2[rows, :BASE_DIGIT_DIMS])
 105:         added = auxiliary(X2[rows, BASE_DIGIT_DIMS:], keep)
 106:         inner_scores.append(np.c_[pair_score(judge, X1[rows]), digits, added])
 107:         inner_labels.append(y[rows])
 108:     return LogisticRegression(C=COMBINER_C).fit(np.vstack(inner_scores), np.concatenate(inner_labels))
 109: 
 110: 
 111: def fit_model(X1, X2, Y, G, y, groups):
 112:     pair = np.isin(Y, PAIR)
 113: 
 114:     def anchor_scores(values, keep):
 115:         take = keep & pair
 116:         anchor = make_svm(pca=128).fit(X2[take, BASE_DIGIT_DIMS:], Y[take])
 117:         return anchor.decision_function(values)
 118: 
 119:     referee = fit_referee(X1, X2, Y, G, y, groups, anchor_scores)
 120:     model = AnchorClassifier(referee).fit(X1, Y, X2[pair, :BASE_DIGIT_DIMS], Y[pair])
 121:     model.anchor = make_svm(pca=128).fit(X2[pair, BASE_DIGIT_DIMS:], Y[pair])
 122:     return model
 123: 
 124: 
 125: def pair_screen(data, seed):
 126:     """Compare the original specialist with the anchor on only true 20s/30s."""
 127:     started = time.monotonic()
 128:     out_dir = experiment.RESULTS / "yellow_and_2030"
 129:     out_dir.mkdir(exist_ok=True)
 130:     out = out_dir / f"digit_anchor_pair_s{seed}.json"
 131:     if out.exists():
 132:         raise FileExistsError(out)
 133:     images, y, groups, _ = experiment.load_fold_photos(data, PAIR)
 134:     src, extra, _ = train.build_augmented(images, y)
 135:     batches = [(images, CROP), (extra, CROP), *((images, c) for c in train.MULTI_CROPS)]
 136:     X2 = np.vstack([train.extract(ims, lambda image: digit_features(image, crop)) for ims, crop in batches])
 137:     Y, G = np.r_[y, y[src], y, y], np.r_[groups, groups[src], groups, groups]
 138:     shuffle = next(sh for sh in experiment.frozen_shuffles() if sh["seed"] == seed)
 139:     fold_of = np.array([shuffle["fold_of_track"][g] for g in groups])
 140:     predicted = np.empty((len(y), 3), dtype=int)
 141:     for f in range(1, 6):
 142:         val = np.flatnonzero(fold_of == f)
 143:         keep = ~np.isin(G, groups[val])
 144:         scores = specialist_scores(X2, Y, keep, val)
 145:         predicted[val, :2] = scores > 0
 146:         predicted[val, 2] = scores.mean(axis=1) > 0
 147:         print(f"pair screen fold {f} ({time.monotonic() - started:.0f}s)", flush=True)
 148:     report = {name: train.metrics(y, p) for name, p in zip(("original", "anchor", "equal_blend"), predicted.T)}
 149:     report.update(seed=seed, photos=len(y), elapsed_seconds=time.monotonic() - started)
 150:     out.write_text(json.dumps(report, indent=2), encoding="utf-8")
 151:     for name in ("original", "anchor", "equal_blend"):
 152:         cm = report[name]["confusion_matrix"]
 153:         print(f"{name}: {report[name]['errors']} errors ({cm[0][1]} 20->30, {cm[1][0]} 30->20)")
 154: 
 155: 
 156: def main():
 157:     parser = experiment.arguments(__doc__)
 158:     parser.add_argument("--pair-screen", action="store_true")
 159:     args = parser.parse_args()
 160:     if args.pair_screen:
 161:         pair_screen(args.data, args.shuffle if args.shuffle is not None else 0)
 162:         return
 163:     with patch.object(train, "digit_features", digit_features), patch.object(train, "fit_model", fit_model):
 164:         experiment.run(args.data, "digit_anchor", "Referee with a zero-aligned digit opinion", args.shuffle)
 165: 
 166: 
 167: if __name__ == "__main__":
 168:     main()
 216:         out = np.empty((len(rows), self.components_.shape[1]), np.float32)
 217:         for c in range(0, len(rows), self.chunk):
 218:             Z = (np.asarray(X[rows[c:c + self.chunk]], np.float32) - self.mean_) / self.scale_
 219:             out[c:c + len(Z)] = Z @ self.components_
 220:         return out
 221: 
 222: 
 223: class LeanSVM:
 224:     """LeanPCA -> RBF SVC(C, gamma='scale', balanced). fit(X, rows, labels)."""
 225: 
 226:     def __init__(self, k=192, C=10.0, cache_size=100, class_weight="balanced", gamma="scale", **svc):
 227:         self.pca = LeanPCA(k)
 228:         self.svc = SVC(C=C, gamma=gamma, class_weight=class_weight, cache_size=cache_size, **svc)
 229: 
 230:     def fit(self, X, rows, labels):
 231:         self.pca.fit(X, rows)
 232:         self.svc.fit(self.pca.transform(X, rows), labels)
 233:         return self
 234: 
 235:     def decision_function(self, X, rows=None):
 236:         return self.svc.decision_function(self.pca.transform(X, rows))
 237: 
 238:     def predict(self, X, rows=None):
 239:         return self.svc.predict(self.pca.transform(X, rows))
 240: 
 241: 
 242: def pair_score_ovo(svc, Z):
 243:     """The (0, 1) one-vs-one score of a fitted 5-class SVC (positive leans Speed 20)."""
 244:     old = svc.decision_function_shape
 245:     svc.decision_function_shape = "ovo"
 246:     try:
 247:         return svc.decision_function(Z)[:, 0]
 248:     finally:
 249:         svc.decision_function_shape = old
 250: 
 251: 
 252: # ----------------------------------------------------------------------------- scoring
 253: def weighted_f1(y, p):
 254:     from sklearn.metrics import f1_score
 255:     return float(f1_score(y, p, average="weighted"))
 256: 
 257: 
 258: def free_commit_gb():
 259:     """Free commit charge (GB) on Windows, or None. Used to back off when memory is short."""
 260:     try:
 261:         import ctypes
 262: 
 263:         class MS(ctypes.Structure):
 264:             _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
 265:                         ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
 266:                         ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
 267:                         ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
 268:                         ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
 269:         m = MS(); m.dwLength = ctypes.sizeof(MS)
 270:         ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
 271:         return m.ullAvailPageFile / 1e9, m.ullAvailPhys / 1e9
 272:     except Exception:
 273:         return None
 274: 
 275: 
 276: def wait_for_memory(min_commit_gb=1.2, poll=30):
 277:     """Block until at least `min_commit_gb` of commit charge is free."""
 278:     while True:
 279:         r = free_commit_gb()
 280:         if r is None or r[0] >= min_commit_gb:
 281:             return
 282:         log(f"waiting for memory: commit free {r[0]:.2f} GB, RAM free {r[1]:.2f} GB")
 283:         time.sleep(poll)

 succeeded in 13645ms:
G:\Study\CMP31\Image Processing\Project\-CMPG431--Image-Processing-Project\Abdallah\.venv-training\Scripts\python.exe numpy 2.4.3 cv2 4.14.0 sklearn 1.9.1

exec
"C:\\WINDOWS\\System32\\WindowsPowerShell\\v1.0\\powershell.exe" -Command "@'
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import ast, json, struct
from pathlib import Path
from collections import Counter
import numpy as np
import cv2
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from pipeline.config import PAIR
from pipeline.features import stage1_features
from Techniques import feats as F

def definitions(path, names, ns):
    tree=ast.parse(Path(path).read_text())
    tree.body=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
    exec(compile(tree,path,'exec'),ns)

ns=globals().copy()
definitions('Techniques/full.py',{'GammaSVC','make_model','pair_score','TwoStage','fit_model'},ns)
definitions('Techniques/screen.py',{'model','fit_predict'},ns)
files=list(Path('images/training_set').rglob('*.png'))
affected=[]
for p in files:
    with p.open('rb') as f:
        header=f.read(24)
    w,h=struct.unpack('>II',header[16:24])
    if any(round(.18*n)"'!=round((.15+.18-.15)*n) for n in (h,w)):
        affected.append(p)
print('"'18% crop affected originals:',len(affected))
ims=[cv2.imdecode(np.frombuffer(p.read_bytes(),np.uint8),cv2.IMREAD_COLOR) for p in affected[:3]]
fn=F.build(F.BASE)
for p,im in zip(affected,ims):
    for c in (None,.12,.18):
        a=fn(im) if c is None else fn(im,crop=c)
        b=stage1_features(im) if c is None else stage1_features(im,crop=c)
        print(p.name,im.shape[:2],'crop',c,'max_feature_difference',float(np.max(np.abs(a-b))))
rng=np.random.default_rng(0)
X=rng.normal(size=(40,5)).astype(np.float32)
y=np.tile(np.arange(2),20)
for gm in (.5,1.,2.):
    m=ns['GammaSVC'](mult=gm).fit(X,y)
    want=gm/(X.shape[1]*X.var())
    print('gamma',gm,'full',m._gamma,'screen_formula',want)
class Capture:
    def __init__(self): self.decision_function_shape='ovr'
    def predict(self,X): return np.zeros(len(X),dtype=int)
    def __getitem__(self,i): return self
    def decision_function(self,X): return np.zeros((len(X),10))
class Specialist:
    def decision_function(self,X): return np.array([-2.,2.])
m=ns['TwoStage']({'combiner':'specialist'},None)
m.s1=Capture(); m.s2=Specialist()
print('specialist scores [-2,+2], actual labels',m.predict(np.zeros((2,1)),np.zeros((2,1))).tolist(),'expected [0,1]')
'@ | ./.venv-training/Scripts/python.exe -B -" in G:\Study\CMP31\Image Processing\Project\-CMPG431--Image-Processing-Project\Abdallah
 succeeded in 3704ms:
18% crop affected originals: 89
00000_00002_00025.png (75, 74) crop None max_feature_difference 0.0
00000_00002_00025.png (75, 74) crop 0.12 max_feature_difference 0.0
00000_00002_00025.png (75, 74) crop 0.18 max_feature_difference 1.6086103916168213
00000_00003_00026.png (75, 76) crop None max_feature_difference 0.0
00000_00003_00026.png (75, 76) crop 0.12 max_feature_difference 0.0
00000_00003_00026.png (75, 76) crop 0.18 max_feature_difference 1.7935595512390137
00000_00004_00015.png (75, 72) crop None max_feature_difference 0.0
00000_00004_00015.png (75, 72) crop 0.12 max_feature_difference 0.0
00000_00004_00015.png (75, 72) crop 0.18 max_feature_difference 2.2015435695648193
gamma 0.5 full 0.10824094 screen_formula 0.10824094
gamma 1.0 full 0.216481887790487 screen_formula 0.21648188
gamma 2.0 full 0.43296376 screen_formula 0.43296376
specialist scores [-2,+2], actual labels [1, 0] expected [0,1]

codex
The crop issue is confirmed: the shipped 18% crop removes one fewer pixel on 89 originals. The specialist-only branch also reverses 20/30 labels. Gamma multiplier calculations agree; I’m finishing the concurrency and output-format checks.

Did: reproduced the crop and label failures without editing files.
exec
"C:\\WINDOWS\\System32\\WindowsPowerShell\\v1.0\\powershell.exe" -Command "@'
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import ast, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from pipeline.classifier import make_svm
ns=globals().copy()
t=ast.parse(Path('Techniques/full.py').read_text())
t.body=[n for n in t.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in {'pair_score','GammaSVC','make_model'}]
exec(compile(t,'Techniques/full.py','exec'),ns)
a=ns['make_model']({'pca':192,'C':10.,'gamma':1.})
b=make_svm()
print('shipped model step classes match:',[type(v).__name__ for _,v in a.steps]==[type(v).__name__ for _,v in b.steps])
print('shipped model step params match:',[v.get_params() for _,v in a.steps]==[v.get_params() for _,v in b.steps])
rng=np.random.default_rng(0)
X=rng.normal(size=(100,6)); y=np.repeat(np.arange(5),20)
m=make_pipeline(SVC(C=10,class_weight='balanced')).fit(X,y)
expected=ns['pair_score'](m,X)
a_entered=threading.Event(); b_entered=threading.Event(); a_restored=threading.Event()
class Shared:
    def __getitem__(self,k): return m[k]
    def decision_function(self,X):
        if threading.current_thread().name.endswith('_0'):
            a_entered.set()
            assert b_entered.wait(5)
        else:
            b_entered.set()
            assert a_restored.wait(5)
        return m.decision_function(X)
s=Shared()
def first():
    v=ns['pair_score'](s,X)
    a_restored.set()
    return v
def second():
    assert a_entered.wait(5)
    return ns['pair_score'](s,X)
with ThreadPoolExecutor(2,thread_name_prefix='race') as pool:
    fa=pool.submit(first); fb=pool.submit(second)
    va=fa.result(); vb=fb.result()
print('concurrent pair score A max difference:',float(np.max(np.abs(va-expected))))
print('concurrent pair score B max difference:',float(np.max(np.abs(vb-expected))))
print('decision_function_shape after both calls:',m[-1].decision_function_shape,'expected ovr')
'@ | ./.venv-training/Scripts/python.exe -B -" in G:\Study\CMP31\Image Processing\Project\-CMPG431--Image-Processing-Project\Abdallah
 succeeded in 1643ms:
shipped model step classes match: True
shipped model step params match: True
concurrent pair score A max difference: 0.0
concurrent pair score B max difference: 4.208413210177291
decision_function_shape after both calls: ovo expected ovr

exec
"C:\\WINDOWS\\System32\\WindowsPowerShell\\v1.0\\powershell.exe" -Command '$i=0; Get-Content comparison/report_pdf.py | Select-Object -Skip 52 -First 30 | ForEach-Object {$i++; '"'{0,4}: {1}' -f ("'$i+52),$_}; git status --short --untracked-files=no' in G:\Study\CMP31\Image Processing\Project\-CMPG431--Image-Processing-Project\Abdallah
 succeeded in 135ms:
  53:     return {"n": int(n), "err": int(n - tp.sum()), "acc": tp.sum() / n, "wf1": (f * sup).sum() / n,
  54:             "mf1": f[present].mean(), "cls_err": (sup - tp).astype(int), "s20": r[0] if sup[0] else None}
  55: 
  56: 
  57: def units(run, splits, clean):
  58:     """Every scored unit of one pipeline: {block: {unit id: confusion matrix}} + per-fold mistakes."""
  59:     y = np.array(run["photos"]["labels"])
  60:     fam = {s["id"]: s["family"] for s in splits}
  61:     tfam = {s["test_id"]: s["family"] for s in splits}
  62:     out = {k: {} for k in ("folds", "folds_clean", "folds_damaged", "test", "test_clean", "test_damaged",
  63:                            "outside_clean", "outside_damaged")}
  64:     per_fold = {}
  65:     for sid, r in run["splits"].items():
  66:         p, fo = np.array(r["fold_pred"]), np.array(r["fold_of_photo"])
  67:         m = fo > 0
  68:         out["folds"][sid] = cmat(y[m], p[m])
  69:         out["folds_clean"][sid] = cmat(y[m & clean], p[m & clean])
  70:         out["folds_damaged"][sid] = cmat(y[m & ~clean], p[m & ~clean])
  71:         per_fold[sid] = [int(np.sum((p != y) & (fo == k))) for k in range(1, 6)]
  72:     for tid, r in run["tests"].items():
  73:         p = np.array(r["test_pred"])
  74:         m = p >= 0
  75:         out["test"][tid] = cmat(y[m], p[m])
  76:         out["test_clean"][tid] = cmat(y[m & clean], p[m & clean])
  77:         out["test_damaged"][tid] = cmat(y[m & ~clean], p[m & ~clean])
  78:         for kind in ("clean", "damaged"):
  79:             out[f"outside_{kind}"][tid] = cmat(np.array(run["outside"][kind]["labels"]), np.array(r[f"outside_{kind}"]))
  80:     return out, per_fold, fam, tfam
  81: 
  82: 
warning: unable to access 'C:\Users\LOQ/.config/git/ignore': Permission denied

codex
- **[P1] [Techniques/feats.py:240](<G:/Study/CMP31/Image Processing/Project/-CMPG431--Image-Processing-Project/Abdallah/Techniques/feats.py:240>) — shipped features differ.** For `crop=0.18`, arithmetic produces `0.17999999999999997`. A 75-pixel edge loses 13 pixels instead of 14. **89 originals are affected**, breaking training parity. Fix: compute `r["crop"] + (crop - 0.15)` and preserve baseline crop values exactly.

- **[P2] [Techniques/full.py:93](<G:/Study/CMP31/Image Processing/Project/-CMPG431--Image-Processing-Project/Abdallah/Techniques/full.py:93>) — specialist decisions are reversed.** Binary SVC’s positive score means class 1 (Speed 30), but `< 0` assigns Speed 30 to negative scores. Reproduced scores `[-2, +2]` yielding labels `[1, 0]`. Fix: use `> 0`, or directly use the specialist’s predictions.

- **[P2] [Techniques/full.py:70](<G:/Study/CMP31/Image Processing/Project/-CMPG431--Image-Processing-Project/Abdallah/Techniques/full.py:70>) — concurrent predictions race.** Overlapping `pair_score` calls can read OVR scores instead of OVO margins and leave the model permanently in `"ovo"` mode; reproduced both. Fix: configure OVO once when constructing stage 1 and remove temporary mutation. The current CLI predicts serially.

- **[P2] [Techniques/full.py:159](<G:/Study/CMP31/Image Processing/Project/-CMPG431--Image-Processing-Project/Abdallah/Techniques/full.py:159>) — output breaks comparison consumers.** Results omit `photos`, `outside`, and per-split `fold_of_photo`; tests use split IDs instead of `test_id`. `comparison.report_pdf.units` consequently fails. Fix: reproduce `run_abdallah.py`’s metadata and result keys.

No fold/test training leakage found; copy grouping, `outside_pair`, and gamma multiplier calculations are correct. Shipped model parameters match.

Did: reviewed all five files and reused paths, reproduced three failures; edited nothing.
tokens used
86,239
- **[P1] [Techniques/feats.py:240](<G:/Study/CMP31/Image Processing/Project/-CMPG431--Image-Processing-Project/Abdallah/Techniques/feats.py:240>) — shipped features differ.** For `crop=0.18`, arithmetic produces `0.17999999999999997`. A 75-pixel edge loses 13 pixels instead of 14. **89 originals are affected**, breaking training parity. Fix: compute `r["crop"] + (crop - 0.15)` and preserve baseline crop values exactly.

- **[P2] [Techniques/full.py:93](<G:/Study/CMP31/Image Processing/Project/-CMPG431--Image-Processing-Project/Abdallah/Techniques/full.py:93>) — specialist decisions are reversed.** Binary SVC’s positive score means class 1 (Speed 30), but `< 0` assigns Speed 30 to negative scores. Reproduced scores `[-2, +2]` yielding labels `[1, 0]`. Fix: use `> 0`, or directly use the specialist’s predictions.

- **[P2] [Techniques/full.py:70](<G:/Study/CMP31/Image Processing/Project/-CMPG431--Image-Processing-Project/Abdallah/Techniques/full.py:70>) — concurrent predictions race.** Overlapping `pair_score` calls can read OVR scores instead of OVO margins and leave the model permanently in `"ovo"` mode; reproduced both. Fix: configure OVO once when constructing stage 1 and remove temporary mutation. The current CLI predicts serially.

- **[P2] [Techniques/full.py:159](<G:/Study/CMP31/Image Processing/Project/-CMPG431--Image-Processing-Project/Abdallah/Techniques/full.py:159>) — output breaks comparison consumers.** Results omit `photos`, `outside`, and per-split `fold_of_photo`; tests use split IDs instead of `test_id`. `comparison.report_pdf.units` consequently fails. Fix: reproduce `run_abdallah.py`’s metadata and result keys.

No fold/test training leakage found; copy grouping, `outside_pair`, and gamma multiplier calculations are correct. Shipped model parameters match.

Did: reviewed all five files and reused paths, reproduced three failures; edited nothing.
