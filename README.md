# Cube Reader: Reader V3/V4 ink in 3D, without unrolling the scroll first

Cube Reader finds ink directly in a 9 um scroll scan. It needs no mesh or segmentation: it follows the papyrus layers inside
one small cube at a time, reads them with the existing Reader V3 and V4 models, and writes the ink back into 3D.

![PHerc. 306B: top, Reader V3 on the published sheet; bottom, cubes](figures/line_0306B.png)

*PHerc. 306B, a scroll the readers were not trained on. Top: Reader V3 on the published sheet. Bottom: Cube Reader (V3 only).
This line was already found by the First Letters winners; it is not a new discovery.*

## Pick a point, see the ink
`peek.py` starts at any point in a scan, follows that papyrus layer, and saves the ink laid out flat, with no mesh to start from.
With `--mesh` it also saves the surface it followed as a `tifxyz` mesh, in scan coordinates, ready to be refined or read again.

![PHerc. 306B from one starting point](figures/peek_0306B.png)

*PHerc. 306B, from one starting point, about 13.5 x 5 mm. Top: Reader V3 + V4. Bottom: Reader V5, the default.*

![PHerc. 1447 from one starting point](figures/peek_1447.png)

*PHerc. 1447, same layout. None of these readers trained on either scroll. Both lines were already known, and both starting points
came from a published sheet; the layer was then followed without it.*

Try it with one command (after `pip install -r requirements.txt`). It writes `demo_ink.png` and `demo.tifxyz`:

    sh demo.sh

On your own spot, with `$V` a scan URL or folder:

    python centre_line.py --volume $V --z 13318 13618 --out centre.npy
    python peek.py --volume $V/0 --centre centre.npy --at Z Y X --out ink.png --mesh surface.tifxyz

One spot takes about a minute on an Apple M4 once the scan data is downloaded. Reader V5's code goes in `reader-v5/` (`demo.sh`
puts it there) and its weights in `weights/`. `--reader v3v4` uses the older readers instead.

**Does it stay on the sheet?** Up to 65 steps from each of four starting points per scroll, against published sheets. Share of steps
within 6 voxels: 97%, 94%, 91% and 62% in PHerc. 306B (mean 86%), and 77%, 43%, 60% and 35% in PHerc. 1447 (mean 54%), where layers
are more crushed. It prints how much of the area has neighbouring steps that disagree, but a low number does not prove it stayed on
the layer: in this test the average was only 8% in PHerc. 1447. Long walks can slip onto a neighbouring layer.

**Which reader?** Mean AUC against the 2.4 um ink map, four starting points on each PHerc. 841 sheet, same pixels for every reader:

| | V3 | V4 | V3 + V4 | V5 |
|---|---|---|---|---|
| First sheet | 0.827 | 0.815 | 0.832 | **0.840** |
| Second sheet | 0.819 | 0.808 | **0.824** | 0.820 |

The scores are close. We chose V5 as the default because its strokes are more complete in the pictures above. With the layers read
backwards V5 drops to 0.551 and 0.468 (0.5 is chance).

`scan.py`, the 3D method below, does not use `peek.py` or Reader V5. Some of V5's training labels are not allowed for the 3D Ink Prize.

## How it works
1. A smoothed structure tensor gives the direction the layers face throughout a 256^3 cube (at most 2.4 mm a side).
2. From the cube's centre, 224-voxel-wide patches are bent to follow the layers at 11 depths, 6 voxels apart.
3. Reader V3 and V4 read the 17 voxels around each patch, inward side first; their predictions are averaged.
4. Values in between those depths are interpolated, predictions go back to their 3D positions, and overlapping cubes are blended by weighted averaging.

The only input from outside the cube is the scroll's centre line, estimated from the scan by `centre_line.py`. Settings are the
same for every scroll. We trained no model.

## Install and run
    pip install -r requirements.txt
    git clone --depth 1 https://github.com/ScrollPrize/villa        # network code; or set VILLA=/path/to/villa
    sh get_weights.sh                                               # Reader V3 and V4; or set WEIGHTS=/path
    V=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr
    python scan.py --volume $V/0 --out ink.zarr --z 12943 13257 --y 4100 4348 --x 3984 4194

Leave out `--y` and `--x` to scan whole slices. The centre line is found from the scan itself unless `--centre` is given. If a run is
interrupted, repeat the same command with `--resume`. To split a scroll over several GPUs, give each one its own `--z` range, starting
and ending on multiples of 128, and its own `--out`. Both plain zarr v2 scans and the compressed `.vcd3d.zarr` scans work. Output is a half-resolution uint8 OME-Zarr: 0 = not read, else 1 + 254 * probability.

## Results
Accuracy against the team's sharper 2.4 um ink map of PHerc. 841 (AUC: 0.5 = chance, 1 = perfect):

| Area | Reader V3 on the published sheet | Cube Reader |
|---|---|---|
| Letter close-up, block scanned with no mesh (used for tuning) | 0.971 | 0.962 |
| Second sheet, 1024 x 1024 (V3 only) | 0.856 | 0.864 |
| Second sheet, four 256 x 256 areas, V3 only vs V3 + V4 | - | 0.827 vs 0.841 (mean) |

Agreement with Reader V3 on the published sheet, one text line each (V3 only, correlation):

| PHerc. 306B | PHerc. 1447 | PHerc. 343 |
|---|---|---|
| 0.944 | 0.927 | 0.931 |

PHerc. 1447 (top: Reader V3 on the published sheet; bottom: Cube Reader, V3 only):

![PHerc. 1447](figures/line_1447.png)

PHerc. 343 (same layout, V3 only):

![PHerc. 343](figures/line_0343.png)

Control: reading the back of the papyrus on purpose drops AUC on the second sheet from 0.911 (published sheet) to 0.543.

### Please read these limits
- The 2.4 um map is a model's output, not human ground truth. Line agreement compares two uses of one model; it is not accuracy.
- These areas were chosen because they contain ink. In three randomly drawn spots there was almost nothing to read: 2% ink in
  PHerc. 841 (AUC 0.662), near-blank papyrus in PHerc. 306B, and a window beyond the scanned region in PHerc. 1447.
- Apart from the block scan, a published mesh chose which cubes to run. It was never given to the method.
- The V3 + V4 average was adopted after checking the second sheet, so that row is no longer a fully independent test.
- Strokes still break where layers are crushed. Ink spreads roughly 8 voxels (0.07 mm) to each side of the sheet.
- Tested only on an Apple M4. CUDA is supported in the code but has not been run.

### Judged regions of the 3D Ink Prize
We also looked at 25 small spots in the reserved top third of the 13 eligible scrolls (two each, one in PHerc. 1545). None showed readable letters.

The scans rebuilt in December 2026 were checked too: 36 more spots in nine of the scrolls, also without readable letters.
On known lines in PHerc. 306B, 343 and 1447 the readers gave almost the same result on the rebuilt scans (correlation 0.96 to 0.98).

### Cube spacing
Mean AUC over four 256 x 256 areas of the second PHerc. 841 sheet, V3 + V4. Reading the published sheet directly gives 0.838 there.

| Cube spacing, depth step (voxels) | Relative work | AUC |
|---|---|---|
| 48, 3 (before December 25) | 1.00 | 0.842 |
| **56, 6 (used now)** | 0.41 | 0.841 |
| 64, 6 | 0.27 | 0.834 |
| 80, 6 | 0.17 | 0.833 |
| 96, 6 | 0.12 | 0.815 |

Single areas vary by about 0.03 between settings, so small differences mean little. The other results on this page, apart from the letter
close-up, were made with the earlier setting. An Apple M4 reads about 0.65 cubes a second, which is too slow for a whole scroll; use a GPU.

We also tried lowering ink that the back of the sheet shows too. It lowered AUC on one sheet and changed nothing on the other.

### Newer models
We tried swapping in Argus V3 (ruiconte, MIT) for Reader V3. Mean AUC over four 256 x 256 areas on each PHerc. 841 sheet:

| | Reader V3 | Argus V3 | Reader V3 + V4 (used) | Argus V3 + V4 |
|---|---|---|---|---|
| First sheet (used for tuning) | 0.873 | 0.875 | 0.878 | 0.879 |
| Second sheet | 0.827 | 0.817 | 0.841 | 0.828 |

It did not help, so we kept V3 + V4. Reader V5 is used in `peek.py` only.

## Training data
None of our own. The segments behind each reader are listed inside its checkpoint, under `config["datasets"]`.
[TRAINING_DATA.md](TRAINING_DATA.md) lists them with coordinates. Both readers list the same 99 entries, from PHerc. 139, 1667, Paris 4, 814, 9B, 500P2, 343P and 172. None of these is an eligible
scroll for the 3D Ink Prize, so none overlaps a reserved region.

## License
The code is MIT. The pictures in `figures/` are derived from Vesuvius Challenge scan data and are shared under CC BY-NC 4.0.

## Credits
Reader V3 and V4 (MIT) and Reader V5 (code MIT, weights CC BY-NC 4.0) by Domenico Russo. `vesuvius` library, ink maps and scans by the Vesuvius Challenge (scans CC BY-NC 4.0).

Scans: Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone,
Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales.
*Vesuvius Challenge - CT Scans of Herculaneum Papyri*. Vesuvius Challenge.

Ink detection directly in 3D is not a new idea: Ryan Chesler won a 2024 prize for it (github.com/ryanchesler/3d-ink-detection).
The code and this text were written with Claude, an AI assistant by Anthropic, directed by the submitter.
