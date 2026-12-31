# Galaxy10 in Rust

[Open the interactive atlas](https://tingyuansen.github.io/galaxy10-hl/).
Choose an example or drop an image. **Live feed** repeatedly measures the six
examples with changing rotation and zoom. **Replay views** separates the
three real measurements of a single input. The class rows keep their catalogue
order. On small screens the arrow beside each heading opens the full controls.

The Rust library implements the fiducial model in the paper's
[page.py](https://github.com/tingyuansen/galaxy10-hl/blob/main/galaxy10/page.py).
It needs only the standard library. The browser runs the same code compiled
to WebAssembly. Plain JavaScript handles files, canvas drawings and worker
scheduling. All weights, examples and fonts are inside the HTML file. Image
data stays on the device.

## Run natively

From this directory with a current stable Rust toolchain, run

```sh
cargo test --offline
cargo build --release --offline
target/release/galaxy-hl < data/samples/8732.rgb
cat data/samples/*.rgb | target/release/galaxy-hl --features
```

Input is a stream of centered 256 × 256 RGB8 crops, 196,608 interleaved
bytes per frame, with no header. Use the browser to open PNG or JPEG files.
Each line of standard output contains 16 votes, nine conditional probabilities
and ten class probabilities. The sample above gives about 72.8% for barred
spiral, class 5. Diagnostics go to standard error. The CLI runs three views
in parallel by default. Use `--serial` when parallelizing over images
elsewhere. `--features` adds the mean scaled coordinates used by the final
classifier in [selection order](data/features.json) and three geometry arrays.
Each geometry array contains x, y, radius, axis ratio, angle in radians, noise,
peak, disk scale, bulge amplitude relative to peak, and relative fit error.
Positions and radius use the 128-pixel measurement frame. Each input is
released after use. The CLI performs no detection, deblending or file storage.

## Build the browser version

With Node.js and the Rust WebAssembly target installed, run

```sh
rustup target add wasm32-unknown-unknown
./build.sh
```

This creates `Galaxy10.html`. Inside the GitHub repository, `./build.sh --site`
also updates the single deployable file `docs/index.html`. The build uses
the host CPU for native code and SIMD128 for Wasm. Set
`NATIVE_FLAGS="-C target-cpu=generic"` for a more portable native build.
Recent browsers with WebAssembly SIMD, workers and OffscreenCanvas are
required. To serve and test locally, run

```sh
node tools/browser-test.mjs
cp Galaxy10.html target/preview/index.html
python3 -m http.server 8080 --bind 127.0.0.1 --directory target/preview
```

Open [the lab](http://127.0.0.1:8080/) or [the pixel and worker test](http://127.0.0.1:8080/test.html).
The test compares serial and pooled results on the six examples and checks
that all 256 diagram rasters change across inputs before applying the value
colors. The optional local server only serves static files.

## Read the code

* Start with [pitch.rs](src/pitch.rs). Each of 48 rings has 96 azimuths.
  The same function counts strong sign changes along rays and around rings.
  Its tests illustrate the difference at the seam.
* [image.rs](src/image.rs) implements the affine transforms, interpolation,
  Gaussian blur, packed binary morphology and connected regions.
  [features.rs](src/features.rs), [arms.rs](src/arms.rs) and
  [structure.rs](src/structure.rs) measure the light, disk, bulge, companions,
  spiral harmonics, color, bars, connected arcs and edge directions.
* [model.rs](src/model.rs) selects 256 of the reference's 5,496 slots,
  centers, scales, clips and compresses them and predicts votes. Reuse
  `Engine::default()` across images. `Engine::view` returns raw and scaled
  features for one transform. `Engine::classify` returns the averaged
  descriptor and prediction. [classes.rs](src/classes.rs) fits the last
  layer, including calibration, and combines nine questions into ten classes.
  To change the labels, set `engine.classifier = Classifier::fit(&rows, &labels)`
  using averaged descriptors and zero-based labels from 0 to 9.
* [bridge.rs](src/bridge.rs) and [worker.js](web/worker.js) implement the
  browser interface. With four or more reported hardware threads the worker
  tries three independent instances, then combines descriptors in view order.
  One instance handles all views on smaller devices. The atlas uses a separate
  worker and optional [trace fields](src/trace.rs).

Each feature is a scalar. The [drawings](web/atlas.js) illustrate the input
region or fitted pattern behind that scalar. They adapt the paper's figure
recipes to the current view, with local contrast ranges and simplified
annotations. Some measurements share an input field. The background and
border encode the mean signed, compressed deviation across views. During
playback the numbers update on each prediction and the diagrams refresh
asynchronously at a lower resolution. Pause for the full drawings. Setting
one feature to its mean reruns the vote and class models with that coordinate
zeroed in all views. Changes are in percentage points and indicate sensitivity.

## Validation

One warm run on an Apple M4 with Rust 1.101, Node 25.8, NumPy 2.3.5,
SciPy 1.16.3 and OpenCV 4.13.0. The same 2,068 held-out RGB inputs were
processed in the same order, following the 32 calibration examples.
Times are milliseconds per image for all three views, excluding file I/O,
initialization and drawing.

| Implementation | Median | 95th percentile | Median speedup |
| --- | ---: | ---: | ---: |
| Python / NumPy / OpenCV, one thread | 44.46 | 48.22 | 1.0× |
| Rust, one thread | 8.91 | 10.30 | 5.0× |
| Rust, concurrent views | 3.25 | 3.92 | 13.7× |
| Wasm in Node, one instance | 13.95 | 15.49 | 3.2× |

Python times include extraction and votes. Its final fit and predictions
cost a further 20.17 ms for the entire batch. Rust and Wasm cache the fit
and include prediction in each image time. Native initialization took about
12 ms. The UI time includes worker transfers and omits drawing. Its live
rate also depends on the display refresh, browser and machine.

| Absolute error against Python | Native mean | Native max | Wasm mean | Wasm max |
| --- | ---: | ---: | ---: | ---: |
| Selected features, per view | 4.00e-8 | 2.83e-3 | 4.08e-8 | 2.83e-3 |
| Scaled coordinates, per view | 7.10e-9 | 6.11e-4 | 8.42e-9 | 6.11e-4 |
| Votes, three-view average | 4.32e-8 | 6.72e-5 | 4.12e-8 | 6.72e-5 |
| Class probabilities | 2.94e-8 | 6.57e-5 | 2.67e-8 | 6.57e-5 |

Both targets agreed with Python on 2,068 of 2,068 top classes. This measures
implementation agreement. It says nothing about the fraction of true classes
correctly predicted. Of 1,588,224 selected feature values, 11 native and 10
Wasm errors exceeded 1e-4. The largest differences involved a thresholded
deficit region, arm fit thresholds and edge direction bins. Floating-point
order and hard thresholds can change individual pixels or bins.

To reproduce, install the original Python requirements and h5py, and supply
the [Galaxy10 DECaLS HDF5 file](https://zenodo.org/records/10845026).

```sh
GALAXY10_H5=/path/to/Galaxy10_DECals.h5 QUERIES=2068 ./verify.sh
python3 -B tools/centering.py
```

Set `PYTHON` for a particular interpreter. The default quick comparison uses
128 queries. Use `REUSE_REFERENCE=1 ./verify.sh` to reuse previously measured
Python inputs under `target/check`. The full check writes about 1.2 GB there.
It also refits on Rust's own measurements of the training examples. This
run agreed on every top class as well. The centering check uses six examples
and four directions. At an 8-pixel shift all 24 centers followed within
2 input pixels. At 32 pixels only five did. This small experiment is a
diagnostic for sensitivity to the crop.

## Data and credit

The supplied vote parameters are the original fitted classifier converted to
little-endian arrays. The final layer uses the first 32 training labels and
descriptors from a NumPy seed-0 permutation. The port covers fiducial
inference and final-layer refitting. The paper's training scripts for the
upstream parameters and larger models remain in the Python repository.
`tools/reference.py` can regenerate the bundled parameters and examples
with `EXPORT=1`. The other small conversion scripts provide the directions,
figure recipes and independent test fixtures.

Source algorithm and model © 2026 Yuan-Sen Ting, MIT.
The six RGB cutouts are from [Galaxy10 DECaLS](https://zenodo.org/records/10845026)
by Henry Leung et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The interface rotates, scales and measures them. Rethink Sans is bundled
under the [SIL Open Font License](web/fonts/rethink-LICENSE.txt).
