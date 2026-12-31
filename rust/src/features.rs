//! Coordinate frame, robust disk + bulge fit and the feature families in page.py.
use crate::Trace;
use crate::{arms::Filters, image::*, math::*, structure};
use std::array::from_fn;
const DISK: [f32; 5] = [0.15, 0.24, 0.36, 0.55, 0.85];
const BULGE: [f32; 4] = [0.04, 0.075, 0.14, 0.24];
pub struct Ellipse {
    pub r: f64,
    pub q: f64,
    pub e: C,
    pub shift: f64,
    pub pixels: Vec<usize>,
}
pub struct Scene {
    pub rgb: [Vec<f32>; 3],
    pub light: Vec<f32>,
    pub x: f64,
    pub y: f64,
    pub noise: f32,
    pub peak: f32,
}
impl Scene {
    fn new(img: &[u8], sky: &[usize]) -> Self {
        let rgb = resize(img, sky);
        let light = blur(&field(|i| (rgb[0][i] + rgb[1][i] + rgb[2][i]) / 3.), 3, 1.1);
        let mut best = 0;
        let mut high = -1.;
        for i in 0..N {
            let s = (light[i].max(0.) + 0.01) * (-dist(i) / 242.).exp();
            if s > high {
                best = i;
                high = s
            }
        }
        let (col, row) = xy(best);
        let (mut x, mut y, mut loss) = (col, row, f32::INFINITY);
        // Four half-pixel phases cover all 81 candidate patches.
        let mut patch = [[0f32; 29 * 29]; 4];
        for t in 0..4 {
            for j in 0..29 * 29 {
                patch[t][j] = Sample::at(
                    col + (j % 29) as f64 - 14. + (t % 2) as f64 / 2.,
                    row + (j / 29) as f64 - 14. + (t / 2) as f64 / 2.,
                )
                .get(&light)
                .max(0.)
            }
        }
        let window: [f32; 625] = from_fn(|i| {
            let a = (i % 25) as f32 - 12.;
            let b = (i / 25) as f32 - 12.;
            (-(a * a + b * b) / 90.).exp()
        });
        for j in 0..9 {
            for i in 0..9 {
                let src = &patch[j % 2 * 2 + i % 2];
                let first = j / 2 * 29 + i / 2;
                let (mut diff, mut norm) = (0f64, 0f64);
                for a in 0..625 {
                    let ix = a / 25 * 29 + a % 25;
                    let v = src[first + ix];
                    let opposite = src[first + 720 - ix];
                    norm += (window[a] * v) as f64;
                    diff += (window[a] * (v - opposite).abs()) as f64;
                }
                let dx = i as f64 / 2. - 2.;
                let dy = j as f64 / 2. - 2.;
                let l = (diff / (norm + 1.) + 0.001 * (dx * dx + dy * dy)) as f32;
                if l < loss {
                    loss = l;
                    x = col + dx;
                    y = row + dy;
                }
            }
        }
        let noise =
            1.4826 * median(&mut sky.iter().map(|&i| light[i].abs()).collect::<Vec<_>>()) + 0.5;
        let peak = light[best].max(1.);
        Self {
            rgb,
            light,
            x,
            y,
            peak,
            noise,
        }
    }
    pub fn ellipse(&self, f: f32, floor: f32) -> Ellipse {
        let limit = (f * self.peak).max(floor * self.noise);
        let mut closed = close(&self.light, limit);
        let seed = self.y.round_ties_even() as usize * 128 + self.x.round_ties_even() as usize;
        let mut pixels = vec![];
        let m = flood(&mut closed, 128, seed, &mut pixels, None);
        let xx = m.xx + 1. / 12.;
        let yy = m.yy + 1. / 12.;
        let diff = (xx - yy).hypot(2. * m.xy);
        let angle = (2. * m.xy).atan2(xx - yy);
        let r = (2. * (xx + yy + diff)).sqrt();
        let q = (2. * (xx + yy - diff)).max(0.).sqrt() / r;
        Ellipse {
            r,
            q,
            e: C::phase(angle) * (1. - q),
            shift: (m.x - self.x).hypot(m.y - self.y),
            pixels,
        }
    }
}
pub struct Frame {
    pub r: f64,
    pub q: f64,
    pub co: f64,
    pub si: f64,
    pub x: f64,
    pub y: f64,
}
impl Frame {
    pub fn sample(&self, u: f64, v: f64, ratio: f64) -> Sample {
        Sample::at(
            self.x + self.co * self.r * u - self.si * self.r * v * ratio,
            self.y + self.si * self.r * u + self.co * self.r * v * ratio,
        )
    }
    pub fn local(&self, i: usize) -> (f64, f64) {
        let (x, y) = xy(i);
        let (dx, dy) = ((x - self.x) / self.r, (y - self.y) / self.r);
        (dx * self.co + dy * self.si, dy * self.co - dx * self.si)
    }
}
pub struct Maps {
    pub geometry: [f32; 10],
    pub fields: Vec<Vec<f32>>,
}
const LEN: usize = 48 * 96;
pub struct Basis {
    pub uv: Vec<(f32, f32, f32)>,
    pub harmonic: Fourier,
    pub filters: Filters,
    pub twists: Vec<C>,
}
impl Basis {
    pub fn new() -> Self {
        let uv = (0..LEN)
            .map(|i| {
                let r = (0.025 + 1.575 * (i / 96) as f64 / 47.) as f32;
                let (s, c) = crate::angles::AZIMUTH[i % 96];
                (r * c, r * s, r)
            })
            .collect();
        let mut twists = vec![];
        for lo in [0, 14, 24] {
            let n = (48 - lo).min(28);
            for m in 1..=5 {
                for sign in [-1., 1.] {
                    for degree in [8f64, 11., 14., 18., 23., 29., 36., 45., 57.] {
                        let rate = sign * m as f64 / degree.to_radians().tan();
                        let wave: Vec<_> = (lo..lo + n)
                            .map(|i| C::phase(rate * (0.1f64.ln() + 14.5f64.ln() * i as f64 / 47.)))
                            .collect();
                        let mean = wave.iter().copied().sum::<C>() / n as f64;
                        let rms = (wave.iter().map(|&a| (a - mean).norm()).sum::<f64>() / n as f64)
                            .sqrt();
                        twists.extend(wave.into_iter().map(|a| (a - mean) / rms));
                    }
                }
            }
        }
        Self {
            uv,
            harmonic: Fourier::new(),
            filters: Filters::new(),
            twists,
        }
    }
}
fn radii(u: f32, v: f32, ratio: f32, blur: f32) -> f32 {
    (u * u + (v / ratio).powi(2) + blur * blur).sqrt() - blur
}
fn fit_disk(
    scene: &Scene,
    f: &Frame,
    qb: f64,
    basis: &Basis,
    out: &mut [f32],
    t: &mut Trace,
) -> Vec<f32> {
    let blur = (1.25 / f.r) as f32;
    let q = f.q as f32;
    let mut samples = Vec::with_capacity(LEN);
    let mut d = Vec::with_capacity(LEN);
    let mut b = Vec::with_capacity(LEN);
    for &(u, v, _) in &basis.uv {
        samples.push(f.sample(u as f64, v as f64, f.q).get(&scene.light));
        let rd = radii(u, v * q, q, blur);
        let rb = radii(u, v * q, qb as f32, blur);
        d.push(DISK.map(|s| (-rd / s).exp() as f64));
        b.push(BULGE.map(|s| (1. / (1. + rb / s).powi(2)) as f64));
    }
    let mut w = vec![0.; LEN];
    let mut z = vec![0.; LEN];
    let mut scale = vec![0.; 48];
    for (i, row) in samples.chunks_exact(96).enumerate() {
        let med = median(&mut row.to_vec());
        let s = 2. * scene.noise + 0.12 * med.max(0.);
        scale[i] = s as f64;
        for j in i * 96..(i + 1) * 96 {
            w[j] = ((basis.uv[j].2 + 0.1) / (s + 0.04 * scene.peak)) as f64;
            z[j] = samples[j].clamp(med - 2. * s, med + 2. * s) as f64;
        }
    }
    let mut best = (0, 0, 0., 0.);
    let mut error = 0.;
    for _ in 0..2 {
        let (mut dd, mut bb, mut db, mut dz, mut bz) =
            ([1e-8; 5], [1e-8; 4], [[0.; 4]; 5], [0.; 5], [0.; 4]);
        for k in 0..LEN {
            for i in 0..5 {
                let dw = w[k] * d[k][i];
                dd[i] += dw * d[k][i];
                dz[i] += dw * z[k];
                for j in 0..4 {
                    db[i][j] += dw * b[k][j]
                }
            }
            for j in 0..4 {
                let bw = w[k] * b[k][j];
                bb[j] += bw * b[k][j];
                bz[j] += bw * z[k]
            }
        }
        let mut max = f64::NEG_INFINITY;
        for i in 0..5 {
            for j in 0..4 {
                let det = (dd[i] * bb[j] - db[i][j].powi(2)).max(1e-10);
                let mut a = (dz[i] * bb[j] - bz[j] * db[i][j]) / det;
                let mut c = (bz[j] * dd[i] - dz[i] * db[i][j]) / det;
                if a < 0. || c < 0. {
                    a = (dz[i] / dd[i]).max(0.);
                    c = (bz[j] / bb[j]).max(0.);
                    if a * dz[i] > c * bz[j] {
                        c = 0.
                    } else {
                        a = 0.
                    }
                }
                let score = 2. * (a * dz[i] + c * bz[j])
                    - a * a * dd[i]
                    - c * c * bb[j]
                    - 2. * a * c * db[i][j];
                if score > max {
                    best = (i, j, a, c);
                    max = score
                }
            }
        }
        let (i, j, a, c) = best;
        error = 0.;
        for k in 0..LEN {
            let err = samples[k] as f64 - a * d[k][i] - c * b[k][j];
            error += err.abs();
            w[k] /= 1. + (err / (2. * scale[k / 96])).powi(2);
        }
    }
    let (i, j, a, c) = best;
    if t.active {
        t.record("fit", [qb as f32, DISK[i], BULGE[j], a as f32, c as f32]);
        t.record(
            "error",
            (0..LEN).map(|k| (samples[k] as f64 - a * d[k][i] - c * b[k][j]) as f32),
        );
        t.record(
            "disk",
            (0..N).map(|k| {
                let (u, v) = f.local(k);
                a as f32 * (-radii(u as f32, v as f32, q, blur) / DISK[i]).exp()
            }),
        );
    }
    out[3] = DISK[i];
    out[6] = (c / scene.peak as f64) as f32;
    out[9] = (error / LEN as f64 / scene.peak as f64) as f32;
    field(|k| {
        let (u, v) = f.local(k);
        let rd = radii(u as f32, v as f32, q, blur);
        let rb = radii(u as f32, v as f32, qb as f32, blur);
        a as f32 * (-rd / DISK[i]).exp() + c as f32 * (1. / (1. + rb / BULGE[j]).powi(2))
    })
}

fn radial(
    scene: &Scene,
    f: &Frame,
    basis: &Basis,
    z: &[f32],
    model: &[f32],
    out: &mut [f32],
    t: &mut Trace,
) {
    let color = field(|i| {
        ((scene.rgb[0][i] - scene.rgb[2][i]) / (model[i] + 4. * scene.noise)).clamp(-2., 2.)
    });
    if t.active {
        for (key, src) in [
            ("bright", scene.light.as_slice()),
            ("d", z),
            ("colour", &color),
        ] {
            t.record(
                key,
                basis
                    .uv
                    .iter()
                    .map(|&(u, v, _)| f.sample(u as f64, v as f64, f.q).get(src)),
            );
        }
    }
    let mut stats = [[0f64; 48]; 17];
    for i in 0..48 {
        let mut row = [0.; 96];
        for j in 0..96 {
            let (u, v, _) = basis.uv[i * 96 + j];
            let p = f.sample(u as f64, v as f64, f.q);
            let c = p.get(&color) as f64;
            let d = p.get(z) as f64;
            row[j] = d as f32;
            stats[0][i] += (p.get(&scene.light) / scene.peak) as f64 / 96.;
            stats[1][i] += c / 96.;
            stats[2][i] += c * c / 96.;
            stats[3][i] += d / 96.;
            stats[5][i] += d.max(0.) / 96.;
            stats[10][i] += c * d / 96.;
        }
        stats[2][i] = (stats[2][i] - stats[1][i].powi(2)).max(0.).sqrt();
        for j in 0..96 {
            stats[8][i] += (row[j] + row[(j + 48) % 96]).abs() as f64 / 192.;
            stats[9][i] += (row[j] - row[(j + 93) % 96]).abs() as f64 / 96.;
        }
        for m in 1..=16 {
            let p = basis.harmonic.mode(&row, m);
            if m <= 5 {
                stats[11 + m][i] = p.abs()
            } else {
                stats[11][i] += p.norm()
            }
        }
        stats[11][i] = stats[11][i].sqrt();
    }
    for (i, stat) in stats.iter().enumerate() {
        for (k, bin) in stat.chunks_exact(4).enumerate() {
            out[22 + i * 12 + k] = (bin.iter().sum::<f64>() / 4.) as f32;
            out[226 + i * 12 + k] = bin.iter().copied().fold(f64::NEG_INFINITY, f64::max) as f32;
        }
    }
    for (start, ratio, bands) in [(430, f.q, 3), (799, 1., 2)] {
        let mut coeff = [[C::default(); 48]; 5];
        for i in 0..48 {
            let r = 0.1f64 * 14.5f64.powf(i as f64 / 47.);
            let row: [f32; 96] = from_fn(|a| {
                let C(c, s) = basis.harmonic.table[1][a];
                f.sample(r * c, r * s, ratio).get(z)
            });
            for m in 0..5 {
                coeff[m][i] = basis.harmonic.mode(&row, m + 1)
            }
        }
        if t.active {
            t.record(
                if start == 430 { "wind0" } else { "wind1" },
                (0..LEN).map(|k| {
                    let r = 0.1f64 * 14.5f64.powf((k / 96) as f64 / 47.);
                    let C(c, s) = basis.harmonic.table[1][k % 96];
                    f.sample(r * c, r * s, ratio).get(z)
                }),
            );
        }
        let mut offset = 0;
        for (ix, lo) in [0, 14, 24].into_iter().take(bands).enumerate() {
            let n = (48 - lo).min(28);
            let slot = &mut out[start + ix * 123..][..123];
            let mut handed = [0.; 9];
            let mut total = [0.; 9];
            for m in 0..5 {
                let a = &coeff[m][lo..lo + n];
                let amp = a.iter().map(|v| v.abs()).sum::<f64>() / n as f64;
                let b = a.iter().copied().sum::<C>().abs() / n as f64;
                slot[m] = amp as f32;
                slot[m + 5] = b as f32;
                slot[m + 10] = (b / (amp + 0.01)) as f32;
                let mut waves = [0.; 18];
                for v in &mut waves {
                    *v = a
                        .iter()
                        .enumerate()
                        .map(|(i, &v)| v * basis.twists[offset + i])
                        .sum::<C>()
                        .abs()
                        / n as f64;
                    offset += n
                }
                for j in 0..9 {
                    let (p, n) = (waves[j], waves[j + 9]);
                    slot[15 + 9 * m + j] = p.max(n) as f32;
                    slot[60 + 9 * m + j] = (p - n).abs() as f32;
                    handed[j] += p - n;
                    total[j] += p + n;
                }
            }
            for j in 0..9 {
                slot[105 + j] = handed[j].abs() as f32;
                slot[114 + j] = (handed[j].abs() / (total[j] + 0.01)) as f32
            }
        }
    }
}

pub fn extract(img: &[u8], sky: &[usize], basis: &Basis, out: &mut [f32], t: &mut Trace) -> Maps {
    let s = Scene::new(img, sky);
    let [outer, mid, inner] = [0.055, 0.16, 0.46].map(|f| s.ellipse(f, 2.8));
    let r = outer.r.clamp(8., 51.);
    let angle = (outer.e + mid.e).arg() / 2.;
    let q = (0.6 * outer.q + 0.4 * mid.q).clamp(0.14, 1.);
    let qb = q.max((1. + inner.q) / 2.);
    let f = Frame {
        x: s.x,
        y: s.y,
        r,
        q,
        co: angle.cos(),
        si: angle.sin(),
    };
    for (i, v) in [
        (1, qb),
        (2, r),
        (11, outer.q),
        (14, mid.r / r),
        (17, mid.shift / r),
        (18, inner.r / r),
        (19, inner.q),
        (21, inner.shift / r),
    ] {
        out[i] = v as f32
    }
    out[8] = (s.peak / s.noise).ln_1p();
    if t.active {
        for (i, e) in [&outer, &mid, &inner].into_iter().enumerate() {
            let mut mask = vec![0.; N];
            let (mut x, mut y) = (0., 0.);
            for &k in &e.pixels {
                mask[k] = 1.;
                let (a, b) = xy(k);
                x += a;
                y += b
            }
            let n = e.pixels.len() as f64;
            t.record(
                &format!("ellipse{i}"),
                [e.r, e.q, e.e.arg() / 2., x / n, y / n].map(|v| v as f32),
            );
            t.record(&format!("mask{i}"), mask);
        }
    }
    let model = fit_disk(&s, &f, qb, basis, out, t);
    let z = field(|i| ((s.light[i] - model[i]) / (s.noise + 0.09 * model[i])).clamp(-8., 8.));
    radial(&s, &f, basis, &z, &model, out, t);
    let (arm, polar) = basis
        .filters
        .patterns(&s, &f, &model, &basis.harmonic, out, t);
    structure::companions(&s, &f, &model, &z, &arm, out, t);
    structure::measure(&s, out, t);
    let geometry = [
        s.x as f32,
        s.y as f32,
        r as f32,
        q as f32,
        angle as f32,
        s.noise,
        s.peak,
        out[3],
        out[6],
        out[9],
    ];
    let mut fields = vec![s.light, model, z];
    fields.extend(polar);
    Maps { geometry, fields }
}
