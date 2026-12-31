use crate::{
    Grid,
    features::{Frame, Scene},
    image::*,
    math::*,
    pitch,
};
use std::array::from_fn;
const DU: f64 = 0.05795323848724365;

pub fn companions(
    s: &Scene,
    f: &Frame,
    model: &[f32],
    z: &[f32],
    arm: &[f32],
    out: &mut [f32],
    t: &mut crate::Trace,
) {
    let mut remaining = if t.active { vec![0.; N] } else { vec![] };
    let mut point = [-1.; 2];
    let r = f.r;
    let flux = r * r * f.q + 1.;
    let d = field(|i| {
        let (x, y) = xy(i);
        (((x - s.x).powi(2) + (y - s.y).powi(2)).sqrt() / r) as f32
    });
    let mut positive = vec![false; N];
    let mut negative = vec![false; N];
    for i in 0..N {
        let (u, v) = f.local(i);
        let v = v / f.q;
        let rho = u * u + v * v;
        if !(0.01959999999999999..=4.41000000000001).contains(&rho) {
            continue;
        }
        let row = (0.5 * rho.ln() - 0.14f64.ln()) * 47. / 15f64.ln();
        if (0.0..=47.).contains(&row) {
            let angle = v.atan2(u) / STEP;
            let angle = if angle < 0. { angle + 96. } else { angle };
            let fit = Sample::polar(angle, row).get(arm);
            let res = (s.light[i] - fit) / (s.noise + 0.09 * fit);
            if t.active {
                remaining[i] = res
            }
            positive[i] = res > 3.2;
            negative[i] = res < -1.8;
        }
    }
    out[2244] = components(positive, 128, 4, None).len() as f32;
    out[2271] = components(negative, 128, 4, None).len() as f32;
    let turned = |i: usize| {
        let (x, y) = xy(i);
        let a = 2. * s.x - x;
        let b = 2. * s.y - y;
        if a >= 0. && b >= 0. && a < 128. && b < 128. {
            b as usize * 128 + a as usize
        } else {
            N
        }
    };
    for (j, values) in [
        z.to_vec(),
        field(|i| -z[i]),
        field(|i| z[i] - z.get(turned(i)).copied().unwrap_or(0.)),
    ]
    .iter()
    .enumerate()
    {
        for (k, t) in [1.8, 3.2].into_iter().enumerate() {
            let block = &mut out[1168 + 54 * j + 27 * k..][..27];
            let mask = (0..N)
                .map(|i| d[i] < 1.65 && d[i] > 0.07 && values[i] > t)
                .collect();
            let mut cs = components(mask, 128, 4, Some(values));
            cs.sort_by(|a, b| b.mass.total_cmp(&a.mass));
            block[0] = cs.len() as f32;
            block[1] = (cs.iter().map(|c| c.mass).sum::<f64>() / flux) as f32;
            for (slot, c) in block[2..26].chunks_exact_mut(8).zip(cs) {
                slot[0] = (c.mass / flux) as f32;
                slot[1] = (c.n / (r * r)) as f32;
                slot[3] = ((c.xx + c.yy + 1. / 6.).sqrt() / r) as f32
            }
        }
    }
    let blurred = blur(&s.light, 7, 1.6);
    let limit = (3.5 * s.noise).max(0.075 * s.peak);
    let mut high = 0.;
    for i in 0..N {
        if d[i] <= (5. / r).max(0.18) as f32 || d[i] >= 1.75 || z[i] <= 1. || blurred[i] <= limit {
            continue;
        }
        let score = blurred[i] / (1. + d[i] * d[i]);
        if score <= high {
            continue;
        }
        let (x, y) = (i % 128, i / 128);
        if (y.saturating_sub(3)..=(y + 3).min(127)).all(|yy| {
            (x.saturating_sub(3)..=(x + 3).min(127)).all(|xx| blurred[yy * 128 + xx] <= blurred[i])
        }) {
            point = [x as f32, y as f32];
            high = score;
            out[1334] = model[i] / s.peak;
            out[1336] = s.light.get(turned(i)).copied().unwrap_or(0.) / s.peak;
        }
    }
    if t.active {
        t.record("remaining", remaining);
        t.record("companion", point);
        t.record("blurred", blurred);
        t.record(
            "opposite",
            (0..N).map(|i| z.get(turned(i)).copied().unwrap_or(0.)),
        );
    }
}

fn contrast<F: Fn(usize, usize) -> f32>(f: F, noise: f32) -> Grid {
    from_fn(|i| {
        let mut row: [f32; 96] = from_fn(|j| f(i, j));
        let m = median(&mut row.clone());
        let den = noise.max(0.08 * m.abs());
        for x in &mut row {
            *x = (*x - m) / den
        }
        row
    })
}
// Flood the cylinder once. Unwrapped column coordinates distinguish a seam
// crossing from an annulus that winds all the way around (no isolated arc).
fn arcs(x: &Grid, t: f32, out: &mut [f32]) {
    let mut keep = Vec::new();
    let mut stack = Vec::new();
    let mut col = vec![i32::MIN; 4608];
    // The original keep-mask includes label 0 if both outer columns are
    // entirely foreground. In this rare case its statistics span all five tiles.
    let include_bg = x.iter().all(|r| r[0] > t && r[95] > t);
    for seed in 0..4608 + include_bg as usize {
        let background = seed == 4608;
        if background {
            stack.clear();
            for y in 0..48 {
                for a in 0..480 {
                    if x[y][a % 96] <= t {
                        stack.push(y * 480 + a)
                    }
                }
            }
        } else {
            if col[seed] != i32::MIN || x[seed / 96][seed % 96] <= t {
                continue;
            }
            stack.clear();
            stack.push(seed);
            col[seed] = (seed % 96) as i32;
        }
        let (mut l, mut h, mut top, mut bot) = (1000, -1000, 48, 0);
        let (mut sx, mut sy, mut sxx, mut syy, mut sxy) = (0f64, 0f64, 0f64, 0f64, 0f64);
        let mut at = 0;
        let mut cycle = false;
        while at < stack.len() {
            let i = stack[at];
            at += 1;
            let (y, a) = if background {
                (i / 480, (i % 480) as i32)
            } else {
                (i / 96, col[i])
            };
            l = l.min(a);
            h = h.max(a);
            top = top.min(y);
            bot = bot.max(y);
            sx += a as f64;
            sy += y as f64;
            sxx += (a * a) as f64;
            syy += (y * y) as f64;
            sxy += a as f64 * y as f64;
            if background {
                continue;
            }
            for yy in y.saturating_sub(1)..=(y + 1).min(47) {
                for aa in a - 1..=a + 1 {
                    let xx = aa.rem_euclid(96) as usize;
                    let j = yy * 96 + xx;
                    if x[yy][xx] <= t {
                        continue;
                    }
                    if col[j] == i32::MIN {
                        col[j] = aa;
                        stack.push(j)
                    } else if col[j] != aa {
                        cycle = true
                    }
                }
            }
        }
        if cycle || stack.len() < 9 {
            continue;
        }
        let n = stack.len() as f64;
        let u = sx / n;
        let y = sy / n;
        let shift = 192 - 96 * (u / 96.).floor() as i32;
        if l + shift <= 0 || h + shift >= 479 {
            continue;
        }
        let du = (syy - sy * y) * DU * DU;
        let dv = (sxx - sx * u) * STEP * STEP;
        let cross = (sxy - sx * y) * DU * STEP;
        let slope = (cross / (du + 1e-6)).abs();
        let align = cross.abs() / (du * dv + 1e-9).sqrt();
        let span = (bot + 1 - top) as f64 * DU;
        let arc = (h + 1 - l) as f64 * STEP;
        let size = n / 4608.;
        let radial = span * (-arc).exp() * ((34. - y) / 18.).clamp(0., 1.);
        let angle = u * STEP;
        let mut paired = 0f64;
        for &(a, b, c) in &keep {
            let pair = (0.5 - 0.5 * f64::cos(angle - a)).powi(4) * (-f64::abs(y - b) / 6.).exp();
            paired = paired.max(pair * radial.min(c))
        }
        keep.push((angle, y, radial));
        out[1] = out[1].max(paired as f32);
        out[2] = out[2].max(radial as f32);
        out[3] += 1.;
        out[4] += size as f32;
        out[5] = out[5].max(size as f32);
        for (i, v) in [
            (7, span),
            (9, arc),
            (11, align * arc.min(slope * span)),
            (12, align),
            (14, slope.atan()),
            (15, span.atan2(arc)),
            (16, y),
            (17, size / (span * arc)),
            (18, (arc - span).abs()),
        ] {
            out[i] += (size * v) as f32;
        }
    }
    let den = out[4] + 1e-9;
    for x in &mut out[6..] {
        *x /= den
    }
}
fn edges(z: &Grid, s: usize, out: &mut [f32]) {
    let mut hist = [[0f64; 48]; 3];
    for i in s..48 - s {
        let mut mag = [0.; 96];
        let mut sign = [0.; 96];
        let mut bins = [0; 96];
        for j in 0..96 {
            let dr = (z[i + s][j] - z[i - s][j]) / (2. * s as f32 * DU as f32);
            let da = (z[i][(j + s) % 96] - z[i][(j + 96 - s) % 96]) / (2. * s as f32 * STEP as f32);
            mag[j] = (dr * dr + da * da).sqrt() as f64;
            sign[j] = if dr * da == 0. {
                0.
            } else {
                (-dr * da).signum() as f64
            };
            bins[j] = (i / 8) * 8 + orientation(dr.abs() as f64, da.abs() as f64);
        }
        for j in 0..96 {
            let b = bins[j];
            let opp = (j + 48) % 96;
            hist[0][b] += mag[j];
            hist[1][b] += mag[j] * sign[j];
            if sign[j] * sign[opp] > 0. {
                hist[2][b] += mag[j].min(mag[opp])
            }
        }
    }
    let mut net = [0.; 8];
    for i in 0..6 {
        let norm = hist[0][i * 8..i * 8 + 8].iter().sum::<f64>() + 96.;
        let mut row = 0.;
        for j in 0..8 {
            let ix = i * 8 + j;
            for k in 0..3 {
                hist[k][ix] /= norm;
                out[48 * k + ix] = hist[k][ix].abs() as f32
            }
            row += hist[1][ix];
            net[j] += hist[1][ix];
            if i > 0 {
                out[157 + i] += (hist[1][ix] - hist[1][ix - 8]).abs() as f32 / 8.
            }
        }
        out[152 + i] = row.abs() as f32;
    }
    for j in 0..8 {
        out[144 + j] = net[j].abs() as f32
    }
}

fn bar_moments(mask: &[usize], red: &[f32], f: &Frame, out: &mut [f32], t: &mut crate::Trace) {
    let mut layers = if t.active { vec![-1.; N] } else { vec![] };
    if mask.len() < 64 {
        t.record("layers", layers);
        t.record("moments", [0.; 32]);
        t.record("barCut", [0.; 3]);
        return;
    }
    let mut vals: Vec<_> = mask.iter().map(|&i| red[i]).collect();
    vals.sort_unstable_by(f32::total_cmp);
    let cuts: [f64; 15] = from_fn(|j| {
        let index = (1. - 0.01 * 100f64.powf((j + 1) as f64 / 16.)) * (vals.len() - 1) as f64;
        let k = index as usize;
        vals[k] as f64 + index.fract() * (vals[k + 1] as f64 - vals[k] as f64)
    });
    let mut moment = [C::default(); 16];
    let mut power = [0.; 16];
    let mut n = [0.; 16];
    for &i in mask {
        let b = cuts.partition_point(|&v| v > red[i] as f64);
        if t.active {
            layers[i] = b as f32
        }
        let (u, v) = f.local(i);
        let w = C(u * f.r, v * f.r / f.q);
        moment[b] += w * w;
        power[b] += w.norm();
        n[b] += 1.;
    }
    for i in 0..16 {
        moment[i] = moment[i] / (power[i] + 1.)
    }
    if t.active {
        t.record("layers", layers);
        t.record(
            "moments",
            (0..16).flat_map(|i| {
                [
                    (moment[i].arg() / 2.) as f32,
                    (power[i] / (n[i] + 1.)).sqrt() as f32,
                ]
            }),
        );
    }
    let mut cut = [0.; 3];
    for stop in 3..14 {
        let v = &moment[stop / 3..=stop];
        let vector = v.iter().copied().sum::<C>() / v.len() as f64;
        let outside = (moment[stop + 1] + moment[stop + 2]) * 0.5;
        let drop = v.iter().map(|v| v.abs()).sum::<f64>() / v.len() as f64 - outside.abs();
        let pen = 1. - (1. - f.q) * (1. - vector.0 / (vector.abs() + 1e-5)) / 2.;
        out[3394] += (vector - outside).abs() as f32 / 11.;
        if power[stop] / (n[stop] + 1.) >= 16. {
            let score = (vector.abs() * drop.max(0.) * pen) as f32;
            if score > out[3376] {
                out[3376] = score;
                cut = [
                    stop as f32,
                    (vector.arg() / 2.) as f32,
                    (outside.arg() / 2.) as f32,
                ]
            }
        }
    }
    t.record("barCut", cut);
}
fn bar(rows: &[[[f32; 3]; 96]], noise: f32, slots: &mut [f32]) {
    let mut prefix = vec![[[0f32; 3]; 96]; 34];
    for r in 0..33 {
        for j in 0..96 {
            for ch in 0..3 {
                let a = rows[r][j][ch];
                let val = |d: usize| {
                    let b = (rows[r][(j + d) % 96][ch] + rows[r][(j + 96 - d) % 96][ch]) / 2.;
                    (a - b) / (a.max(0.) + b.max(0.) + 4. * noise)
                };
                prefix[r + 1][j][ch] = prefix[r][j][ch] + (val(7) + val(14)) / 2.;
            }
        }
    }
    let mut best = -1.;
    let mut index = 0;
    for e in 6..22 {
        let mut mx = [0f64; 3];
        let mut line_max = [f64::NEG_INFINITY; 3];
        for a in 0..48 {
            for ch in 0..3 {
                let pair = |j: usize| {
                    let mean = |lo: usize, hi: usize| {
                        (prefix[hi][j][ch] as f64 - prefix[lo][j][ch] as f64) / (hi - lo) as f64
                    };
                    let inner = mean(e / 3, e);
                    (inner, inner - mean(e + 1, e + 1 + e / 2))
                };
                let (v, d) = pair(a);
                let (w, h) = pair(a + 48);
                let line = v.min(w);
                let bar = line.max(0.) * d.min(h).max(0.);
                if ch == 0 && bar > best {
                    best = bar;
                    index = a
                }
                mx[ch] = mx[ch].max(bar);
                line_max[ch] = line_max[ch].max(line);
            }
        }
        for ch in 0..3 {
            slots[ch * 34 + 18 + (e - 6) / 2] += mx[ch] as f32 / 2.;
            slots[ch * 34 + 26 + (e - 6) / 2] += line_max[ch] as f32 / 2.
        }
    }
    for j in [index, index + 48] {
        slots[8] += (prefix[6][j][0] - prefix[3][j][0]) / 6.
    }
}
pub fn measure(s: &Scene, out: &mut [f32], t: &mut crate::Trace) {
    let outer = s.ellipse(0.055, 2.5);
    let inner = s.ellipse(0.13, 2.5);
    let angle = (outer.e + inner.e).arg() / 2.;
    let f = Frame {
        x: s.x,
        y: s.y,
        r: outer.r.clamp(9., 50.),
        q: ((2. * outer.q + inner.q) / 3.).clamp(0.34, 1.),
        co: angle.cos(),
        si: angle.sin(),
    };
    let red = blur(&s.rgb[0], 2, 0.95);
    let blue = blur(&s.rgb[2], 2, 0.95);
    bar_moments(&outer.pixels, &red, &f, out, t);
    t.record("frame", [f.r as f32, f.q as f32, angle as f32]);
    let trig = crate::angles::AZIMUTH;
    for (g, ratio) in [f.q, 1.].into_iter().enumerate() {
        let rows: Vec<[[f32; 3]; 96]> = (0..129)
            .map(|i| {
                let rr = f.r as f32
                    * if i < 33 {
                        (i + 1) as f32 / 32.
                    } else {
                        let (a, b, k) = if i < 81 {
                            (0.13f64, 1.21, i - 33)
                        } else {
                            (0.105, 1.6, i - 81)
                        };
                        (a * (b / a).powf(k as f64 / 47.)) as f32
                    };
                from_fn(|j| {
                    let u = (rr * trig[j].1) as f64;
                    let v = (rr * trig[j].0 * ratio as f32) as f64;
                    let p = Sample::at(s.x + f.co * u - f.si * v, s.y + f.si * u + f.co * v);
                    [p.get(&s.light), p.get(&red), p.get(&blue)]
                })
            })
            .collect();
        if t.active {
            for (key, chunk) in [
                ("slit", &rows[..33]),
                ("pitch", &rows[33..81]),
                ("turn", &rows[81..]),
            ] {
                for ch in 0..3 {
                    t.record(
                        &format!("{key}{g}{ch}"),
                        chunk.iter().flat_map(|row| row.iter().map(|x| x[ch])),
                    )
                }
            }
        }
        bar(&rows, s.noise, &mut out[3396 + 102 * g..][..102]);
        for ch in [0, 2] {
            let b = contrast(|i, j| rows[33 + i][j][ch], s.noise);
            let start = 3600 + 144 * g + 36 * ch;
            out[start..start + 72].copy_from_slice(&pitch(&b))
        }
        for ch in 0..2 {
            let mut b = contrast(|i, j| rows[81 + i][j][ch], 2. * s.noise);
            for (k, t) in [0.35, 0.7, 1.4, 2.8].into_iter().enumerate() {
                arcs(&b, t, &mut out[3888 + 152 * g + 76 * ch + 19 * k..][..19])
            }
            if ch == 0 {
                for x in b.iter_mut().flatten() {
                    *x = crate::math::stretch(*x)
                }
                for (k, step) in [1, 3].into_iter().enumerate() {
                    edges(&b, step, &mut out[4192 + 652 * g + 163 * k..][..163])
                }
            }
        }
        if g == 1 {
            let mut b = contrast(|i, j| rows[81 + i][j][2] - rows[81 + i][j][1], 2. * s.noise);
            for x in b.iter_mut().flatten() {
                *x = crate::math::stretch(*x)
            }
            edges(&b, 3, &mut out[5333..]);
        }
    }
}

// Slopes at the midpoints between the two adjacent f32 angles straddling
// each bin threshold (floor of float32(atan2(a,r))*16 / float32(pi)).
// Computing slopes in f64 avoids false bin changes from rounding the ratio.
#[inline(always)]
fn orientation(r: f64, a: f64) -> usize {
    if a == 0. {
        return 0;
    }
    if a >= 0.9999999841067453 * r {
        if a >= 2.4142131757242193 * r {
            if a >= 5.027340105530063 * r { 7 } else { 6 }
        } else if a >= 1.4966056097903309 * r {
            5
        } else {
            4
        }
    } else if a >= 0.41421355771806845 * r {
        if a >= 0.668178596967464 * r { 3 } else { 2 }
    } else if a >= 0.19891236531439685 * r {
        1
    } else {
        0
    }
}
