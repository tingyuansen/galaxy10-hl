//! Leave-one-band-out Fourier models of spiral arms.
use crate::{
    features::{Frame, Scene},
    image::{Sample, blur},
    math::*,
};
use std::array::from_fn;
type Vector = [C; 8];
type Matrix = [Vector; 8];
type Modes = [[C; 7]; 48];
const L: usize = 4608;
const ZERO: C = C(0., 0.);
fn log_r(i: usize) -> f64 {
    0.14f64.ln() + 15f64.ln() * i as f64 / 47.
}
fn bump(x: f64, mu: f64, width: f64) -> f64 {
    (-0.5 * ((x - mu) / width).powi(2)).exp()
}
fn other(i: usize, b: usize) -> bool {
    i + 1 < 6 * b || i > 6 * b + 6
}
fn dot(a: &Vector, b: &Vector) -> C {
    a.iter().zip(b).map(|(&v, &u)| v * u).sum()
}

// The regularizer makes every pivot positive. Invert the eight-dimensional
// Hermitian normal matrix once for each template, mode and excluded band.
fn inverse(mut a: Matrix) -> Matrix {
    let mut inv = [[ZERO; 8]; 8];
    for i in 0..8 {
        inv[i][i] = C(1., 0.);
        a[i][i].0 += 1.5
    }
    for i in 0..8 {
        let scale = a[i][i].0;
        for k in 0..8 {
            a[i][k] = a[i][k] / scale;
            inv[i][k] = inv[i][k] / scale
        }
        for j in 0..8 {
            if j == i {
                continue;
            }
            let factor = a[j][i];
            for k in 0..8 {
                a[j][k] = a[j][k] - factor * a[i][k];
                inv[j][k] = inv[j][k] - factor * inv[i][k]
            }
        }
    }
    inv
}
pub struct Filters {
    design: Vec<[Vector; 48]>,
    inverse: Vec<Matrix>,
    waves: Vec<[C; 48]>,
    envelope: [f64; 48],
    bar: [f64; 48],
    smooth: [[f64; 48]; 48],
}
impl Filters {
    pub fn new() -> Self {
        let rates: Vec<_> = [1., -1.]
            .into_iter()
            .flat_map(|s| {
                [9f64, 12., 15., 18., 22., 27., 33., 41., 51.].map(|d| s / d.to_radians().tan())
            })
            .collect();
        let mut design = vec![];
        let mut inv = vec![];
        let mut waves = vec![];
        for k in 0..19 {
            for m in 0..7 {
                let phase: [C; 48] = from_fn(|i| {
                    if k > 0 {
                        C::phase(-rates[k - 1] * m as f64 * log_r(i))
                    } else {
                        ZERO
                    }
                });
                if k > 0 && (2..=4).contains(&m) {
                    waves.push(phase.map(|v| v.conj().single()))
                }
                let d: [Vector; 48] = from_fn(|i| {
                    from_fn(|j| {
                        if j < 5 {
                            C(
                                [1., 0., 0.75, 0., 0.3, 0., 0.][m]
                                    * bump(log_r(i), -1.9 + 2.55 * j as f64 / 4., 0.42),
                                0.,
                            )
                        } else {
                            phase[i]
                                * ([0., 0.32, 1., 0.85, 0.6, 0.45, 0.35][m]
                                    * bump(log_r(i), -1.4 + 1.55 * (j - 5) as f64 / 2., 0.56))
                        }
                    })
                });
                for b in 0..8 {
                    let mut a = [[ZERO; 8]; 8];
                    for i in 0..48 {
                        if other(i, b) {
                            for j in 0..8 {
                                for l in 0..8 {
                                    a[j][l] += d[i][j].conj() * d[i][l]
                                }
                            }
                        }
                    }
                    inv.push(inverse(a))
                }
                design.push(d);
            }
        }
        let smooth = from_fn(|i| {
            let mut row: [f64; 48] = from_fn(|j| {
                if other(j, i / 6) {
                    bump(log_r(j), log_r(i), 0.31)
                } else {
                    0.
                }
            });
            let total = row.iter().sum::<f64>();
            for v in &mut row {
                *v /= total
            }
            row
        });
        Self {
            design,
            inverse: inv,
            waves,
            smooth,
            envelope: from_fn(|i| bump(log_r(i), -0.35, 0.75)),
            bar: from_fn(|i| bump(log_r(i), -1.1, 0.48)),
        }
    }

    fn models(
        &self,
        c: &Modes,
        fft: &Fourier,
        base: &[f32],
        scale: &[f32],
        out: &mut [f32],
        t: &mut crate::Trace,
    ) -> [Vec<f32>; 2] {
        let mut winner = 0;
        let mut fitted = [[[ZERO; 7]; 48]; 2];
        for b in 0..8 {
            let mut baseline = [0.; 7];
            let mut best = 0.;
            for k in 0..19 {
                let mut score = if k == 0 { 0. } else { -0.25 };
                let mut extra = 0.;
                let mut beta = [[ZERO; 8]; 7];
                for m in 0..7 {
                    if k > 0 && m == 0 {
                        continue;
                    }
                    let t = 7 * k + m;
                    let mut rhs = [ZERO; 8];
                    for (i, row) in self.design[t].iter().enumerate() {
                        if other(i, b) {
                            let h = c[i][m];
                            for j in 0..8 {
                                rhs[j] += row[j].conj() * h
                            }
                        }
                    }
                    beta[m] = from_fn(|j| dot(&self.inverse[t * 8 + b][j], &rhs));
                    let gain = dot(&rhs.map(C::conj), &beta[m]).0;
                    if k == 0 {
                        baseline[m] = gain
                    } else {
                        score += gain - baseline[m];
                        if m == 3 {
                            extra = gain - baseline[m]
                        }
                    }
                }
                if k == 0 || score > best {
                    best = score;
                    if b == 6 {
                        winner = k;
                        out[1564] = extra as f32
                    }
                    for i in b * 6..b * 6 + 6 {
                        for m in 0..7 {
                            let v = if k > 0 && m == 0 {
                                fitted[0][i][0]
                            } else {
                                dot(&self.design[k * 7 + m][i], &beta[m]).single()
                            };
                            if k == 0 {
                                fitted[0][i][m] = v
                            }
                            fitted[1][i][m] = v;
                        }
                    }
                }
            }
        }
        t.record("gain", [winner as f32]);
        from_fn(|k| {
            (0..L)
                .map(|i| {
                    let coeff = &fitted[k][i / 96];
                    let mut value = coeff[0].0;
                    for m in 1..7 {
                        value += 2. * (coeff[m] * fft.table[m][i % 96]).0
                    }
                    (base[i] + scale[i] * value as f32).max(0.)
                })
                .collect()
        })
    }

    fn stationary(
        &self,
        coeff: &[Modes; 3],
        fft: &Fourier,
        out: &mut [f32],
        t: &mut crate::Trace,
    ) -> [Vec<f32>; 3] {
        let mut result = from_fn(|_| vec![0f32; L]);
        for b in 0..8 {
            let mut fixed = [ZERO; 3];
            let mut norm_bar = 1.;
            let mut norm = [1.; 4];
            for i in 0..48 {
                if other(i, b) {
                    for k in 0..3 {
                        fixed[k] += coeff[k][i][2] * self.bar[i]
                    }
                    norm_bar += self.bar[i].powi(2);
                    let e = self.envelope[i].powi(2);
                    norm[i / 16] += e;
                    norm[3] += e;
                }
            }
            fixed = fixed.map(|v| v / norm_bar);
            if b == 2 {
                out[2390] = fixed[1].abs() as f32
            }
            let mut best = -1.;
            let mut winner = (2, 0, ZERO, [0.; 3], 0.);
            for m in 2..=4 {
                for k in 0..18 {
                    let w = k * 3 + m - 2;
                    let mut fit = [[ZERO; 4]; 3];
                    let mut bar = [ZERO; 4];
                    for i in 0..48 {
                        if other(i, b) {
                            let wave = self.waves[w][i];
                            let zone = i / 16;
                            for ch in 0..3 {
                                let v = (coeff[ch][i][m] * wave).single() * self.envelope[i];
                                fit[ch][zone] += v;
                                fit[ch][3] += v
                            }
                            if m == 2 {
                                let v = wave * (self.bar[i] * self.envelope[i]);
                                bar[zone] += v;
                                bar[3] += v
                            }
                        }
                    }
                    let observed = median3(from_fn(|j| fit[0][j].abs() / norm[j]));
                    for ch in 0..3 {
                        for j in 0..4 {
                            fit[ch][j] = (fit[ch][j] - fixed[ch] * bar[j]) / norm[j]
                        }
                    }
                    let unit = fit[0][3] / (fit[0][3].abs() + 1e-7);
                    let proj = |ch: usize, j: usize| (fit[ch][j] * unit.conj()).0;
                    let support: [f64; 3] = from_fn(|ch| median3(from_fn(|j| proj(ch, j))).max(0.));
                    let strength = fit[0][3].abs().min(observed);
                    let score = strength.min(support[0])
                        * ((support[1].min(support[2]) + 0.025)
                            / (support[0].max(support[1]).max(support[2]) + 0.025))
                            .sqrt();
                    if score > best {
                        best = score;
                        winner = (
                            m,
                            w,
                            unit,
                            from_fn(|ch| proj(ch, 3).clamp(0., support[ch])),
                            proj(0, 2),
                        )
                    }
                }
            }
            let (m, w, unit, amp, outer) = winner;
            let allowed = best > 0.045;
            if b == 2 && t.active {
                t.record(
                    "mode",
                    [
                        m as f32,
                        (w / 3) as f32,
                        unit.arg() as f32,
                        allowed as u8 as f32,
                    ],
                );
                for ch in 0..2 {
                    t.record(
                        if ch == 0 { "bar0" } else { "bar1" },
                        (0..L).map(|i| {
                            (2. * (fixed[ch] * self.bar[i / 96] * fft.table[2][i % 96]).0) as f32
                        }),
                    );
                }
            }
            if b == 2 && allowed {
                out[2493] = outer as f32
            }
            for i in b * 6..b * 6 + 6 {
                let phase = unit * self.waves[w][i].conj();
                for ch in 0..3 {
                    let radial = (0..48)
                        .map(|j| coeff[ch][j][0].0 * self.smooth[i][j])
                        .sum::<f64>();
                    for j in 0..96 {
                        let stat = radial + 2. * (fixed[ch] * self.bar[i] * fft.table[2][j]).0;
                        let arm = if allowed {
                            2. * amp[ch] * self.envelope[i] * (phase * fft.table[m][j]).0
                        } else {
                            0.
                        };
                        result[ch][i * 96 + j] = stat as f32 + arm as f32;
                    }
                }
            }
        }
        result
    }

    pub fn patterns(
        &self,
        s: &Scene,
        f: &Frame,
        model: &[f32],
        fft: &Fourier,
        out: &mut [f32],
        t: &mut crate::Trace,
    ) -> (Vec<f32>, [Vec<f32>; 4]) {
        let radii: [f64; 48] = from_fn(|r| log_r(r).exp());
        let samples: Vec<Sample> = (0..L)
            .map(|i| {
                let t = fft.table[1][i % 96] * radii[i / 96];
                f.sample(t.0, t.1, f.q)
            })
            .collect();
        let polar = |src: &[f32]| samples.iter().map(|p| p.get(src)).collect::<Vec<_>>();
        let base = polar(model);
        let scale: Vec<_> = base.iter().map(|&v| 2. * s.noise + 0.18 * v).collect();
        let light = polar(&s.light);
        let red: Vec<_> = samples
            .iter()
            .enumerate()
            .map(|(i, p)| ((p.get(&s.rgb[0]) - p.get(&s.rgb[2])) / (scale[i] * 3.)).clamp(-3., 3.))
            .collect();
        let wide: [Vec<f32>; 3] = from_fn(|k| polar(&blur(&s.rgb[k], 5, 1.1)));
        let detail: [Vec<f32>; 3] = from_fn(|k| polar(&blur(&s.rgb[k], 2, 0.55)));
        let signals = [&light, &wide[0], &wide[2]];
        let coeff: [Modes; 3] = from_fn(|ch| {
            from_fn(|i| {
                let row: [f32; 96] = from_fn(|j| {
                    let p = i * 96 + j;
                    ((signals[ch][p] - base[p]) / scale[p]).clamp(-3., 3.)
                });
                from_fn(|m| fft.mode(&row, m))
            })
        });
        let [before, after] = self.models(&coeff[0], fft, &base, &scale, out, t);
        let mut residual = self.stationary(&coeff, fft, out, t);
        for ch in 0..3 {
            for i in 0..L {
                let model = (base[i] + scale[i] * residual[ch][i]).max(0.);
                residual[ch][i] = ((signals[ch][i] - model) / scale[i]).clamp(-6., 6.);
            }
        }
        for b in 0..8 {
            let mut excess = [0f32; 96];
            let mut side = [0f32; 96];
            let mut acc = [0f64; 64];
            for i in b * 6..b * 6 + 6 {
                let start = i * 96;
                let raw = |x: &[f32], j: usize| {
                    let p = start + j;
                    (light[p] - x[p]) / scale[p]
                };
                let z: [f32; 96] = from_fn(|j| raw(&after, j).clamp(-8., 8.));
                let a: [f32; 96] = from_fn(|j| raw(&before, j).clamp(-6., 6.));
                let c = z.map(|v| v.clamp(-6., 6.));
                let diff: [f32; 96] = from_fn(|j| a[j] - c[j]);
                for (k, row) in [&a, &c, &diff].into_iter().enumerate() {
                    for m in 1..7 {
                        let p = 1575 + k * 64 + b * 6 + m - 1;
                        out[p] += (fft.mode(row, m).norm() / 6.) as f32;
                    }
                }
                for j in 0..96 {
                    let opp = (j + 48) % 96;
                    let p = start + j;
                    let o = start + opp;
                    let gain = a[j] * a[j] - c[j] * c[j];
                    let odd = (a[j] - a[opp]).powi(2) - (c[j] - c[opp]).powi(2);
                    let u = z[j];
                    let v = z[opp];
                    let h = (u - v - 0.75).max(0.);
                    excess[j] += (u - 0.75).max(0.) / 6.;
                    side[j] += h / 6.;
                    let [l, r, blue] = &residual;
                    let delta = |q: usize| r[q] - blue[q];
                    let copies = [
                        blue[start + (j + 24) % 96],
                        blue[o],
                        blue[start + (j + 72) % 96],
                    ];
                    let vals = [
                        (gain > 0.25) as u8 as f32,
                        (gain < -0.25) as u8 as f32,
                        odd.max(0.),
                        (odd > 0.25) as u8 as f32,
                        (odd < -0.25) as u8 as f32,
                        u,
                        u.abs(),
                        (u - v).abs(),
                        (u + v).abs(),
                        (-u - 0.75).max(0.),
                        (u < -1.5) as u8 as f32,
                        red[p] * h,
                        l[p],
                        l[p].min(l[o]).max(0.),
                        (-r[p]).max(0.),
                        (r[p] - r[o]).powi(2),
                        (blue[p] - copies.iter().sum::<f32>() / 3.).abs(),
                        copies.into_iter().fold(blue[p], f32::min).max(0.),
                        delta(p).clamp(-6., 6.),
                        delta(p).min(delta(o)).clamp(0., 6.),
                        (-delta(p)).max(0.) * l[p].max(0.),
                    ];
                    for (k, v) in vals.into_iter().enumerate() {
                        acc[k] += v as f64
                    }
                }
                for ch in 0..4 {
                    let rgb = if ch < 2 { &wide } else { &detail };
                    let vals: [f32; 96] = from_fn(|j| {
                        let p = start + j;
                        let [r, g, b] = rgb;
                        let v = if ch % 2 == 0 {
                            r[p] - b[p]
                        } else {
                            g[p] - (r[p] + g[p] + b[p]) / 3.
                        };
                        (v / (base[p] + 6. * s.noise)).clamp(-2., 2.)
                    });
                    let mean = vals.iter().sum::<f32>() / 96.;
                    for j in 0..96 {
                        let k = 21 + ch * 4;
                        acc[k] += vals[j] as f64;
                        acc[k + 1] += (vals[j] - mean).powi(2) as f64;
                        acc[k + 2] += (vals[j] - vals[(j + 48) % 96]).abs() as f64;
                        acc[k + 3] += (vals[j] - vals[(j + 92) % 96]).abs() as f64;
                    }
                }
            }
            for (j, i) in [
                1799, 1807, 1823, 1847, 1855, 1863, 1879, 1887, 1895, 2013, 2029, 2161, 2848, 2896,
                2976, 2992, 3136, 3152, 3160, 3208, 3296,
            ]
            .into_iter()
            .enumerate()
            {
                out[i + b] = (acc[j] / 576.) as f32
            }
            for ch in 0..4 {
                for (j, idx) in [0, 16, 24, 32].into_iter().enumerate() {
                    out[2560 + ch * 72 + idx + b] = (acc[21 + ch * 4 + j] / 576.) as f32
                }
            }
            for m in 1..7 {
                out[1965 + b * 6 + m - 1] = fft.mode(&excess, m).abs() as f32;
                for k in 0..3 {
                    let j = 1575 + k * 64 + b * 6 + m - 1;
                    out[j] = out[j].sqrt()
                }
            }
            out[2139 + b] =
                (fft.mode(&side, 1).abs() * 96. / (side.iter().sum::<f32>() + 1.) as f64) as f32;
        }
        if t.active {
            t.record(
                "before",
                (0..L).map(|i| ((light[i] - before[i]) / scale[i]).clamp(-6., 6.)),
            );
            t.record("red", red);
            for (ch, v) in residual.into_iter().enumerate() {
                t.record(&format!("sym{ch}"), v)
            }
            for ch in 0..4 {
                let [r, g, b] = if ch < 2 { &wide } else { &detail };
                t.record(
                    &format!("color{ch}"),
                    (0..L).map(|i| {
                        let v = if ch % 2 == 0 {
                            r[i] - b[i]
                        } else {
                            g[i] - (r[i] + g[i] + b[i]) / 3.
                        };
                        (v / (base[i] + 6. * s.noise)).clamp(-2., 2.)
                    }),
                );
            }
        }
        let obs = (0..L)
            .map(|i| ((light[i] - base[i]) / scale[i]).clamp(-3., 3.))
            .collect();
        let fitted = (0..L).map(|i| (after[i] - base[i]) / scale[i]).collect();
        let arms = (0..L).map(|i| (after[i] - before[i]) / scale[i]).collect();
        let error = (0..L)
            .map(|i| ((light[i] - after[i]) / scale[i]).clamp(-8., 8.))
            .collect();
        (after, [obs, fitted, arms, error])
    }
}
