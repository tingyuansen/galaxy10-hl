//! Label-dependent third layer. All cross-validation and solves happen at fit time.
use crate::Descriptor;
use std::array::from_fn;
// -1 = yes, 1 = no, 0 = outside this branch.
pub const TREE: [[i8; 10]; 9] = [
    [-1, -1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, -1, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, -1, -1, -1, 1, 1, 1, 1, 1],
    [0, 0, 1, 1, -1, 0, 0, 0, 0, 0],
    [0, 0, -1, 1, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 1, 1, 1, -1, -1],
    [0, 0, 0, 0, 0, 0, 0, 0, 1, -1],
    [0, 0, 0, 0, 0, -1, 1, 1, 0, 0],
    [0, 0, 0, 0, 0, 0, -1, 1, 0, 0],
];
fn contrasts(x: &Descriptor) -> [f64; 9] {
    let s = x.votes;
    from_fn(|j| {
        let a = s[[1, 2, 3, 7, 5, 8, 10, 12, 14][j]] + if j == 0 { s[2] } else { 0. };
        let b = s[[0, 1, 4, 5, 6, 9, 11, 13, 15][j]] + if j == 3 { s[6] } else { 0. };
        if a + b > 0. { (a - b) / (a + b) } else { 0. }
    })
}
fn softplus(x: f64) -> f64 {
    x.max(0.) + (-x.abs()).exp().ln_1p()
}
fn logsum(values: &[f64]) -> f64 {
    let m = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    m + values.iter().map(|v| (v - m).exp()).sum::<f64>().ln()
}
fn tree_log(p: &[f64; 9], label: usize, t: f64) -> f64 {
    -(0..9)
        .filter(|&j| TREE[j][label] != 0)
        .map(|j| softplus(p[j] * t * TREE[j][label] as f64))
        .sum::<f64>()
}
// Cholesky solve on just the rows that reach a particular question.
fn regress<const D: usize>(
    kernel: &[Vec<f64>],
    indices: &[usize],
    mut y: Vec<[f64; D]>,
) -> Vec<[f64; D]> {
    let n = indices.len();
    let mut l = vec![0.; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut v = kernel[indices[i]][indices[j]];
            for k in 0..j {
                v -= l[i * n + k] * l[j * n + k]
            }
            l[i * n + j] = if i == j { v.sqrt() } else { v / l[j * n + j] };
        }
        for j in 0..i {
            for k in 0..D {
                y[i][k] -= l[i * n + j] * y[j][k]
            }
        }
        for k in 0..D {
            y[i][k] /= l[i * n + i]
        }
    }
    for i in (0..n).rev() {
        for j in i + 1..n {
            for k in 0..D {
                y[i][k] -= l[j * n + i] * y[j][k]
            }
        }
        for k in 0..D {
            y[i][k] /= l[i * n + i]
        }
    }
    y
}
struct Scores {
    ten: [f64; 10],
    nine: [f64; 9],
    first: [f64; 9],
}
struct Regression {
    mean: [f64; 10],
    beta: Vec<[f64; 19]>,
    center: [f64; 9],
    width: [f64; 9],
    used: [bool; 9],
}
impl Regression {
    fn new(k: &[Vec<f64>], c: &[[f64; 9]], y: &[usize], rows: &[usize]) -> Self {
        let mut model = Self {
            mean: [0.; 10],
            beta: vec![[0.; 19]; k.len()],
            center: [0.; 9],
            width: [0.; 9],
            used: [false; 9],
        };
        for &i in rows {
            model.mean[y[i]] += 1. / rows.len() as f64
        }
        let target: Vec<[f64; 10]> = rows
            .iter()
            .map(|&i| from_fn(|a| ((y[i] == a) as u8 as f64) - model.mean[a]))
            .collect();
        for (&i, coef) in rows.iter().zip(regress(k, rows, target)) {
            model.beta[i][..10].copy_from_slice(&coef)
        }
        for j in 0..9 {
            let side = |i: usize| TREE[j][y[i]];
            model.used[j] = (0..y.len()).any(|i| side(i) != 0);
            let idx: Vec<_> = rows.iter().copied().filter(|&i| side(i) != 0).collect();
            let (mut a, mut b, mut u, mut v) = (0.5, -0.5, 1, 1);
            for &i in &idx {
                if side(i) < 0 {
                    a += c[i][j];
                    u += 1
                } else {
                    b += c[i][j];
                    v += 1
                }
            }
            a /= u as f64;
            b /= v as f64;
            model.center[j] = (a + b) * 0.5;
            model.width[j] = ((a - b) * 0.5).max(0.18);
            if u > 1 && v > 1 {
                let target = idx
                    .iter()
                    .map(|&i| [-(side(i) as f64) - model.prior(j, c[i][j])])
                    .collect();
                for (&i, coef) in idx.iter().zip(regress(k, &idx, target)) {
                    model.beta[i][10 + j] = coef[0]
                }
            }
        }
        model
    }
    fn prior(&self, j: usize, c: f64) -> f64 {
        ((c - self.center[j]) / self.width[j]).tanh()
    }
    fn score(&self, k: &[f64], c: &[f64; 9]) -> Scores {
        let first = from_fn(|j| self.prior(j, c[j]));
        let mut nine = from_fn(|j| if self.used[j] { first[j] } else { 0. });
        let mut ten = self.mean;
        for (&w, row) in k.iter().zip(&self.beta) {
            for i in 0..10 {
                ten[i] += w * row[i]
            }
            for j in 0..9 {
                nine[j] += w * row[10 + j]
            }
        }
        Scores { ten, nine, first }
    }
}
struct Learned {
    train: Vec<Descriptor>,
    weights: Descriptor,
    reg: Regression,
    t: f64,
    u: f64,
}
fn invvar<const D: usize>(x: &[Descriptor], get: impl Fn(&Descriptor) -> &[f64; D]) -> [f64; D] {
    from_fn(|i| {
        let mean = x.iter().map(|row| get(row)[i]).sum::<f64>() / x.len() as f64;
        let var = x
            .iter()
            .map(|row| (get(row)[i] - mean).powi(2))
            .sum::<f64>()
            / x.len() as f64;
        -0.5 / (D as f64 * var.max(1e-12))
    })
}
fn kernel(a: &Descriptor, b: &Descriptor, w: &Descriptor) -> f64 {
    let gaussian = |a: &[f64], b: &[f64], w: &[f64]| {
        a.iter()
            .zip(b)
            .zip(w)
            .map(|((&u, &v), &s)| s * (u - v).powi(2))
            .sum::<f64>()
            .exp()
    };
    0.75 * gaussian(&a.votes, &b.votes, &w.votes) + 0.25 * gaussian(&a.z, &b.z, &w.z)
}
impl Learned {
    fn new(x: &[Descriptor], y: &[usize]) -> Self {
        let weights = Descriptor {
            votes: invvar(x, |r| &r.votes),
            z: invvar(x, |r| &r.z),
        };
        let n = x.len();
        let c: Vec<_> = x.iter().map(contrasts).collect();
        let mut k = vec![vec![0.; n]; n];
        for i in 0..n {
            k[i][i] = 1.1;
            for j in 0..i {
                k[i][j] = kernel(&x[i], &x[j], &weights);
                k[j][i] = k[i][j]
            }
        }
        let rows: Vec<_> = (0..n).collect();
        let reg = Regression::new(&k, &c, y, &rows);
        let mut scores = vec![];
        for fold in 0..5 {
            let (train, hold): (Vec<_>, Vec<_>) = rows.iter().copied().partition(|i| i % 5 != fold);
            if hold.is_empty() {
                continue;
            }
            let fit = Regression::new(&k, &c, y, &train);
            for i in hold {
                scores.push((y[i], fit.score(&k[i], &c[i])))
            }
        }
        let (mut ten, mut nine) = ((f64::INFINITY, 1.), (f64::INFINITY, 1.));
        for step in 0..=32 {
            let t = 2f64.powf(step as f64 / 4. - 2.);
            let mut a = 0.;
            let mut b = 0.;
            for (label, s) in &scores {
                a += logsum(&s.ten.map(|v| v * t)) - s.ten[*label] * t;
                b -= tree_log(&s.nine, *label, t)
            }
            if a < ten.0 {
                ten = (a, t)
            }
            if b < nine.0 {
                nine = (b, t)
            }
        }
        Self {
            train: x.to_vec(),
            weights,
            reg,
            t: ten.1,
            u: nine.1,
        }
    }
    fn odds(&self, x: &Descriptor) -> ([f64; 9], [f64; 9]) {
        let k: Vec<_> = self
            .train
            .iter()
            .map(|row| kernel(x, row, &self.weights))
            .collect();
        let s = self.reg.score(&k, &contrasts(x));
        let term: [f64; 10] = from_fn(|i| (s.ten[i] * self.t + tree_log(&s.nine, i, self.u)) / 2.);
        let odds = from_fn(|j| {
            let sum = |side| {
                let mut a = [0.; 10];
                let mut n = 0;
                for i in 0..10 {
                    if TREE[j][i] == side {
                        a[n] = term[i];
                        n += 1
                    }
                }
                logsum(&a[..n])
            };
            sum(-1) - sum(1)
        });
        (odds, s.first)
    }
}
fn logit(odds: f64, prior: f64, k: usize) -> f64 {
    let mix = (k % 6) as f64 / 5.;
    odds * (1. - mix) + prior * mix * [1., 2., 3., 4., 6., 8.][k / 6]
}
pub struct Classifier {
    model: Learned,
    weights: [[f64; 36]; 9],
}
#[derive(Debug)]
pub struct Prediction {
    pub questions: [f64; 9],
    pub probabilities: [f64; 10],
}
impl Classifier {
    pub fn fit(x: &[Descriptor], labels: &[usize]) -> Self {
        assert!(x.len() == labels.len() && x.len() >= 4 && labels.iter().all(|&y| y < 10));
        let n = x.len();
        let half = n.div_ceil(2);
        let mut weights = [[0.; 36]; 9];
        for (train, hold) in [(half..n, 0..half), (0..half, half..n)] {
            let model = Learned::new(&x[train.clone()], &labels[train]);
            for i in hold {
                let (odds, prior) = model.odds(&x[i]);
                for j in 0..9 {
                    let side = TREE[j][labels[i]] as f64;
                    if side != 0. {
                        for k in 0..36 {
                            weights[j][k] -= softplus(side * logit(odds[j], prior[j], k))
                        }
                    }
                }
            }
        }
        for row in &mut weights {
            let norm = logsum(row);
            for v in row {
                *v = (*v - norm).exp()
            }
        }
        Self {
            model: Learned::new(x, labels),
            weights,
        }
    }
    pub fn predict(&self, x: &Descriptor) -> Prediction {
        let (odds, prior) = self.model.odds(x);
        let questions = from_fn(|j| {
            (0..36)
                .map(|k| self.weights[j][k] / (1. + (-logit(odds[j], prior[j], k)).exp()))
                .sum::<f64>()
                .clamp(1e-9, 1. - 1e-9)
        });
        let probabilities = from_fn(|i| {
            (0..9)
                .map(|j| match TREE[j][i] {
                    -1 => questions[j],
                    1 => 1. - questions[j],
                    _ => 1.,
                })
                .product()
        });
        Prediction {
            questions,
            probabilities,
        }
    }
}
