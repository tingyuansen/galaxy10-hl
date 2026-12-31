use std::ops::{Add, AddAssign, Div, Mul, Sub, SubAssign};
pub const STEP: f64 = std::f64::consts::PI / 48.;
pub fn median(x: &mut [f32]) -> f32 {
    let n = x.len();
    let (left, m, _) = x.select_nth_unstable_by(n / 2, f32::total_cmp);
    if n % 2 == 1 {
        *m
    } else {
        (*m + left.iter().copied().fold(f32::NEG_INFINITY, f32::max)) * 0.5
    }
}
pub fn median3([a, b, c]: [f64; 3]) -> f64 {
    a.min(b).max(a.max(b).min(c))
}
#[derive(Default, Copy, Clone, Debug)]
pub struct C(pub f64, pub f64);
impl C {
    pub fn phase(a: f64) -> Self {
        let (s, c) = a.sin_cos();
        Self(c, s)
    }
    pub fn conj(self) -> Self {
        Self(self.0, -self.1)
    }
    pub fn norm(self) -> f64 {
        self.0 * self.0 + self.1 * self.1
    }
    pub fn abs(self) -> f64 {
        self.norm().sqrt()
    }
    pub fn arg(self) -> f64 {
        self.1.atan2(self.0)
    }
    pub fn single(self) -> Self {
        Self(self.0 as f32 as f64, self.1 as f32 as f64)
    }
}
impl Add for C {
    type Output = Self;
    fn add(self, r: Self) -> Self {
        Self(self.0 + r.0, self.1 + r.1)
    }
}
impl Sub for C {
    type Output = Self;
    fn sub(self, r: Self) -> Self {
        Self(self.0 - r.0, self.1 - r.1)
    }
}
impl Mul for C {
    type Output = Self;
    fn mul(self, r: Self) -> Self {
        Self(self.0 * r.0 - self.1 * r.1, self.0 * r.1 + self.1 * r.0)
    }
}
impl Mul<f64> for C {
    type Output = Self;
    fn mul(self, r: f64) -> Self {
        Self(self.0 * r, self.1 * r)
    }
}
impl Div<f64> for C {
    type Output = Self;
    fn div(self, r: f64) -> Self {
        Self(self.0 / r, self.1 / r)
    }
}
impl AddAssign for C {
    fn add_assign(&mut self, r: Self) {
        *self = *self + r
    }
}
impl SubAssign for C {
    fn sub_assign(&mut self, r: Self) {
        *self = *self - r
    }
}
impl std::iter::Sum for C {
    fn sum<I: Iterator<Item = Self>>(it: I) -> Self {
        it.fold(C::default(), |a, b| a + b)
    }
}
// Only harmonics 0 through 16 enter the model. The upper half of the
// spectrum follows by conjugation. Pair opposite samples before summing.
pub struct Fourier {
    pub table: Vec<[C; 96]>,
}
impl Fourier {
    pub fn new() -> Self {
        Self {
            table: (0..17)
                .map(|m| std::array::from_fn(|a| C::phase(STEP * (a * m) as f64)))
                .collect(),
        }
    }
    pub fn mode(&self, x: &[f32], m: usize) -> C {
        let mut acc = C::default();
        let factor = if m % 2 == 0 { 1. } else { -1. };
        for j in 0..48 {
            acc += self.table[m][j] * (x[j] as f64 + factor * x[j + 48] as f64);
        }
        (acc.conj() / 96.).single()
    }
}
// Finite, bounded contrast maps. Round the result once, before edge binning.
#[inline(always)]
pub fn stretch(x: f32) -> f32 {
    let a = x.abs() as f64;
    (((a * a + 1.).sqrt() + a).ln() as f32).copysign(x)
}
