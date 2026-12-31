//! Image primitives specialized to 256² RGB inputs and 128² measurements.
use crate::math::median;
pub const N: usize = 128 * 128;
pub const BYTES: usize = 256 * 256 * 3;
pub fn xy(i: usize) -> (f64, f64) {
    ((i % 128) as f64, (i / 128) as f64)
}
pub fn dist(i: usize) -> f32 {
    let (x, y) = xy(i);
    ((x - 63.5).powi(2) + (y - 63.5).powi(2)) as f32
}
pub fn field<F: Fn(usize) -> f32>(f: F) -> Vec<f32> {
    (0..N).map(f).collect()
}

#[derive(Clone, Copy)]
struct Tap {
    indices: [usize; 4],
    weights: [i32; 4],
}
impl Tap {
    fn new(x: i32, y: i32, w: i32, h: i32, wrap: bool) -> Self {
        let (u, v) = (x & 31, y & 31);
        let indices = std::array::from_fn(|j| {
            let mut a = (x >> 5) + (j as i32 & 1);
            let mut b = (y >> 5) + (j as i32 >> 1);
            if wrap {
                a = a.rem_euclid(w);
                b = b.rem_euclid(h)
            }
            if a < 0 || b < 0 || a >= w || b >= h {
                (w * h) as usize
            } else {
                (a + b * w) as usize
            }
        });
        Self {
            indices,
            weights: [(32 - u) * (32 - v), u * (32 - v), (32 - u) * v, u * v],
        }
    }
}
pub struct Views {
    plans: [Vec<Tap>; 2],
    pub sky: [Vec<usize>; 3],
}
impl Views {
    pub fn new() -> Self {
        let plans = std::array::from_fn(|k| {
            let (s, c) = if k == 0 {
                (22.5f64.to_radians(), 0.88)
            } else {
                ((-22.5f64).to_radians(), 1. / 0.88)
            };
            let (co, si) = (s.cos() / c, s.sin() / c);
            let fixed = |x: f64| (1024. * x).round_ties_even() as i32;
            (0..65536)
                .map(|i| {
                    let y = (i / 256) as f64 - 127.5;
                    let x = if k == 1 { 255 - i % 256 } else { i % 256 } as f64;
                    let u = (fixed(127.5 - 127.5 * co - si * y) + 16 + fixed(co * x)) >> 5;
                    let v = (fixed(127.5 - 127.5 * si + co * y) + 16 + fixed(si * x)) >> 5;
                    Tap::new(u, v, 256, 256, false)
                })
                .collect::<Vec<_>>()
        });
        let sky = std::array::from_fn(|k| {
            let mut mask = vec![true; N];
            if k > 0 {
                for (i, v) in mask.iter_mut().enumerate() {
                    let a = (i / 128) * 512 + (i % 128) * 2;
                    *v = [a, a + 1, a + 256, a + 257].iter().all(|&p| {
                        let t = plans[k - 1][p];
                        (0..4).all(|j| t.weights[j] == 0 || t.indices[j] < 65536)
                    });
                }
                mask = morph(&mask, 3, false, false);
            }
            (0..N)
                .filter(|&i| mask[i] && dist(i) > (54f32 * [1., 0.88, 1. / 0.88][k]).powi(2))
                .collect()
        });
        Self { plans, sky }
    }
    pub fn turn(&self, input: &[u8], k: usize) -> Vec<u8> {
        if k == 0 {
            return input.to_vec();
        }
        let mut src = input.to_vec();
        for c in 0..3 {
            let mut vals: Vec<_> = (0..1536)
                .map(|i| input[((i + 65536 - 768) % 65536) * 3 + c] as f32)
                .collect();
            src.push(median(&mut vals).round_ties_even() as u8);
        }
        let mut result = vec![0; BYTES];
        for (px, t) in result.chunks_exact_mut(3).zip(&self.plans[k - 1]) {
            for c in 0..3 {
                let mut sum = 512;
                for j in 0..4 {
                    sum += t.weights[j] * src[3 * t.indices[j] + c] as i32
                }
                px[c] = (sum >> 10) as u8;
            }
        }
        result
    }
}
pub fn resize(input: &[u8], sky: &[usize]) -> [Vec<f32>; 3] {
    std::array::from_fn(|c| {
        let mut ch = field(|i| {
            let p = (i / 128 * 512 + i % 128 * 2) * 3 + c;
            ((input[p] as i32
                + input[p + 3] as i32
                + input[p + 768] as i32
                + input[p + 771] as i32
                + 2)
                / 4) as f32
        });
        let bg = median(&mut sky.iter().map(|&i| ch[i]).collect::<Vec<_>>());
        for v in &mut ch {
            *v -= bg
        }
        ch
    })
}
// Quantize to the 1/32 pixel interpolation table used in the reference.
#[derive(Clone, Copy)]
pub struct Sample {
    idx: [usize; 4],
    w: [f32; 4],
}
impl Sample {
    pub fn at(x: f64, y: f64) -> Self {
        Self::build(x, y, 128, 128, false)
    }
    pub fn polar(x: f64, y: f64) -> Self {
        Self::build(x, y, 96, 48, true)
    }
    fn build(x: f64, y: f64, w: i32, h: i32, wrap: bool) -> Self {
        let fix = |a: f64| ((a as f32) * 32.).round_ties_even() as i32;
        let t = Tap::new(fix(x), fix(y), w, h, wrap);
        Self {
            idx: t.indices,
            w: t.weights.map(|v| v as f32 / 1024.),
        }
    }
    #[inline]
    pub fn get(&self, src: &[f32]) -> f32 {
        let mut v = 0.;
        for j in [1, 0, 2, 3] {
            v = madd(src.get(self.idx[j]).copied().unwrap_or(0.), self.w[j], v)
        }
        v
    }
}

fn reflect(i: i32) -> usize {
    (if i < 0 {
        -i
    } else if i >= 128 {
        254 - i
    } else {
        i
    }) as usize
}
#[inline(always)]
fn madd(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(target_arch = "wasm32")]
    {
        (a as f64 * b as f64 + c as f64) as f32
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        a.mul_add(b, c)
    }
}
pub fn blur(src: &[f32], r: usize, sigma: f64) -> Vec<f32> {
    let g = |i: usize| (-0.5 * (i as f64 / sigma).powi(2)).exp();
    let norm = 1. + 2. * (1..=r).map(g).sum::<f64>();
    let kernel: Vec<_> = (0..=r).map(|i| (g(i) / norm) as f32).collect();
    let mut tmp = vec![0.; N];
    let mut dst = vec![0.; N];
    // Match the reference's small symmetric kernel and general row filter.
    let mut pad = [0f32; 142];
    for y in 0..128 {
        let row = &src[y * 128..y * 128 + 128];
        let dest = &mut tmp[y * 128..y * 128 + 128];
        pad[r..r + 128].copy_from_slice(row);
        for d in 0..r {
            pad[d] = row[r - d];
            pad[r + 128 + d] = row[126 - d]
        }
        if r == 2 {
            for x in 0..128 {
                let v = madd(pad[x + 2], kernel[0], (pad[x + 1] + pad[x + 3]) * kernel[1]);
                dest[x] = madd(pad[x] + pad[x + 4], kernel[2], v);
            }
        } else {
            for d in 0..=2 * r {
                let k = kernel[r.abs_diff(d)];
                for x in 0..128 {
                    dest[x] = madd(pad[x + d], k, dest[x])
                }
            }
        }
    }
    for y in 0..128 {
        let row = &mut dst[y * 128..y * 128 + 128];
        for x in 0..128 {
            row[x] = tmp[y * 128 + x] * kernel[0]
        }
        for d in 1..=r {
            let a = 128 * reflect(y as i32 - d as i32);
            let b = 128 * reflect((y + d) as i32);
            for x in 0..128 {
                row[x] = madd(tmp[a + x] + tmp[b + x], kernel[d], row[x]);
            }
        }
    }
    dst
}

pub fn morph(src: &[bool], r: usize, ellipse: bool, dilate: bool) -> Vec<bool> {
    (0..N)
        .map(|i| {
            let (x, y) = (i % 128, i / 128);
            for yy in y.saturating_sub(r)..=(y + r).min(127) {
                let w = if ellipse && yy.abs_diff(y) == r { 0 } else { r };
                for xx in x.saturating_sub(w)..=(x + w).min(127) {
                    if src[yy * 128 + xx] == dilate {
                        return dilate;
                    }
                }
            }
            !dilate
        })
        .collect()
}

#[derive(Default, Clone, Debug)]
pub struct Component {
    pub n: f64,
    pub x: f64,
    pub y: f64,
    pub xx: f64,
    pub yy: f64,
    pub xy: f64,
    pub x0: usize,
    pub x1: usize,
    pub y0: usize,
    pub y1: usize,
    pub mass: f64,
}
pub fn flood(
    mask: &mut [bool],
    w: usize,
    seed: usize,
    stack: &mut Vec<usize>,
    field: Option<&[f32]>,
) -> Component {
    let h = mask.len() / w;
    let mut c = Component {
        x0: w,
        y0: h,
        ..Default::default()
    };
    stack.clear();
    stack.push(seed);
    mask[seed] = false;
    let mut at = 0;
    while at < stack.len() {
        let i = stack[at];
        at += 1;
        let (x, y) = (i % w, i / w);
        c.n += 1.;
        c.x += x as f64;
        c.y += y as f64;
        c.xx += (x * x) as f64;
        c.yy += (y * y) as f64;
        c.xy += (x * y) as f64;
        c.x0 = c.x0.min(x);
        c.x1 = c.x1.max(x);
        c.y0 = c.y0.min(y);
        c.y1 = c.y1.max(y);
        if let Some(f) = field {
            c.mass += f[i] as f64
        }
        for yy in y.saturating_sub(1)..=(y + 1).min(h - 1) {
            for j in yy * w + x.saturating_sub(1)..=yy * w + (x + 1).min(w - 1) {
                if mask[j] {
                    mask[j] = false;
                    stack.push(j)
                }
            }
        }
    }
    c.x /= c.n;
    c.y /= c.n;
    c.xx = c.xx / c.n - c.x * c.x;
    c.yy = c.yy / c.n - c.y * c.y;
    c.xy = c.xy / c.n - c.x * c.y;
    c
}
pub fn components(
    mut mask: Vec<bool>,
    w: usize,
    min: usize,
    field: Option<&[f32]>,
) -> Vec<Component> {
    let mut out = vec![];
    let mut stack = vec![];
    for i in 0..mask.len() {
        if mask[i] {
            let c = flood(&mut mask, w, i, &mut stack, field);
            if stack.len() >= min {
                out.push(c)
            }
        }
    }
    out
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sky() {
        assert_eq!(Views::new().sky.map(|v| v.len()), [7208, 3650, 3296]);
    }
}

// A 128-pixel row fits in a single u128. The five rows of the ellipse
// have widths 1, 5, 5, 5, 1. Complementing the bits turns dilation into
// erosion with the same neutral exterior used in the paper.
pub fn close(light: &[f32], threshold: f32) -> Vec<bool> {
    fn dilate(mask: &[u128; 128]) -> [u128; 128] {
        let mut wide = [0; 128];
        for (i, &m) in mask.iter().enumerate() {
            wide[i] = m | (m << 1) | (m << 2) | (m >> 1) | (m >> 2)
        }
        std::array::from_fn(|i| {
            wide[i]
                | wide[i.saturating_sub(1)]
                | wide[(i + 1).min(127)]
                | if i >= 2 { mask[i - 2] } else { 0 }
                | if i < 126 { mask[i + 2] } else { 0 }
        })
    }
    let bits = std::array::from_fn(|i| {
        let mut row = 0u128;
        for j in 0..128 {
            row |= ((light[i * 128 + j] > threshold) as u128) << j
        }
        row
    });
    let closed = dilate(&dilate(&bits).map(|r| !r));
    (0..N)
        .map(|i| closed[i / 128] & (1u128 << (i % 128)) == 0)
        .collect()
}

#[test]
fn bitwise_closing_matches_scalar_at_edges() {
    let mut state = 42u32;
    for frac in [0, 1, 3, 24, 100] {
        let image: Vec<_> = (0..N)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                state % 100 < frac
            })
            .collect();
        let scalar = morph(&morph(&image, 2, true, true), 2, true, false);
        let packed = close(
            &image.iter().map(|&b| b as u8 as f32).collect::<Vec<_>>(),
            0.5,
        );
        assert_eq!(scalar, packed);
    }
}
