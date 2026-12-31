//! The spiral pitch statistics in galaxy10/page.py, one contrast map at a time.
//! Rows increase in log radius. Columns go around the galaxy in azimuth.

use std::f64::consts::TAU;

pub const RADII: usize = 48;
pub const ANGLES: usize = 96;
// log(CROSS_R[1] / CROSS_R[0]) after rounding the original radii to float32.
const DR: f32 = 0.047_464_654;
const DA: f64 = TAU / ANGLES as f64;
const PATCHES: [(usize, usize); 4] = [(0, 24), (12, 36), (24, 48), (0, 48)];

pub type Grid = [[f32; ANGLES]; RADII];
pub type Features = [f32; 72];

/// Count changes of sign between strong samples, skipping the noise band.
/// The reference does not connect the last sample to the first here.
fn crossings(samples: impl Iterator<Item = f32>) -> usize {
    let mut last = None;
    let mut count = 0;
    for value in samples.filter(|x| x.abs() > 1.0) {
        let positive = value > 0.0;
        if last.is_some_and(|previous| previous != positive) {
            count += 1;
        }
        last = Some(positive);
    }
    count
}

/// Compare structure along rays with structure around rings.
fn summarize(rows: &[[f32; ANGLES]], z: &[[f32; ANGLES]]) -> [f32; 9] {
    let height = rows.len();
    let rays: [usize; ANGLES] =
        std::array::from_fn(|col| crossings(rows.iter().map(|row| row[col])));
    let mean = rays.iter().sum::<usize>() as f64 / ANGLES as f64;
    let variance = rays.iter().map(|&n| (n as f64 - mean).powi(2)).sum::<f64>() / ANGLES as f64;
    let mut rings = 0;
    let mut four_or_more = 0;
    for row in rows {
        // An odd number of crossings leaves one more across the angular seam.
        let n = crossings(row.iter().copied()).next_multiple_of(2);
        rings += n;
        four_or_more += usize::from(n >= 4);
    }
    let radial = mean / ((height - 1) as f32 * DR) as f64;
    let angular = rings as f64 / height as f64 / TAU;

    // Gradients wrap in azimuth only. Accumulate in double precision.
    let mut along_rays = 0.0_f64;
    let mut around_rings = 0.0_f64;
    for (r, row) in z.iter().enumerate() {
        for col in 0..ANGLES {
            if r > 0 {
                along_rays += (row[col] - z[r - 1][col]).abs() as f64;
            }
            let previous = (col + ANGLES - 1) % ANGLES;
            around_rings += (row[col] - row[previous]).abs() as f64;
        }
    }
    let dr = along_rays / ((height - 1) * ANGLES) as f64 / DR as f64;
    let da = around_rings / (height * ANGLES) as f64 / DA;
    [
        radial,
        angular,
        angular.atan2(radial),
        variance.sqrt(),
        rays.iter().filter(|&&n| n >= 2).count() as f64 / ANGLES as f64,
        four_or_more as f64 / height as f64,
        dr,
        da,
        da.atan2(dr),
    ]
    .map(|x| x as f32)
}

/// Two filters × four radial patches × nine statistics, in the paper's order.
pub fn pitch(input: &Grid) -> Features {
    let mut smooth = [[0.0; ANGLES]; RADII];
    let mut detail = [[0.0; ANGLES]; RADII];
    for (r, row) in input.iter().enumerate() {
        let s = &mut smooth[r];
        for col in 0..ANGLES {
            s[col] = (row[col] + row[(col + 1) % ANGLES] + row[(col + ANGLES - 1) % ANGLES]) / 3.0;
        }
        for col in 0..ANGLES {
            let wings = s[(col + ANGLES - 10) % ANGLES] + s[(col + 10) % ANGLES];
            detail[r][col] = s[col] - wings / 2.0;
        }
    }

    let mut output = [0.0; 72];
    for (image, block) in [&smooth, &detail]
        .into_iter()
        .zip(output.chunks_exact_mut(36))
    {
        // The four patches overlap, so transform each sample just once.
        let mut z = [[0.0; ANGLES]; RADII];
        for (dst, src) in z.iter_mut().zip(image) {
            *dst = src.map(crate::math::stretch);
        }
        for ((lo, hi), slot) in PATCHES.into_iter().zip(block.chunks_exact_mut(9)) {
            slot.copy_from_slice(&summarize(&image[lo..hi], &z[lo..hi]));
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ignores_weak_samples_and_exact_thresholds() {
        assert_eq!(crossings([2.0, -1.0, 2.0, 0.0, -2.0, 1.0].into_iter()), 1);
        assert_eq!(crossings([0.1, 0.0, -0.1].into_iter()), 0);
    }

    #[test]
    fn flat_sky_has_no_structure() {
        assert_eq!(pitch(&[[2.0; ANGLES]; RADII]), [0.0; 72]);
    }

    #[test]
    fn alternating_rings_have_only_radial_gradients() {
        let grid = std::array::from_fn(|r| [if r % 2 == 0 { 3.0 } else { -3.0 }; ANGLES]);
        let features = pitch(&grid);
        for patch in features[..36].chunks_exact(9) {
            assert!((patch[0] - 1.0 / DR).abs() < 1e-5);
            assert_eq!(patch[4], 1.0);
            assert_eq!(patch[7], 0.0);
        }
        assert_eq!(features[36..], [0.0; 36]);
    }

    #[test]
    fn two_halves_complete_a_ring_across_the_seam() {
        let row = std::array::from_fn(|col| if col < ANGLES / 2 { 6.0 } else { -6.0 });
        let features = pitch(&[row; RADII]);
        assert_eq!(features[0], 0.0);
        assert_eq!(features[1], (2.0 / TAU) as f32);
        assert_eq!(features[2], std::f32::consts::FRAC_PI_2);
        assert_eq!(features[6], 0.0);
        assert!(features[7] > 0.0);
    }
}
