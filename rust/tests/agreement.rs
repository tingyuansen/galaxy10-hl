//! Fixed expected numbers from the Python pipeline. Regenerate via tools/fixtures.py.
use galaxy_hl::{Classifier, Descriptor, Engine, IMAGE_BYTES, View, average};
use std::array::from_fn;
fn values<const N: usize>(src: &[u8], width: usize) -> Vec<[f64; N]> {
    src.chunks_exact(width * N)
        .map(|row| {
            from_fn(|i| {
                let a = &row[i * width..(i + 1) * width];
                if width == 4 {
                    f32::from_le_bytes(a.try_into().unwrap()) as f64
                } else {
                    f64::from_le_bytes(a.try_into().unwrap())
                }
            })
        })
        .collect()
}
fn close<const N: usize>(a: &[f64; N], b: &[f64; N], t: f64) {
    for i in 0..N {
        assert!((a[i] - b[i]).abs() < t, "element {i}: {} vs {}", a[i], b[i])
    }
}
#[test]
fn original_classifier_fixture() {
    let data = include_bytes!("classes.bin");
    let labels: Vec<_> = data[..32].iter().map(|&b| b as usize).collect();
    let split = 32 + 48 * 256 * 4;
    let z = values::<256>(&data[32..split], 4);
    let votes = values::<16>(&data[split..split + 48 * 16 * 8], 8);
    let expected = values::<10>(&data[split + 48 * 16 * 8..], 8);
    let rows: Vec<_> = z
        .into_iter()
        .zip(votes)
        .map(|(z, votes)| Descriptor { votes, z })
        .collect();
    assert_eq!(expected.len(), 16);
    let m = Classifier::fit(&rows[..32], &labels);
    for i in 0..16 {
        close(&m.predict(&rows[32 + i]).probabilities, &expected[i], 2e-5)
    }
}
#[test]
fn image_to_ten_classes() {
    let e = Engine::default();
    let input = include_bytes!("../data/samples/8732.rgb");
    let views: [View; 3] = from_fn(|i| e.view(input, i));
    let data = include_bytes!("image.bin");
    let raw = values::<256>(&data[..3072], 4);
    let votes = values::<16>(&data[3072..], 8);
    for i in 0..3 {
        close(&views[i].selected.map(f64::from), &raw[i], 1e-4);
        close(&views[i].descriptor.votes, &votes[i], 1e-5);
    }
    let result = e.classifier.predict(&average(&views));
    close(
        &result.probabilities,
        &[
            0.13170176, 0.00884683, 0.01194187, 0.00093181, 0.00129659, 0.72797852, 0.00938242,
            0.06235138, 0.00509878, 0.04047004,
        ],
        2e-5,
    );
    assert!((result.probabilities.iter().sum::<f64>() - 1.).abs() < 1e-10);
    let (other, p) = e.neutralize(&views, 202);
    assert_eq!(other.z[202], 0.);
    assert!((p.probabilities[5] - result.probabilities[5]).abs() > 1e-4);
}
#[test]
fn flat_images_stay_finite() {
    let e = Engine::default();
    for v in [0, 255] {
        let (d, p) = e.classify(&vec![v; IMAGE_BYTES]);
        assert!(d.z.iter().chain(&d.votes).all(|x| x.is_finite()));
        assert!((p.probabilities.iter().sum::<f64>() - 1.).abs() < 1e-10)
    }
}
#[test]
fn parallel_and_serial_match_and_trace_is_complete() {
    let engine = Engine::default();
    let image = include_bytes!("../data/samples/17327.rgb");
    let parallel = engine.parallel_views(image);
    let (_, p) = engine.classify(image);
    assert_eq!(
        engine.classifier.predict(&average(&parallel)).probabilities,
        p.probabilities
    );
    for (k, view) in parallel.iter().enumerate() {
        assert_eq!(view.maps.fields.len(), 7);
        let trace = engine.trace(view, k);
        for (key, n) in [
            ("d", 4608),
            ("slit12", 33 * 96),
            ("bar0", 4608),
            ("mask0", 16384),
            ("turn10", 4608),
            ("pitch00", 4608),
            ("remaining", 16384),
        ] {
            let data = &trace.fields.iter().find(|(name, _)| name == key).unwrap().1;
            assert_eq!(data.len(), n);
            assert!(data.iter().all(|x| x.is_finite()))
        }
    }
}
