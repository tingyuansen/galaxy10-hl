pub use crate::image::BYTES as IMAGE_BYTES;
use crate::{
    Classifier, Prediction,
    features::{Basis, Maps, extract},
    image::{BYTES, Views},
};
use std::array::from_fn;
#[derive(Clone)]
pub struct Descriptor {
    pub votes: [f64; 16],
    pub z: [f64; 256],
}
pub struct View {
    pub raw: Vec<f32>,
    pub selected: [f32; 256],
    pub display: [f64; 256],
    pub descriptor: Descriptor,
    pub maps: Maps,
    pub image: Vec<u8>,
}
pub fn average(views: &[View]) -> Descriptor {
    reduce(views.iter().map(|v| &v.descriptor))
}
pub fn average_descriptors(views: &[Descriptor]) -> Descriptor {
    reduce(views.iter())
}
fn reduce<'a>(views: impl ExactSizeIterator<Item = &'a Descriptor> + Clone) -> Descriptor {
    let n = views.len() as f64;
    assert!(n > 0.);
    Descriptor {
        votes: from_fn(|j| views.clone().map(|v| v.votes[j]).sum::<f64>() / n),
        z: from_fn(|j| (views.clone().map(|v| v.z[j]).sum::<f64>() / n) as f32 as f64),
    }
}
struct Bytes<'a>(&'a [u8]);
impl Bytes<'_> {
    fn next<const N: usize>(&mut self) -> [u8; N] {
        let (a, b) = self.0.split_at(N);
        self.0 = b;
        a.try_into().unwrap()
    }
    fn float(&mut self) -> f32 {
        f32::from_le_bytes(self.next())
    }
    fn double(&mut self) -> f64 {
        f64::from_le_bytes(self.next())
    }
}
pub fn default_labels() -> (Vec<Descriptor>, Vec<usize>) {
    let mut data = Bytes(include_bytes!("../data/labels.bin"));
    let mut labels = vec![];
    let mut rows = vec![];
    while !data.0.is_empty() {
        labels.push(data.next::<1>()[0] as usize);
        rows.push(Descriptor {
            z: from_fn(|_| data.float() as f64),
            votes: from_fn(|_| data.double()),
        });
    }
    (rows, labels)
}
struct VoteModel {
    columns: [usize; 256],
    mean: [f32; 256],
    spread: [f32; 256],
    scale: [f64; 256],
    examples: Vec<[f64; 256]>,
    left: Vec<[f64; 10]>,
    right: [[f64; 16]; 10],
    intercept: [f64; 16],
}
impl VoteModel {
    fn new() -> Self {
        let mut data = Bytes(include_bytes!("../data/vote.bin"));
        let result = Self {
            columns: from_fn(|_| u16::from_le_bytes(data.next()) as usize),
            mean: from_fn(|_| data.float()),
            spread: from_fn(|_| data.float()),
            scale: from_fn(|_| data.double()),
            examples: (0..256).map(|_| from_fn(|_| data.float() as f64)).collect(),
            left: (0..256).map(|_| from_fn(|_| data.double())).collect(),
            right: from_fn(|_| from_fn(|_| data.double())),
            intercept: from_fn(|_| data.double()),
        };
        assert!(data.0.is_empty());
        result
    }
    fn votes(&self, z: &[f64; 256]) -> [f64; 16] {
        let mut a = [0.; 10];
        for (e, w) in self.examples.iter().zip(&self.left) {
            let (mut dot, mut norm) = (0., 0.);
            for j in 0..256 {
                dot += e[j] * z[j];
                norm += (e[j] - z[j]).powi(2)
            }
            let k = (dot + (-norm).exp()) * 0.5;
            for i in 0..10 {
                a[i] += k * w[i]
            }
        }
        from_fn(|j| {
            (self.intercept[j] + (0..10).map(|i| a[i] * self.right[i][j]).sum::<f64>())
                .clamp(0., 1.)
        })
    }
}
pub struct Engine {
    views: Views,
    basis: Basis,
    vote: VoteModel,
    pub classifier: Classifier,
}
impl Default for Engine {
    fn default() -> Self {
        let (x, y) = default_labels();
        Self {
            views: Views::new(),
            basis: Basis::new(),
            vote: VoteModel::new(),
            classifier: Classifier::fit(&x, &y),
        }
    }
}
impl Engine {
    pub fn view(&self, rgb: &[u8], index: usize) -> View {
        assert_eq!(rgb.len(), BYTES);
        assert!(index < 3);
        let image = self.views.turn(rgb, index);
        let mut raw = vec![0.; 5496];
        let maps = extract(
            &image,
            &self.views.sky[index],
            &self.basis,
            &mut raw,
            &mut crate::Trace::default(),
        );
        let m = &self.vote;
        let selected = from_fn(|i| raw[m.columns[i]]);
        let display = from_fn(|i| {
            ((selected[i] - m.mean[i]) / m.spread[i])
                .clamp(-12., 12.)
                .asinh() as f64
        });
        let z = from_fn(|i| display[i] / m.scale[i]);
        let descriptor = Descriptor {
            votes: m.votes(&z),
            z,
        };
        View {
            raw,
            selected,
            display,
            descriptor,
            maps,
            image,
        }
    }
    /// Recreate the source fields for the indicated, already transformed view.
    pub fn trace(&self, v: &View, index: usize) -> crate::Trace {
        let mut t = crate::Trace {
            active: true,
            ..Default::default()
        };
        let mut raw = vec![0.; 5496];
        extract(
            &v.image,
            &self.views.sky[index],
            &self.basis,
            &mut raw,
            &mut t,
        );
        t
    }
    /// Run independent views concurrently for lower single-image latency.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn parallel_views(&self, rgb: &[u8]) -> [View; 3] {
        std::thread::scope(|scope| {
            let a = scope.spawn(|| self.view(rgb, 0));
            let b = scope.spawn(|| self.view(rgb, 1));
            let c = self.view(rgb, 2);
            [a.join().unwrap(), b.join().unwrap(), c]
        })
    }
    pub fn classify(&self, rgb: &[u8]) -> (Descriptor, Prediction) {
        let views: [View; 3] = from_fn(|k| self.view(rgb, k));
        let d = average(&views);
        let p = self.classifier.predict(&d);
        (d, p)
    }
    /// Replace one selected measurement by its training mean in each view.
    pub fn neutralize(&self, views: &[View], index: usize) -> (Descriptor, Prediction) {
        self.neutralize_descriptors(
            &views
                .iter()
                .map(|v| v.descriptor.clone())
                .collect::<Vec<_>>(),
            index,
        )
    }
    pub fn neutralize_descriptors(
        &self,
        views: &[Descriptor],
        index: usize,
    ) -> (Descriptor, Prediction) {
        let mut d = average_descriptors(views);
        d.z[index] = 0.;
        d.votes = [0.; 16];
        for v in views {
            let mut z = v.z;
            z[index] = 0.;
            for (v, b) in d.votes.iter_mut().zip(self.vote.votes(&z)) {
                *v += b / views.len() as f64
            }
        }
        let p = self.classifier.predict(&d);
        (d, p)
    }
}
