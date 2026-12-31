//! Optional, named measurements for rendering the paper's feature diagrams.
//! Only a requested view is traced. A normal prediction allocates no trace.
#[derive(Default)]
pub struct Trace {
    pub(crate) active: bool,
    pub fields: Vec<(String, Vec<f32>)>,
}
impl Trace {
    pub(crate) fn record(&mut self, name: &str, values: impl IntoIterator<Item = f32>) {
        if self.active {
            self.fields
                .push((name.into(), values.into_iter().collect()));
        }
    }
    #[cfg(target_arch = "wasm32")]
    pub(crate) fn pack(self, buffer: &mut Vec<f32>) {
        // Length-prefixed records (ASCII key, data), terminated by a zero name length.
        buffer.clear();
        for (name, v) in self.fields {
            buffer.push(name.len() as f32);
            buffer.extend(name.bytes().map(f32::from));
            buffer.push(v.len() as f32);
            buffer.extend(v);
        }
        buffer.push(0.);
    }
}
