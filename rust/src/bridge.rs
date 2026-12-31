//! Only the calling convention lives here. Both targets run the same pitch().
use crate::{Features, Grid, pitch};

// The caller supplies distinct, aligned buffers of 4608 and 72 floats.
#[unsafe(no_mangle)]
pub extern "C" fn galaxy_pitch(input: &Grid, output: &mut Features) {
    *output = pitch(input);
}

// One pair of buffers per single-threaded Wasm instance. JavaScript writes
// the input and reads the result between calls, never during galaxy_pitch.
#[cfg(target_arch = "wasm32")]
mod wasm {
    use super::*;
    static mut INPUT: Grid = [[0.0; crate::ANGLES]; crate::RADII];
    static mut OUTPUT: Features = [0.0; 72];

    #[unsafe(no_mangle)]
    pub extern "C" fn input_ptr() -> *mut Grid {
        &raw mut INPUT
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn output_ptr() -> *mut Features {
        &raw mut OUTPUT
    }
}

// The full browser API is stateful per worker. Return stable addresses only
// between calls. JavaScript reads the updated memory.buffer after each call.
#[cfg(target_arch = "wasm32")]
mod galaxy {
    use crate::{Descriptor, Engine, IMAGE_BYTES, View, average_descriptors};
    use std::cell::RefCell;
    struct State {
        engine: Engine,
        input: Vec<u8>,
        views: Vec<View>,
        summary: Vec<f64>,
        trace: Vec<f32>,
        incoming: Vec<f64>,
        descriptors: Vec<Descriptor>,
        first: usize,
    }
    impl State {
        fn new() -> Self {
            Self {
                engine: Engine::default(),
                input: vec![0; IMAGE_BYTES],
                views: Vec::with_capacity(3),
                summary: Vec::with_capacity(1024),
                trace: vec![],
                incoming: vec![0.; 272],
                descriptors: Vec::with_capacity(3),
                first: 0,
            }
        }
        fn run(&mut self, k: usize) -> *const f64 {
            if k == 0 {
                self.views.clear();
                self.descriptors.clear();
                self.first = 0
            }
            if k >= 3 || self.views.len() != k {
                return std::ptr::null();
            }
            self.views.push(self.engine.view(&self.input, k));
            self.descriptors.push(self.views[k].descriptor.clone());
            self.describe(k, true)
        }
        fn describe(&mut self, k: usize, classify: bool) -> *const f64 {
            if classify {
                self.combine();
            } else {
                self.summary.resize(35, 0.);
                self.summary.truncate(35);
            }
            let v = &self.views[k];
            let b = &mut self.summary;
            b.extend(v.maps.geometry.map(f64::from));
            b.extend(v.selected.map(f64::from));
            b.extend(v.display);
            b.extend(v.descriptor.votes);
            b.extend(v.descriptor.z);
            b.as_ptr()
        }
        fn combine(&mut self) -> *const f64 {
            let d = average_descriptors(&self.descriptors);
            let p = self.engine.classifier.predict(&d);
            let b = &mut self.summary;
            b.clear();
            b.extend(d.votes);
            b.extend(p.questions);
            b.extend(p.probabilities);
            b.as_ptr()
        }
    }
    thread_local! {static STATE:RefCell<State>=RefCell::new(State::new());}
    #[unsafe(no_mangle)]
    pub extern "C" fn galaxy_input() -> *mut u8 {
        STATE.with_borrow_mut(|s| s.input.as_mut_ptr())
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn galaxy_view(k: usize) -> *const f64 {
        STATE.with_borrow_mut(|s| s.run(k))
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn galaxy_single(k: usize) -> *const f64 {
        STATE.with_borrow_mut(|s| {
            if k >= 3 {
                return std::ptr::null();
            }
            s.views.clear();
            s.descriptors.clear();
            s.first = k;
            s.views.push(s.engine.view(&s.input, k));
            s.describe(0, false)
        })
    }
    // Three independent workers send descriptors to the first one. Reduce
    // them in view order so that all running results match galaxy_view().
    #[unsafe(no_mangle)]
    pub extern "C" fn galaxy_descriptor() -> *mut f64 {
        STATE.with_borrow_mut(|s| s.incoming.as_mut_ptr())
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn galaxy_combine(k: usize) -> *const f64 {
        STATE.with_borrow_mut(|s| {
            if k == 0 {
                s.descriptors.clear()
            }
            if k >= 3 || k != s.descriptors.len() {
                return std::ptr::null();
            }
            s.descriptors.push(Descriptor {
                votes: s.incoming[..16].try_into().unwrap(),
                z: s.incoming[16..].try_into().unwrap(),
            });
            s.combine()
        })
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn galaxy_field(k: usize, field: usize) -> *const f32 {
        STATE.with_borrow(|s| {
            s.views
                .get(k)
                .and_then(|v| v.maps.fields.get(field))
                .map_or(std::ptr::null(), |v| v.as_ptr())
        })
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn galaxy_trace(k: usize) -> *const f32 {
        STATE.with_borrow_mut(|s| {
            let Some(v) = s.views.get(k) else {
                return std::ptr::null();
            };
            s.engine.trace(v, k + s.first).pack(&mut s.trace);
            s.trace.as_ptr()
        })
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn galaxy_pixels(k: usize) -> *const u8 {
        STATE.with_borrow(|s| {
            s.views
                .get(k)
                .map_or(std::ptr::null(), |v| v.image.as_ptr())
        })
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn galaxy_raw(k: usize) -> *const f32 {
        STATE.with_borrow(|s| s.views.get(k).map_or(std::ptr::null(), |v| v.raw.as_ptr()))
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn galaxy_neutral(i: usize) -> *const f64 {
        STATE.with_borrow_mut(|s| {
            if i >= 256 || s.descriptors.is_empty() {
                return std::ptr::null();
            }
            let (d, p) = s.engine.neutralize_descriptors(&s.descriptors, i);
            s.summary.clear();
            s.summary.extend(d.votes);
            s.summary.extend(p.questions);
            s.summary.extend(p.probabilities);
            s.summary.as_ptr()
        })
    }
}
