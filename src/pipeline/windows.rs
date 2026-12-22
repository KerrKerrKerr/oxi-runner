use super::{Grid, Rect};
use lru::LruCache;
use std::{collections::HashMap, sync::Arc};

pub(super) type Key = (i32, i32);
type Window = Arc<Vec<f32>>;
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) enum Layer {
    Coarse,
    Init,
    Latent,
    Residual,
}

impl Layer {
    fn geometry(self) -> (i32, i32, usize) {
        match self {
            Self::Coarse => (64, 48, 6),
            Self::Init | Self::Latent => (64, 32, 5),
            Self::Residual => (512, 384, 1),
        }
    }
    pub(super) fn len(self) -> usize {
        let (side, _, channels) = self.geometry();
        (side * side) as usize * channels
    }
    pub(super) fn keys(self, r: Rect) -> impl Iterator<Item = Key> {
        let (side, stride, _) = self.geometry();
        let range = move |p: i32, n: usize| {
            (p - side).div_euclid(stride) + 1..=(p + n as i32 - 1).div_euclid(stride)
        };
        range(r.i, r.h).flat_map(move |i| range(r.j, r.w).map(move |j| (i, j)))
    }
}

pub(super) struct Cache {
    items: LruCache<(Layer, Key), Window>,
    bytes: usize,
    limit: usize,
}
impl Cache {
    pub(super) fn new(limit: usize) -> Self {
        Self {
            items: LruCache::unbounded(),
            bytes: 0,
            limit,
        }
    }
    pub(super) fn get(&mut self, layer: Layer, key: Key) -> Option<Window> {
        self.items.get(&(layer, key)).cloned()
    }
    pub(super) fn put(&mut self, layer: Layer, key: Key, data: Vec<f32>) -> Window {
        let window = Arc::new(data);
        self.bytes += window.capacity() * 4;
        if let Some(old) = self.items.put((layer, key), window.clone()) {
            self.bytes -= old.capacity() * 4;
        }
        while self.bytes > self.limit {
            let (_, old) = self.items.pop_lru().unwrap();
            self.bytes -= old.capacity() * 4;
        }
        window
    }
}

pub(super) struct Windows {
    layer: Layer,
    pinned: HashMap<Key, Window>,
}

impl Windows {
    pub(super) fn new(layer: Layer) -> Self {
        Self {
            layer,
            pinned: HashMap::new(),
        }
    }
    pub(super) fn insert(&mut self, key: Key, window: Window) {
        self.pinned.insert(key, window);
    }

    pub(super) fn stitch(&self, r: Rect) -> Grid {
        let (side, stride, channels) = self.layer.geometry();
        let mid = (side - 1) as f32 / 2.;
        let weight = |p: i32| 1. - 0.999 * ((p as f32 - mid).abs() / mid);
        let n = r.h * r.w;
        let mut dst = vec![0.; n * channels];
        let mut sum = vec![0.; n];
        // World order is independent of request size, hash iteration and cache hits.
        for (i, j) in self.layer.keys(r) {
            let data = &self.pinned[&(i, j)];
            let (a, b) = (i * stride, j * stride);
            for y in a.max(r.i)..(a + side).min(r.i + r.h as i32) {
                let wy = weight(y - a);
                for x in b.max(r.j)..(b + side).min(r.j + r.w as i32) {
                    let factor = wy * weight(x - b);
                    let p = (y - r.i) as usize * r.w + (x - r.j) as usize;
                    let k = ((y - a) * side + x - b) as usize;
                    sum[p] += factor;
                    for c in 0..channels {
                        dst[c * n + p] += factor * data[c * (side * side) as usize + k];
                    }
                }
            }
        }
        for plane in dst.chunks_exact_mut(n) {
            for (value, w) in plane.iter_mut().zip(&sum) {
                *value /= w;
            }
        }
        r.grid(dst)
    }
}

#[cfg(test)]
include!("windows_test.rs");
