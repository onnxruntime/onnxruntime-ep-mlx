//! Retain current input bindings, not every source view seen by a plan.
use std::collections::HashMap;
use std::rc::Rc;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct ImmutableInputKey {
    pub(super) identity: u64,
    pub(super) offset: u64,
    pub(super) bytes: u64,
    pub(super) dtype: crate::sys::mlx::mlx_dtype,
}

struct Binding<T> {
    key: ImmutableInputKey,
    shape: Vec<i32>,
    value: T,
}
impl<T> Binding<T> {
    fn matches(&self, key: &ImmutableInputKey, shape: &[i32]) -> bool {
        self.key == *key && self.shape == shape
    }
}

/// At most one retained source per compiled input position. Equal current
/// bindings share one owner. MLX data escaping this cache keeps its own owner;
/// replacing a binding is not a claim of device completion or physical release.
pub(crate) struct ImmutableInputCache<T = crate::mlx::Array> {
    slots: HashMap<usize, Rc<Binding<T>>>,
}
impl<T> Default for ImmutableInputCache<T> {
    fn default() -> Self {
        Self {
            slots: HashMap::new(),
        }
    }
}
impl<T> ImmutableInputCache<T> {
    pub(super) fn get_or_bind(
        &mut self,
        index: usize,
        key: &ImmutableInputKey,
        shape: &[i32],
    ) -> Option<&T> {
        if !self
            .slots
            .get(&index)
            .is_some_and(|entry| entry.matches(key, shape))
        {
            // Alias discovery is cold. A stationary binding takes only the
            // direct lookup above, without cloning an owner or scanning slots.
            let shared = self
                .slots
                .values()
                .find(|entry| entry.matches(key, shape))
                .cloned()?;
            self.slots.insert(index, shared);
        }
        Some(&self.slots.get(&index).expect("bound current input").value)
    }

    /// Publish only a successfully imported owner; failed imports keep the
    /// previous binding intact. Replacing the last alias drops its cache owner.
    pub(super) fn insert(&mut self, index: usize, key: ImmutableInputKey, shape: &[i32], value: T) {
        self.slots.insert(
            index,
            Rc::new(Binding {
                key,
                shape: shape.to_vec(),
                value,
            }),
        );
    }

    pub(super) fn forget(&mut self, index: usize) {
        self.slots.remove(&index);
    }

    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    struct Owner(Rc<Cell<usize>>);
    impl Drop for Owner {
        fn drop(&mut self) {
            self.0.set(self.0.get() + 1);
        }
    }
    fn key(offset: u64) -> ImmutableInputKey {
        ImmutableInputKey {
            identity: 1,
            offset,
            bytes: 16,
            dtype: 1,
        }
    }

    #[test]
    fn rotating_views_and_shapes_retain_only_current_slot_owners() {
        let drops = Rc::new(Cell::new(0));
        let mut cache = ImmutableInputCache::default();
        for view in 0..1024 {
            let shape = if view % 2 == 0 {
                &[16][..]
            } else {
                &[4, 4][..]
            };
            assert!(cache.get_or_bind(0, &key(view), shape).is_none());
            cache.insert(0, key(view), shape, Owner(drops.clone()));
            assert_eq!(cache.slots.len(), 1);
            assert_eq!(drops.get(), view as usize);
        }
        cache.forget(0);
        assert!(cache.is_empty());
        assert_eq!(drops.get(), 1024);
    }

    #[test]
    fn aliases_share_storage_and_escaped_data_outlives_last_cache_binding() {
        let drops = Rc::new(Cell::new(0));
        let owner = Rc::new(Owner(drops.clone()));
        let escaped_data = owner.clone();
        let mut cache = ImmutableInputCache::default();
        cache.insert(0, key(0), &[16], owner);
        let pointer = cache.get_or_bind(0, &key(0), &[16]).unwrap().as_ref() as *const Owner;
        for index in 1..8 {
            assert_eq!(
                cache.get_or_bind(index, &key(0), &[16]).unwrap().as_ref() as *const Owner,
                pointer
            );
        }
        cache.insert(0, key(16), &[16], Rc::new(Owner(drops.clone())));
        for index in 1..8 {
            cache.forget(index);
        }
        assert_eq!(
            drops.get(),
            0,
            "escaped data still owns the original source"
        );
        drop(escaped_data);
        assert_eq!(drops.get(), 1);
        cache.forget(0);
        assert_eq!(drops.get(), 2);
    }

    #[test]
    fn every_source_and_shape_component_is_checked_and_misses_are_transactional() {
        let mut cache = ImmutableInputCache::default();
        let original = key(0);
        cache.insert(0, original, &[16], 7);
        for changed in [
            ImmutableInputKey {
                identity: 2,
                ..original
            },
            ImmutableInputKey {
                offset: 8,
                ..original
            },
            ImmutableInputKey {
                bytes: 8,
                ..original
            },
            ImmutableInputKey {
                dtype: 2,
                ..original
            },
        ] {
            assert!(cache.get_or_bind(0, &changed, &[16]).is_none());
            assert_eq!(cache.get_or_bind(0, &original, &[16]), Some(&7));
        }
        assert!(cache.get_or_bind(0, &original, &[4, 4]).is_none());
        assert_eq!(cache.get_or_bind(0, &original, &[16]), Some(&7));
        assert!(cache.get_or_bind(1, &original, &[4, 4]).is_none());
        assert_eq!(cache.slots.len(), 1);
    }
}
