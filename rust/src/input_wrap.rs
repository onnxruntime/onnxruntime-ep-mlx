//! Persistent no-copy wraps of explicitly registered input backings.
//! Stock ORT shared-K/V buffers retain their separate VM identity mechanism.
//!
//! Compiled decode reads the valid prefix of every fixed-capacity GQA K/V buffer that the caller
//! owns. Registering host memory with Metal (`newBufferWithBytesNoCopy`) costs time proportional to
//! the wrapped bytes, so re-wrapping each prefix every token dominated long-context decode. A buffer
//! that stays in place across tokens is wrapped whole once and sliced per token instead.
//!
//! A no-copy Metal buffer pins the physical pages it was created over: if the owner replaces any
//! part of the range (`munmap` plus a new mapping at the same address, or `MAP_FIXED` over interior
//! pages), the old wrap silently reads the old pages. Each wrap therefore records the VM object
//! identity (object id and offset) of every map entry covering its whole range. Replacing any
//! pages splits the entry and introduces a different object. [`InputWraps::prune`] runs at the start
//! of every compute and drops wraps whose identity changed, so a stale wrap is never read and freed
//! pages stay pinned only until the plan next runs. A Metal wrap does not keep the VM object alive,
//! and a freed object's id is reused, so each wrap also holds a Mach memory entry over its range:
//! the objects it records stay alive, and no replacement can carry their ids.

use std::collections::HashMap;
use std::os::raw::c_void;

use crate::mlx::Array;
use crate::sys::mlx as mlxsys;

const PAGE: usize = 16384;

/// A run of the wrapped range backed by consecutive offsets of one VM object.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Segment {
    object: u64,
    offset: u64,
    len: u64,
}

/// `vm_region_submap_short_info_64` (`<mach/vm_region.h>` packs it to 4 bytes). Unlike the full
/// submap info it does not count resident pages, which costs tens of microseconds per wired
/// multi-megabyte cache on every compute.
#[repr(C, packed(4))]
#[derive(Default)]
struct RegionInfo {
    protection: i32,
    max_protection: i32,
    inheritance: u32,
    offset: u64,
    user_tag: u32,
    ref_count: u32,
    shadow_depth: u16,
    external_pager: u8,
    share_mode: u8,
    is_submap: i32,
    behavior: i32,
    object_id: u32,
    user_wired_count: u16,
}

/// `vm_page_info_basic` (`<mach/vm_page_info.h>`).
#[repr(C)]
#[derive(Default)]
struct PageInfo {
    disposition: i32,
    ref_count: i32,
    object_id: u64,
    offset: u64,
    depth: i32,
    pad: i32,
}

const VM_PAGE_INFO_BASIC: i32 = 1;

unsafe extern "C" {
    static mach_task_self_: u32;
    fn mach_vm_region_recurse(
        task: u32,
        address: *mut u64,
        size: *mut u64,
        depth: *mut u32,
        info: *mut i32,
        count: *mut u32,
    ) -> i32;
    fn mach_make_memory_entry_64(
        task: u32,
        size: *mut u64,
        offset: u64,
        permission: i32,
        handle: *mut u32,
        parent: u32,
    ) -> i32;
    fn mach_port_deallocate(task: u32, name: u32) -> i32;
    fn mach_vm_page_info(
        task: u32,
        address: u64,
        flavor: i32,
        info: *mut i32,
        count: *mut u32,
    ) -> i32;
}

fn count_of<T>() -> u32 {
    (std::mem::size_of::<T>() / std::mem::size_of::<i32>()) as u32
}

/// Full 64-bit identity of the VM object mapped at `addr` (region info truncates it to 32 bits).
fn object_at(addr: u64) -> Option<u64> {
    let mut info = PageInfo::default();
    let mut count = count_of::<PageInfo>();
    let rc = unsafe {
        mach_vm_page_info(
            mach_task_self_,
            addr,
            VM_PAGE_INFO_BASIC,
            (&mut info as *mut PageInfo).cast(),
            &mut count,
        )
    };
    (rc == 0 && info.object_id != 0).then_some(info.object_id)
}

/// The top-level VM objects backing `[ptr, ptr + bytes)`. `None` when any part is unmapped, not yet
/// backed by an object, or a submap. A shadow chain is accepted: Metal wires the range for write,
/// which copies every page into the top-level object the wrap then pins.
fn identity(ptr: usize, bytes: usize) -> Option<Vec<Segment>> {
    let end = (ptr as u64).checked_add(bytes as u64)?;
    let mut addr = ptr as u64;
    let mut segments: Vec<Segment> = Vec::new();
    while addr < end {
        let (mut start, mut size, mut depth) = (addr, 0u64, 0u32);
        let mut info = RegionInfo::default();
        let mut count = count_of::<RegionInfo>();
        let rc = unsafe {
            mach_vm_region_recurse(
                mach_task_self_,
                &mut start,
                &mut size,
                &mut depth,
                (&mut info as *mut RegionInfo).cast(),
                &mut count,
            )
        };
        if rc != 0 || start > addr || info.object_id == 0 || { info.is_submap } != 0 {
            return None;
        }
        let stop = start.checked_add(size)?.min(end);
        let offset = info.offset + (addr - start);
        let len = stop - addr;
        let object = object_at(addr)?;
        match segments.last_mut() {
            Some(last) if last.object == object && last.offset + last.len == offset => {
                last.len += len
            }
            _ => segments.push(Segment {
                object,
                offset,
                len,
            }),
        }
        addr = stop;
    }
    Some(segments)
}

/// Mach memory entries holding references to the VM objects backing a range.
struct Pins(Vec<u32>);

impl Pins {
    fn new(ptr: usize, bytes: usize) -> Option<Self> {
        const VM_PROT_READ_WRITE: i32 = 0x3;
        let mut pins = Self(Vec::new());
        let (mut addr, end) = (ptr as u64, (ptr as u64).checked_add(bytes as u64)?);
        while addr < end {
            // Truncated at the end of the map entry containing `addr`.
            let (mut size, mut handle) = (end - addr, 0u32);
            let rc = unsafe {
                mach_make_memory_entry_64(
                    mach_task_self_,
                    &mut size,
                    addr,
                    VM_PROT_READ_WRITE,
                    &mut handle,
                    0,
                )
            };
            if rc != 0 || size == 0 {
                return None;
            }
            pins.0.push(handle);
            addr += size;
        }
        Some(pins)
    }
}

impl Drop for Pins {
    fn drop(&mut self) {
        for &handle in &self.0 {
            unsafe { mach_port_deallocate(mach_task_self_, handle) };
        }
    }
}

/// The exact contiguous layout represented by a native wrap. Equal byte extents
/// do not imply equal Array metadata.
struct WrapDescriptor {
    ptr: usize,
    bytes: usize,
    shape: Vec<i32>,
    dtype: mlxsys::mlx_dtype,
}

impl WrapDescriptor {
    fn matches(&self, ptr: usize, bytes: usize, shape: &[i32], dtype: mlxsys::mlx_dtype) -> bool {
        self.ptr == ptr && self.bytes == bytes && self.shape == shape && self.dtype == dtype
    }
}

struct Entry {
    descriptor: WrapDescriptor,
    backing: WrapBacking,
}
enum WrapBacking {
    Vm {
        array: Array,
        identity: Vec<Segment>,
        _pins: Pins,
    },
    #[cfg(nxrt_resources)]
    Owned {
        // Release Data before this cache's owner. Escaped Data and the native
        // buffer independently hold the same real owner through completion.
        // None remembers native UNSUPPORTED for this exact owner/layout, so
        // retrying an ineligible input never clones/imports on every token.
        array: Option<Array>,
        owner: std::sync::Arc<crate::resources::InputOwner>,
    },
}
impl Entry {
    fn array(&self) -> Option<&Array> {
        match &self.backing {
            WrapBacking::Vm { array, .. } => Some(array),
            #[cfg(nxrt_resources)]
            WrapBacking::Owned { array, .. } => array.as_ref(),
        }
    }
}

/// Per-plan mutable input wraps keyed by positional context input index.
/// Registered ownership is never inferred from an address or model/op identity.
#[derive(Default)]
pub(crate) struct InputWraps {
    entries: HashMap<usize, Entry>,
    /// Repetition controls admission timing only, never ownership identity.
    /// Interleaved callers avoid rebuilding whole native wraps every invocation.
    last_seen: HashMap<usize, WrapDescriptor>,
}

impl InputWraps {
    /// Reuse geometry storage when callers alternate backing addresses. This
    /// admission heuristic reuses the existing per-input shape capacity.
    fn repeated(
        &mut self,
        index: usize,
        ptr: usize,
        bytes: usize,
        shape: &[i32],
        dtype: mlxsys::mlx_dtype,
    ) -> bool {
        use std::collections::hash_map::Entry;
        match self.last_seen.entry(index) {
            Entry::Occupied(mut entry) => {
                if entry.get().matches(ptr, bytes, shape, dtype) {
                    return true;
                }
                let previous = entry.get_mut();
                previous.ptr = ptr;
                previous.bytes = bytes;
                previous.dtype = dtype;
                previous.shape.clear();
                previous.shape.extend_from_slice(shape);
                false
            }
            Entry::Vacant(entry) => {
                entry.insert(WrapDescriptor {
                    ptr,
                    bytes,
                    shape: shape.to_vec(),
                    dtype,
                });
                false
            }
        }
    }
    /// Drop wraps whose pages may no longer back their address. Call before reading any wrap.
    pub(crate) fn prune(&mut self) {
        self.entries.retain(|_, e| match &e.backing {
            WrapBacking::Vm {
                identity: original, ..
            } => identity(e.descriptor.ptr, e.descriptor.bytes).as_ref() == Some(original),
            #[cfg(nxrt_resources)]
            WrapBacking::Owned { .. } => true, // Certified physical stability, not Mach polling.
        });
    }

    /// The whole-buffer no-copy wrap of ctx input `index` at `data`, if it is (or now becomes)
    /// persistent, and whether this call created it. `None` leaves the caller on its per-token
    /// wrap.
    pub(crate) fn registered(
        &mut self,
        index: usize,
        data: *const c_void,
        shape: &[i32],
        dtype: mlxsys::mlx_dtype,
        resources: &crate::resources::OperationResources,
    ) -> Result<Option<(&Array, bool)>, String> {
        if !resources.has_input_backing_api() {
            return Ok(None);
        }
        #[cfg(not(nxrt_resources))]
        {
            let _ = (index, data, shape, dtype);
            Ok(None)
        }
        #[cfg(nxrt_resources)]
        {
            let ptr = data as usize;
            let Some(bytes) = shape
                .iter()
                .try_fold(unsafe { mlxsys::mlx_dtype_size(dtype) }, |n, &d| {
                    n.checked_mul(usize::try_from(d).ok()?)
                })
            else {
                return Err(format!(
                    "MLX input {index}: shape {shape:?} cannot represent a persistent wrap byte extent"
                ));
            };
            let hit = if let Some(entry) = self.entries.get(&index) {
                if entry.descriptor.matches(ptr, bytes, shape, dtype) {
                    match &entry.backing {
                        WrapBacking::Owned { owner, .. } => {
                            resources.same_input_backing(index, owner)?
                        }
                        WrapBacking::Vm { .. } => false,
                    }
                } else {
                    false
                }
            } else {
                false
            };
            if !hit {
                self.entries.remove(&index);
                let repeat = self.repeated(index, ptr, bytes, shape, dtype);
                if !repeat || bytes == 0 {
                    return Ok(None);
                }
                // Pointer/layout repetition controls only admission timing. The
                // current checked owner is the sole lifetime/identity authority.
                let Some(owner) = resources.retain_input_backing(index)? else {
                    return Ok(None);
                };
                let array = owner.import(shape, dtype)?;
                if array
                    .as_ref()
                    .is_some_and(|array| array.data_bytes() as usize != ptr)
                {
                    return Err(format!(
                        "MLX input {index}: retained native import changed the checked origin pointer; reject caching a copied mutable input"
                    ));
                }
                self.entries.insert(
                    index,
                    Entry {
                        descriptor: WrapDescriptor {
                            ptr,
                            bytes,
                            shape: shape.to_vec(),
                            dtype,
                        },
                        backing: WrapBacking::Owned { array, owner },
                    },
                );
            }
            Ok(self
                .entries
                .get(&index)
                .and_then(|entry| entry.array().map(|array| (array, !hit))))
        }
    }

    pub(crate) fn unmanaged_kv(
        &mut self,
        index: usize,
        data: *const c_void,
        shape: &[i32],
        dtype: mlxsys::mlx_dtype,
    ) -> Option<(&Array, bool)> {
        let ptr = data as usize;
        let bytes = shape
            .iter()
            .try_fold(unsafe { mlxsys::mlx_dtype_size(dtype) }, |n, &d| {
                n.checked_mul(usize::try_from(d).ok()?)
            })?;
        let hit = self.entries.get(&index).is_some_and(|e| {
            matches!(&e.backing, WrapBacking::Vm { .. })
                && e.descriptor.matches(ptr, bytes, shape, dtype)
        });
        if !hit {
            self.entries.remove(&index);
            let repeat = self.repeated(index, ptr, bytes, shape, dtype);
            if !repeat || bytes == 0 || !ptr.is_multiple_of(PAGE) {
                return None;
            }
            let array = Array::from_data_managed(data, shape, dtype);
            // MLX copies a buffer Metal refuses to wrap; a cached copy would go stale.
            if array.data_bytes() as usize != ptr {
                return None;
            }
            // Pin, then read identity: wrapping and pinning may resolve the range's backing.
            let pins = Pins::new(ptr, bytes)?;
            let identity = identity(ptr, bytes)?;
            self.entries.insert(
                index,
                Entry {
                    descriptor: WrapDescriptor {
                        ptr,
                        bytes,
                        shape: shape.to_vec(),
                        dtype,
                    },
                    backing: WrapBacking::Vm {
                        array,
                        identity,
                        _pins: pins,
                    },
                },
            );
        }
        self.entries
            .get(&index)
            .and_then(|entry| entry.array().map(|array| (array, !hit)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(bytes: usize, at: *mut c_void, fixed: bool) -> *mut c_void {
        let flags = libc::MAP_ANON | libc::MAP_PRIVATE | if fixed { libc::MAP_FIXED } else { 0 };
        let p = unsafe { libc::mmap(at, bytes, libc::PROT_READ | libc::PROT_WRITE, flags, -1, 0) };
        assert_ne!(p, libc::MAP_FAILED);
        p
    }

    #[test]
    fn wraps_persist_and_drop_when_pages_are_replaced() {
        let bytes = 4 * PAGE;
        let p = map(bytes, std::ptr::null_mut(), false);
        unsafe { std::ptr::write_bytes(p.cast::<u8>(), 1, bytes) };
        let shape = [i32::try_from(bytes / 2).unwrap()];
        let dtype = mlxsys::mlx_dtype__MLX_FLOAT16;
        let mut wraps = InputWraps::default();
        assert!(
            wraps.unmanaged_kv(0, p, &shape, dtype).is_none(),
            "first sighting"
        );
        let (first, created) = wraps
            .unmanaged_kv(0, p, &shape, dtype)
            .expect("second sighting wraps");
        assert!(created);
        assert_eq!(first.data_bytes() as usize, p as usize, "no-copy");
        wraps.prune();
        assert!(
            wraps.entries.contains_key(&0),
            "unchanged pages keep the wrap"
        );

        unsafe { libc::munmap(p, bytes) };
        let q = map(bytes, p, true);
        assert_eq!(q, p);
        unsafe { std::ptr::write_bytes(q.cast::<u8>(), 2, bytes) };
        wraps.prune();
        assert!(wraps.entries.is_empty(), "replaced pages drop the wrap");
        unsafe { libc::munmap(q, bytes) };
    }

    #[test]
    fn replacing_an_interior_page_drops_the_wrap() {
        let bytes = 4 * PAGE;
        let p = map(bytes, std::ptr::null_mut(), false);
        unsafe { std::ptr::write_bytes(p.cast::<u8>(), 1, bytes) };
        let shape = [i32::try_from(bytes / 2).unwrap()];
        let dtype = mlxsys::mlx_dtype__MLX_FLOAT16;
        let mut wraps = InputWraps::default();
        assert!(wraps.unmanaged_kv(0, p, &shape, dtype).is_none());
        assert!(
            wraps
                .unmanaged_kv(0, p, &shape, dtype)
                .is_some_and(|(_, created)| created)
        );
        assert!(
            wraps
                .unmanaged_kv(0, p, &shape, dtype)
                .is_some_and(|(_, created)| !created)
        );

        let interior = unsafe { p.cast::<u8>().add(PAGE) }.cast::<c_void>();
        unsafe { libc::munmap(interior, PAGE) };
        assert_eq!(map(PAGE, interior, true), interior);
        unsafe { std::ptr::write_bytes(interior.cast::<u8>(), 2, PAGE) };
        wraps.prune();
        assert!(
            wraps.entries.is_empty(),
            "a replaced interior page drops the wrap"
        );
        unsafe { libc::munmap(p, bytes) };
    }

    #[test]
    fn equal_bytes_with_a_new_shape_do_not_reuse_old_metadata() {
        let bytes = 4 * PAGE;
        let p = map(bytes, std::ptr::null_mut(), false);
        unsafe { std::ptr::write_bytes(p.cast::<u8>(), 1, bytes) };
        let dtype = mlxsys::mlx_dtype__MLX_FLOAT16;
        let first_shape = [1, 1, i32::try_from(bytes / 2).unwrap(), 1];
        let next_shape = [1, 2, i32::try_from(bytes / 4).unwrap(), 1];
        let mut wraps = InputWraps::default();
        assert!(wraps.unmanaged_kv(0, p, &first_shape, dtype).is_none());
        assert!(wraps.unmanaged_kv(0, p, &first_shape, dtype).is_some());
        assert!(wraps.unmanaged_kv(0, p, &next_shape, dtype).is_none());
        let (array, created) = wraps.unmanaged_kv(0, p, &next_shape, dtype).unwrap();
        assert!(created);
        assert_eq!(array.shape(), next_shape.map(i64::from));
        assert!(!wraps.unmanaged_kv(0, p, &next_shape, dtype).unwrap().1);
        drop(wraps);
        assert_eq!(unsafe { libc::munmap(p, bytes) }, 0);
    }

    #[test]
    fn equal_bytes_with_a_new_dtype_do_not_reuse_old_metadata() {
        let bytes = 4 * PAGE;
        let p = map(bytes, std::ptr::null_mut(), false);
        unsafe { std::ptr::write_bytes(p.cast::<u8>(), 1, bytes) };
        let first_dtype = mlxsys::mlx_dtype__MLX_FLOAT16;
        let next_dtype = mlxsys::mlx_dtype__MLX_BFLOAT16;
        let shape = [i32::try_from(bytes / 2).unwrap()];
        let mut wraps = InputWraps::default();
        assert!(wraps.unmanaged_kv(0, p, &shape, first_dtype).is_none());
        assert!(wraps.unmanaged_kv(0, p, &shape, first_dtype).is_some());
        assert!(wraps.unmanaged_kv(0, p, &shape, next_dtype).is_none());
        let (array, created) = wraps.unmanaged_kv(0, p, &shape, next_dtype).unwrap();
        assert!(created);
        assert_eq!(array.dtype(), next_dtype);
        assert!(!wraps.unmanaged_kv(0, p, &shape, next_dtype).unwrap().1);
        drop(wraps);
        assert_eq!(unsafe { libc::munmap(p, bytes) }, 0);
    }

    #[test]
    fn alternating_buffers_are_not_wrapped() {
        let bytes = 2 * PAGE;
        let a = map(bytes, std::ptr::null_mut(), false);
        let b = map(bytes, std::ptr::null_mut(), false);
        for p in [a, b] {
            unsafe { std::ptr::write_bytes(p.cast::<u8>(), 1, bytes) };
        }
        let shape = [i32::try_from(bytes / 2).unwrap()];
        let dtype = mlxsys::mlx_dtype__MLX_FLOAT16;
        let mut wraps = InputWraps::default();
        for p in [a, b, a, b] {
            assert!(wraps.unmanaged_kv(0, p, &shape, dtype).is_none());
        }
        for p in [a, b] {
            unsafe { libc::munmap(p, bytes) };
        }
    }
}
