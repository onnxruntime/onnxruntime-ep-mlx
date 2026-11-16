//! Persistent no-copy wraps of borrowed shared-buffer K/V caches.
//!
//! Compiled decode reads the valid prefix of every fixed-capacity GQA K/V buffer that the caller
//! owns. Registering host memory with Metal (`newBufferWithBytesNoCopy`) costs time proportional to
//! the wrapped bytes, so re-wrapping each prefix every token dominated long-context decode. A buffer
//! that stays in place across tokens is wrapped whole once and sliced per token instead.
//!
//! A no-copy Metal buffer pins the physical pages it was created over: if the owner unmaps the range
//! and a new allocation lands at the same address, the old wrap silently reads the old pages. Each
//! wrap therefore records the VM object identity (object id and offset) of its first and last page.
//! [`KvWraps::prune`] runs at the start of every compute and drops wraps whose identity changed, so a
//! stale wrap is never read and freed pages stay pinned only until the plan next runs. The pinned
//! object cannot be destroyed while the wrap lives, so another allocation cannot reuse its id.

use std::collections::HashMap;
use std::os::raw::c_void;

use crate::mlx::Array;
use crate::sys::mlx as mlxsys;

const PAGE: usize = 16384;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct PageId {
    object: u64,
    offset: u64,
}

#[repr(C)]
#[derive(Default)]
struct VmPageInfoBasic {
    disposition: i32,
    ref_count: i32,
    object_id: u64,
    offset: u64,
    depth: i32,
    pad: i32,
}

unsafe extern "C" {
    static mach_task_self_: u32;
    fn mach_vm_page_info(
        task: u32,
        address: u64,
        flavor: i32,
        info: *mut i32,
        count: *mut u32,
    ) -> i32;
}

/// Identity of the anonymous VM object page backing `addr`; `None` when the page has no object yet
/// or lives below a shadow chain (copy-on-write), where top-level identity does not pin the pages.
fn page_id(addr: usize) -> Option<PageId> {
    const VM_PAGE_INFO_BASIC: i32 = 1;
    let mut info = VmPageInfoBasic::default();
    let mut count = (std::mem::size_of::<VmPageInfoBasic>() / std::mem::size_of::<i32>()) as u32;
    let rc = unsafe {
        mach_vm_page_info(
            mach_task_self_,
            addr as u64,
            VM_PAGE_INFO_BASIC,
            (&mut info as *mut VmPageInfoBasic).cast(),
            &mut count,
        )
    };
    (rc == 0 && info.object_id != 0 && info.depth == 0).then_some(PageId {
        object: info.object_id,
        offset: info.offset,
    })
}

fn identity(ptr: usize, bytes: usize) -> Option<[PageId; 2]> {
    Some([page_id(ptr)?, page_id(ptr + bytes - 1)?])
}

struct Entry {
    ptr: usize,
    bytes: usize,
    identity: [PageId; 2],
    array: Array,
}

/// Per-plan persistent wraps keyed by ctx input index.
#[derive(Default)]
pub(crate) struct KvWraps {
    entries: HashMap<usize, Entry>,
    /// Buffer each input carried on its previous decode. A wrap is created only when a buffer is
    /// seen twice in a row, so interleaved generators sharing a plan keep the per-token prefix wrap
    /// instead of re-wrapping whole buffers every token.
    last_seen: HashMap<usize, usize>,
}

impl KvWraps {
    /// Drop wraps whose pages may no longer back their address. Call before reading any wrap.
    pub(crate) fn prune(&mut self) {
        self.entries
            .retain(|_, e| identity(e.ptr, e.bytes) == Some(e.identity));
    }

    /// The whole-buffer no-copy wrap of ctx input `index` at `data`, if it is (or now becomes)
    /// persistent. `None` leaves the caller on its per-token wrap.
    pub(crate) fn get(
        &mut self,
        index: usize,
        data: *const c_void,
        shape: &[i32],
        dtype: mlxsys::mlx_dtype,
    ) -> Option<&Array> {
        let ptr = data as usize;
        let bytes = shape
            .iter()
            .try_fold(unsafe { mlxsys::mlx_dtype_size(dtype) }, |n, &d| {
                n.checked_mul(usize::try_from(d).ok()?)
            })?;
        let hit = self
            .entries
            .get(&index)
            .is_some_and(|e| e.ptr == ptr && e.bytes == bytes);
        if !hit {
            self.entries.remove(&index);
            let repeat = self.last_seen.insert(index, ptr) == Some(ptr);
            if !repeat || bytes == 0 || !ptr.is_multiple_of(PAGE) {
                return None;
            }
            let identity = identity(ptr, bytes)?;
            let array = Array::from_data_managed(data, shape, dtype);
            // MLX copies a buffer Metal refuses to wrap; a cached copy would go stale.
            if array.data_bytes() as usize != ptr {
                return None;
            }
            self.entries.insert(
                index,
                Entry {
                    ptr,
                    bytes,
                    identity,
                    array,
                },
            );
        }
        self.entries.get(&index).map(|e| &e.array)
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
        let mut wraps = KvWraps::default();
        assert!(wraps.get(0, p, &shape, dtype).is_none(), "first sighting");
        let first = wraps
            .get(0, p, &shape, dtype)
            .expect("second sighting wraps");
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
    fn alternating_buffers_are_not_wrapped() {
        let bytes = 2 * PAGE;
        let a = map(bytes, std::ptr::null_mut(), false);
        let b = map(bytes, std::ptr::null_mut(), false);
        for p in [a, b] {
            unsafe { std::ptr::write_bytes(p.cast::<u8>(), 1, bytes) };
        }
        let shape = [i32::try_from(bytes / 2).unwrap()];
        let dtype = mlxsys::mlx_dtype__MLX_FLOAT16;
        let mut wraps = KvWraps::default();
        for p in [a, b, a, b] {
            assert!(wraps.get(0, p, &shape, dtype).is_none());
        }
        for p in [a, b] {
            unsafe { libc::munmap(p, bytes) };
        }
    }
}
