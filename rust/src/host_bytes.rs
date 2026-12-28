//! Immutable host bytes behind constant initializers: a heap copy or a read-only file window.
//!
//! External-data initializers are mapped directly from the model's data file instead of being
//! copied. Each window starts on a Metal page boundary and covers whole pages, so MLX can import
//! it with `newBufferWithBytesNoCopy`; the tensor is then a byte-offset view into that buffer,
//! which needs only element alignment. Clean file pages stay reclaimable by the OS.
//!
//! Windows are weakly interned by file identity (device, inode, size, mtime) plus range, so
//! sessions over one model share pages while a rewritten file maps afresh. As with ORT's own
//! external-data mapping, the file must not be truncated in place while a session uses it.

use std::collections::HashMap;
use std::ops::Deref;
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// Metal's no-copy import requires a 16 KiB-aligned base and whole pages on Apple silicon.
const METAL_PAGE: usize = 16384;

pub(crate) enum HostBytes {
    Heap(Vec<u8>),
    Mapped(FileWindow),
}

impl From<Vec<u8>> for HostBytes {
    fn from(bytes: Vec<u8>) -> Self {
        Self::Heap(bytes)
    }
}

impl Deref for HostBytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Self::Heap(bytes) => bytes,
            // SAFETY: the window maps `delta + len` readable bytes and lives as long as `self`.
            Self::Mapped(w) => unsafe {
                std::slice::from_raw_parts(w.base.as_ptr().add(w.delta), w.len)
            },
        }
    }
}

impl HostBytes {
    /// Page-aligned backing `(base, whole-page length, tensor byte offset)` for a mapped window.
    pub(crate) fn window(&self) -> Option<(*const u8, usize, usize)> {
        match self {
            Self::Heap(_) => None,
            Self::Mapped(w) => Some((w.base.as_ptr(), w.map_len, w.delta)),
        }
    }

    /// Folds the underlying bytes in 64 KiB chunks directly from the heap buffer or read-only
    /// `mmap` slice without retaining an open file descriptor.
    pub(crate) fn fold_chunks<T>(&self, mut acc: T, mut f: impl FnMut(T, &[u8]) -> T) -> Option<T> {
        match self {
            Self::Heap(bytes) => Some(f(acc, bytes)),
            Self::Mapped(_) => {
                for chunk in self.chunks(64 * 1024) {
                    acc = f(acc, chunk);
                }
                Some(acc)
            }
        }
    }
}

pub(crate) struct FileWindow {
    base: NonNull<u8>,
    map_len: usize,
    delta: usize,
    len: usize,
}

// SAFETY: the mapping is read-only and unmapped only when the last owner drops.
unsafe impl Send for FileWindow {}
unsafe impl Sync for FileWindow {}

impl Drop for FileWindow {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.base.as_ptr().cast(), self.map_len) };
    }
}

#[derive(Hash, PartialEq, Eq, Clone, Copy)]
struct FileKey {
    dev: u64,
    ino: u64,
    size: u64,
    mtime: (i64, i64),
}

#[derive(Hash, PartialEq, Eq)]
struct WindowKey {
    file: FileKey,
    offset: u64,
    len: usize,
    shared: bool,
}

#[derive(Default)]
struct WindowIndex {
    windows: HashMap<WindowKey, Weak<HostBytes>>,
}

static WINDOWS: OnceLock<Mutex<WindowIndex>> = OnceLock::new();

pub(crate) fn mapping_enabled() -> bool {
    !std::env::var_os("ONNXRUNTIME_EP_MLX_NO_MAPPED_INITIALIZERS").is_some_and(|value| value != "0")
}

/// Map `len` bytes at `offset` of `path` read-only, or `None` when mapping is disabled.
pub(crate) fn map_file_range(
    path: &Path,
    offset: u64,
    len: usize,
    shared: bool,
) -> Result<Option<Arc<HostBytes>>, String> {
    if !mapping_enabled() || len == 0 {
        return Ok(None);
    }
    let context = || {
        format!(
            "external initializer data {} at offset {offset}",
            path.display()
        )
    };
    let file = std::fs::File::open(path).map_err(|e| {
        format!(
            "{}: cannot open file ({e}); keep external data next to the model",
            context()
        )
    })?;
    let meta = file
        .metadata()
        .map_err(|e| format!("{}: cannot stat file ({e})", context()))?;
    let end = offset
        .checked_add(len as u64)
        .filter(|&end| end <= meta.len())
        .ok_or_else(|| {
            format!(
                "{}: {len} bytes exceed the {}-byte file; regenerate the model's external data",
                context(),
                meta.len()
            )
        })?;
    let file_key = FileKey {
        dev: meta.dev(),
        ino: meta.ino(),
        size: meta.len(),
        mtime: (meta.mtime(), meta.mtime_nsec()),
    };
    let key = WindowKey {
        file: file_key,
        offset,
        len,
        shared,
    };
    let mut index = WINDOWS
        .get_or_init(|| Mutex::new(WindowIndex::default()))
        .lock()
        .map_err(|_| "MLX: mapped initializer index is poisoned")?;
    if let Some(existing) = index.windows.get(&key).and_then(Weak::upgrade) {
        return Ok(Some(existing));
    }
    let page = METAL_PAGE.max(unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize);
    let start = offset - offset % page as u64;
    let delta = (offset - start) as usize;
    let map_len = usize::try_from(end - start)
        .ok()
        .and_then(|span| span.checked_next_multiple_of(page))
        .ok_or_else(|| format!("{}: mapping length overflows", context()))?;
    let base = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            map_len,
            libc::PROT_READ,
            if shared {
                libc::MAP_SHARED
            } else {
                libc::MAP_PRIVATE
            },
            std::os::fd::AsRawFd::as_raw_fd(&file),
            start as libc::off_t,
        )
    };
    if base == libc::MAP_FAILED {
        return Err(format!(
            "{}: mmap failed ({}); set ONNXRUNTIME_EP_MLX_NO_MAPPED_INITIALIZERS=1 to copy instead",
            context(),
            std::io::Error::last_os_error()
        ));
    }
    let bytes = Arc::new(HostBytes::Mapped(FileWindow {
        base: NonNull::new(base.cast()).expect("successful mmap returns a non-null address"),
        map_len,
        delta,
        len,
    }));
    index.windows.retain(|_, value| value.strong_count() != 0);
    index.windows.insert(key, Arc::downgrade(&bytes));
    Ok(Some(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn temp_file(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!("mlx-ep-{}-{name}", std::process::id()));
        std::fs::File::create(&path)
            .unwrap()
            .write_all(bytes)
            .unwrap();
        path
    }

    #[test]
    fn windows_are_page_aligned_shared_and_bounded() {
        let data: Vec<u8> = (0..70_000u32).map(|i| i as u8).collect();
        let path = temp_file("window", &data);
        let first = map_file_range(&path, 20_032, 30_000, false)
            .unwrap()
            .unwrap();
        assert_eq!(&first[..], &data[20_032..50_032]);
        let (base, map_len, delta) = first.window().unwrap();
        assert!((base as usize).is_multiple_of(METAL_PAGE) && map_len.is_multiple_of(METAL_PAGE));
        assert_eq!(delta, 20_032 % METAL_PAGE);
        let same = map_file_range(&path, 20_032, 30_000, false)
            .unwrap()
            .unwrap();
        assert!(Arc::ptr_eq(&first, &same));
        assert!(map_file_range(&path, 60_000, 10_001, false).is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn rewritten_file_maps_new_contents() {
        let path = temp_file("rewrite", &[1; 32768]);
        let old = map_file_range(&path, 0, 32768, false).unwrap().unwrap();
        std::fs::remove_file(&path).unwrap();
        temp_file("rewrite", &[2; 40000]);
        let new = map_file_range(&path, 0, 32768, false).unwrap().unwrap();
        assert!(!Arc::ptr_eq(&old, &new));
        assert!(old.iter().all(|&b| b == 1) && new.iter().all(|&b| b == 2));
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn shared_and_private_windows_are_interned_separately() {
        let bytes = vec![3; 32768];
        let path = temp_file("mapping-mode", &bytes);
        let private = map_file_range(&path, 16, 20000, false).unwrap().unwrap();
        let shared = map_file_range(&path, 16, 20000, true).unwrap().unwrap();
        let shared_again = map_file_range(&path, 16, 20000, true).unwrap().unwrap();
        assert!(!Arc::ptr_eq(&private, &shared));
        assert!(Arc::ptr_eq(&shared, &shared_again));
        std::fs::remove_file(path).unwrap();
        assert_eq!(&shared[..], &private[..]);
    }

    #[test]
    fn fold_chunks_matches_heap_and_mapped_across_chunks_and_unlink() {
        // Heap bytes
        let heap = HostBytes::Heap(vec![1u8, 2, 3, 4, 5, 6]);
        let collected = heap
            .fold_chunks(Vec::new(), |mut out, chunk| {
                out.extend_from_slice(chunk);
                out
            })
            .unwrap();
        assert_eq!(collected, &[1u8, 2, 3, 4, 5, 6]);

        // Mapped bytes spanning >2 64 KiB chunks at an unaligned file offset, even after unlink
        // and path rewrite to a new inode.
        let total = 180_000usize;
        let data: Vec<u8> = (0..total).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
        let path = temp_file("fold-chunks", &data);
        let offset = 19_006u64;
        let len = 140_002usize;
        let mapped = map_file_range(&path, offset, len, false).unwrap().unwrap();

        // Replace path with a different inode before folding; mmap must stay pinned to the original inode.
        std::fs::remove_file(&path).unwrap();
        temp_file("fold-chunks", &[0xAAu8; 4096]);

        let mut chunk_count = 0usize;
        let folded = mapped
            .fold_chunks(Vec::with_capacity(len), |mut out, chunk| {
                assert_eq!(chunk.len() % 2, 0);
                chunk_count += 1;
                out.extend_from_slice(chunk);
                out
            })
            .unwrap();
        assert!(chunk_count >= 3);
        assert_eq!(folded, &data[offset as usize..offset as usize + len]);
        assert_eq!(folded, &mapped[..]);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn mapped_windows_do_not_retain_open_file_descriptors() {
        use std::collections::HashSet;

        let mut paths = Vec::new();
        let mut mapped_inodes = HashSet::new();
        let mut windows = Vec::new();
        for i in 0..64u8 {
            let payload = vec![i.wrapping_add(1); 32_768];
            let path = temp_file(&format!("no-fd-leak-{i}"), &payload);
            let meta = std::fs::metadata(&path).unwrap();
            mapped_inodes.insert((meta.dev(), meta.ino()));
            let win = map_file_range(&path, 0, payload.len(), false)
                .unwrap()
                .unwrap();
            windows.push((i.wrapping_add(1), win));
            paths.push(path);
        }

        // Inspect every open fd in `/dev/fd` (macOS) or `/proc/self/fd` (Linux) and verify
        // zero open descriptors reference any of the 64 live mapped files.
        let fd_dir = if Path::new("/dev/fd").exists() {
            Path::new("/dev/fd")
        } else {
            Path::new("/proc/self/fd")
        };
        let mut retained = 0usize;
        for entry in std::fs::read_dir(fd_dir).unwrap() {
            let Ok(entry) = entry else {
                continue;
            };
            let Ok(fd) = entry.file_name().to_string_lossy().parse::<libc::c_int>() else {
                continue;
            };
            let mut st = std::mem::MaybeUninit::<libc::stat>::zeroed();
            if unsafe { libc::fstat(fd, st.as_mut_ptr()) } == 0 {
                let st = unsafe { st.assume_init() };
                if mapped_inodes.contains(&(st.st_dev as u64, st.st_ino)) {
                    retained += 1;
                }
            }
        }
        assert_eq!(
            retained, 0,
            "FileWindow must not retain open file descriptors after mmap"
        );

        // Verify all 64 mappings remain readable via both Deref and fold_chunks.
        for (expected, win) in &windows {
            assert_eq!(win.len(), 32_768);
            assert!(win.iter().all(|&b| b == *expected));
            let ok = win
                .fold_chunks(true, |acc, chunk| {
                    acc && chunk.iter().all(|&b| b == *expected)
                })
                .unwrap();
            assert!(ok);
        }
        for path in paths {
            std::fs::remove_file(path).unwrap();
        }
    }
}
