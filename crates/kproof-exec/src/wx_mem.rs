use std::ptr;

#[derive(Debug, thiserror::Error)]
pub enum MemError {
    #[error("empty code buffer cannot be loaded")]
    EmptyCode,
    #[error("OS memory allocation failed: {0}")]
    OsAlloc(String),
    #[error("OS memory protection change failed: {0}")]
    OsProtect(String),
}

#[cfg(windows)]
mod os {
    use super::MemError;
    use std::ffi::c_void;
    use std::ptr;
    use std::sync::OnceLock;

    const MEM_COMMIT: u32 = 0x1000;
    const MEM_RESERVE: u32 = 0x2000;
    const MEM_RELEASE: u32 = 0x8000;
    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_READONLY: u32 = 0x02;
    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_EXECUTE_READ: u32 = 0x20;

    #[repr(C)]
    struct SystemInfo {
        dw_oem_id: u32,
        dw_page_size: u32,
        lp_minimum_application_address: *mut c_void,
        lp_maximum_application_address: *mut c_void,
        dw_active_processor_mask: usize,
        dw_number_of_processors: u32,
        dw_processor_type: u32,
        dw_allocation_granularity: u32,
        w_processor_level: u16,
        w_processor_revision: u16,
    }

    #[cfg(test)]
    #[repr(C)]
    struct MemoryBasicInformation {
        base_address: *mut c_void,
        allocation_base: *mut c_void,
        allocation_protect: u32,
        #[cfg(target_pointer_width = "64")]
        partition_id: u16,
        region_size: usize,
        state: u32,
        protect: u32,
        type_: u32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetSystemInfo(lpSystemInfo: *mut SystemInfo);
        fn VirtualAlloc(
            lpAddress: *mut c_void,
            dwSize: usize,
            flAllocationType: u32,
            flProtect: u32,
        ) -> *mut c_void;
        fn VirtualProtect(
            lpAddress: *mut c_void,
            dwSize: usize,
            flNewProtect: u32,
            lpflOldProtect: *mut u32,
        ) -> i32;
        fn VirtualFree(lpAddress: *mut c_void, dwSize: usize, dwFreeType: u32) -> i32;
        #[cfg(test)]
        fn VirtualQuery(
            lpAddress: *const c_void,
            lpBuffer: *mut MemoryBasicInformation,
            dwLength: usize,
        ) -> usize;
        fn GetCurrentProcess() -> *mut c_void;
        fn FlushInstructionCache(
            hProcess: *mut c_void,
            lpBaseAddress: *const c_void,
            dwSize: usize,
        ) -> i32;
        fn SetErrorMode(uMode: u32) -> u32;
    }

    #[cfg(test)]
    pub fn query_page_prot(addr: *const u8) -> Option<u32> {
        let mut mbi: MemoryBasicInformation = unsafe { std::mem::zeroed() };
        let got = unsafe {
            VirtualQuery(
                addr as *const c_void,
                &mut mbi,
                std::mem::size_of::<MemoryBasicInformation>(),
            )
        };
        if got == 0 {
            None
        } else {
            Some(mbi.protect & 0xFF)
        }
    }

    #[cfg(test)]
    pub const PROT_NOACCESS: u32 = PAGE_NOACCESS;
    #[cfg(test)]
    pub const PROT_RO: u32 = PAGE_READONLY;
    #[cfg(test)]
    pub const PROT_RW: u32 = PAGE_READWRITE;
    #[cfg(test)]
    pub const PROT_RX: u32 = PAGE_EXECUTE_READ;
    #[cfg(test)]
    pub const PROT_RWX: u32 = 0x40;

    pub fn page_size() -> usize {
        static PAGE: OnceLock<usize> = OnceLock::new();
        *PAGE.get_or_init(|| unsafe {
            let mut info: SystemInfo = std::mem::zeroed();
            GetSystemInfo(&mut info);
            let ps = info.dw_page_size as usize;
            if ps >= 4096 && ps.is_power_of_two() {
                ps
            } else {
                4096
            }
        })
    }

    pub fn harden_worker_process() {
        disable_crash_dialogs();
    }

    pub fn disable_crash_dialogs() {
        // SEM_FAILCRITICALERRORS (0x0001) | SEM_NOGPFAULTERRORBOX (0x0002)
        unsafe {
            SetErrorMode(0x0001 | 0x0002);
        }
    }

    pub unsafe fn alloc_rw(size: usize) -> Result<*mut u8, MemError> {
        let p = VirtualAlloc(ptr::null_mut(), size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if p.is_null() {
            return Err(MemError::OsAlloc("VirtualAlloc(PAGE_READWRITE) returned NULL".into()));
        }
        Ok(p as *mut u8)
    }

    pub unsafe fn protect_rx(ptr_mem: *mut u8, size: usize) -> Result<(), MemError> {
        let mut old = 0u32;
        if VirtualProtect(ptr_mem as *mut c_void, size, PAGE_EXECUTE_READ, &mut old) == 0 {
            return Err(MemError::OsProtect("VirtualProtect(PAGE_EXECUTE_READ) failed".into()));
        }
        let _ = FlushInstructionCache(GetCurrentProcess(), ptr_mem as *const c_void, size);
        Ok(())
    }

    pub unsafe fn protect_noaccess(ptr_mem: *mut u8, size: usize) -> Result<(), MemError> {
        let mut old = 0u32;
        if VirtualProtect(ptr_mem as *mut c_void, size, PAGE_NOACCESS, &mut old) == 0 {
            return Err(MemError::OsProtect("VirtualProtect(PAGE_NOACCESS) failed".into()));
        }
        Ok(())
    }

    pub unsafe fn protect_ro(ptr_mem: *mut u8, size: usize) -> Result<(), MemError> {
        let mut old = 0u32;
        if VirtualProtect(ptr_mem as *mut c_void, size, PAGE_READONLY, &mut old) == 0 {
            return Err(MemError::OsProtect("VirtualProtect(PAGE_READONLY) failed".into()));
        }
        Ok(())
    }

    pub unsafe fn free_mem(ptr_mem: *mut u8, _size: usize) {
        let _ = VirtualFree(ptr_mem as *mut c_void, 0, MEM_RELEASE);
    }
}

#[cfg(unix)]
mod os {
    use super::MemError;
    use std::ffi::c_void;
    use std::ptr;
    use std::sync::OnceLock;

    pub fn page_size() -> usize {
        static PAGE: OnceLock<usize> = OnceLock::new();
        *PAGE.get_or_init(|| {
            let v = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            if v >= 4096 && (v as usize).is_power_of_two() {
                v as usize
            } else {
                4096
            }
        })
    }

    pub fn harden_worker_process() {
        unsafe {
            let zero_lim = libc::rlimit {
                rlim_cur: 0,
                rlim_max: 0,
            };
            let _ = libc::setrlimit(libc::RLIMIT_CORE, &zero_lim);
            let _ = libc::setrlimit(libc::RLIMIT_FSIZE, &zero_lim);
            let cpu_lim = libc::rlimit {
                rlim_cur: 10,
                rlim_max: 10,
            };
            let _ = libc::setrlimit(libc::RLIMIT_CPU, &cpu_lim);
            let as_lim = libc::rlimit {
                rlim_cur: 1024 * 1024 * 1024,
                rlim_max: 1024 * 1024 * 1024,
            };
            let _ = libc::setrlimit(libc::RLIMIT_AS, &as_lim);
            let fd_lim = libc::rlimit {
                rlim_cur: 64,
                rlim_max: 64,
            };
            let _ = libc::setrlimit(libc::RLIMIT_NOFILE, &fd_lim);
            #[cfg(target_os = "linux")]
            {
                let _ = libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);
            }
        }
    }

    pub unsafe fn alloc_rw(size: usize) -> Result<*mut u8, MemError> {
        let p = libc::mmap(
            ptr::null_mut(),
            size,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        );
        if p == libc::MAP_FAILED {
            return Err(MemError::OsAlloc("mmap(PROT_READ|PROT_WRITE) failed".into()));
        }
        Ok(p as *mut u8)
    }

    pub unsafe fn protect_rx(ptr_mem: *mut u8, size: usize) -> Result<(), MemError> {
        if libc::mprotect(ptr_mem as *mut c_void, size, libc::PROT_READ | libc::PROT_EXEC) != 0 {
            return Err(MemError::OsProtect("mprotect(PROT_READ|PROT_EXEC) failed".into()));
        }
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            extern "C" {
                fn sys_icache_invalidate(start: *const c_void, len: usize);
            }
            sys_icache_invalidate(ptr_mem as *const c_void, size);
        }
        #[cfg(all(target_arch = "aarch64", not(target_os = "macos")))]
        {
            // Flush D-cache to PoU and invalidate I-cache for freshly mapped AArch64 W^X code.
            extern "C" {
                fn __clear_cache(start: *mut c_void, end: *mut c_void);
            }
            __clear_cache(ptr_mem as *mut c_void, ptr_mem.add(size) as *mut c_void);
        }
        Ok(())
    }

    pub unsafe fn protect_noaccess(ptr_mem: *mut u8, size: usize) -> Result<(), MemError> {
        if libc::mprotect(ptr_mem as *mut c_void, size, libc::PROT_NONE) != 0 {
            return Err(MemError::OsProtect("mprotect(PROT_NONE) failed".into()));
        }
        Ok(())
    }

    pub unsafe fn protect_ro(ptr_mem: *mut u8, size: usize) -> Result<(), MemError> {
        if libc::mprotect(ptr_mem as *mut c_void, size, libc::PROT_READ) != 0 {
            return Err(MemError::OsProtect("mprotect(PROT_READ) failed".into()));
        }
        Ok(())
    }

    pub unsafe fn free_mem(ptr_mem: *mut u8, size: usize) {
        let _ = libc::munmap(ptr_mem as *mut c_void, size);
    }

    pub fn disable_crash_dialogs() {}

    #[cfg(all(test, target_os = "linux"))]
    pub fn query_linux_maps_perms(addr: *const u8) -> Option<String> {
        let target = addr as usize;
        let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
        for line in maps.lines() {
            let mut cols = line.split_whitespace();
            let range = cols.next()?;
            let perms = cols.next()?;
            let (lo_s, hi_s) = range.split_once('-')?;
            let lo = usize::from_str_radix(lo_s, 16).ok()?;
            let hi = usize::from_str_radix(hi_s, 16).ok()?;
            if target >= lo && target < hi {
                return Some(perms.to_string());
            }
        }
        None
    }
}

/// Suppress OS crash-reporting dialogs/pauses (e.g. Windows WER) in isolated worker subprocesses
/// so hardware guard-page access violations exit immediately with their exact OS fault status.
pub fn disable_crash_dialogs() {
    os::disable_crash_dialogs();
}

/// Apply best-effort OS process hardening inside the isolated `_worker` subprocess
/// (disable crash dialogs / core dumps, cap open FDs, and set `PR_SET_NO_NEW_PRIVS` on Linux).
pub fn harden_worker_process() {
    os::harden_worker_process();
}

/// Return the live host OS virtual memory page size (always a power of two >= 4096).
pub fn host_page_size() -> usize {
    os::page_size()
}

fn round_up_page(n: usize) -> Result<usize, MemError> {
    let p = os::page_size();
    if n == 0 {
        Ok(p)
    } else {
        n.checked_add(p - 1)
            .map(|v| v & !(p - 1))
            .ok_or_else(|| MemError::OsAlloc("page-rounded allocation size overflowed usize".into()))
    }
}

/// Strictly W^X executable code page: allocated RW, filled, and flipped to RX before returning.
/// Bracketed by BOTH a leading and a trailing `PAGE_NOACCESS` guard page, with unused `.text`
/// padding filled with architecture-native trap instructions (`0xCC` / `brk #0`).
/// When `rodata_offset` is provided (`load_split`), `.text` ends on an exact OS page boundary
/// and `.rodata` starts on the immediately following `PAGE_READONLY` / `PROT_READ` (strictly
/// non-executable) page — preserving exact RIP/PC-relative displacements while ensuring ZERO
/// `.rodata` bytes ever enter executable memory.
pub struct WxCodePage {
    base: *mut u8,
    entry_ptr: *mut u8,
    rodata_ptr: Option<*const u8>,
    code_alloc_size: usize,
    total_size: usize,
    code_len: usize,
}

// SAFETY: After `WxCodePage::load` / `load_split` completes, mapped `.text` is strictly `RX` (W^X),
// optional `.rodata` is strictly `RO` (non-executable), and guard pages are `NOACCESS`.
// Memory is freed only in `Drop` with exclusive `&mut self`.
unsafe impl Send for WxCodePage {}
unsafe impl Sync for WxCodePage {}

impl WxCodePage {
    /// Allocate a W^X executable page containing `code` (no `.rodata` split).
    ///
    /// # Safety
    /// `code` is mapped as executable machine code. Callers must ensure `code` has already passed
    /// `kproof_verify::verify` (prefer [`crate::VerifiedKernel::verify_and_load`] for safe Rust)
    /// or is executing inside an isolated worker subprocess.
    pub unsafe fn load(code: &[u8]) -> Result<Self, MemError> {
        unsafe { Self::load_split(code, None) }
    }

    /// Allocate W^X pages splitting executable `.text` (`code[..ro]`) onto `RX` pages and
    /// read-only `.rodata` (`code[ro..]`) onto strictly non-executable `RO` pages, bracketed by
    /// leading and trailing `PAGE_NOACCESS` guard pages.
    ///
    /// To preserve every RIP-relative (x86-64) and PC-relative (AArch64) offset without rewriting
    /// verified machine code, `code[..ro]` is placed at the tail of the `.text` page region so
    /// `entry_ptr + ro` lands on the exact OS page boundary where `.rodata` begins.
    ///
    /// # Safety
    /// Same requirements as [`WxCodePage::load`]; `rodata_offset`, if `Some(ro)`, must match the
    /// `ProofMap::rodata_offset` verified by `kproof_verify::verify` (`0 < ro < code.len()`).
    pub unsafe fn load_split(
        code: &[u8],
        rodata_offset: Option<usize>,
    ) -> Result<Self, MemError> {
        if code.is_empty() {
            return Err(MemError::EmptyCode);
        }
        let p = os::page_size();
        let (text_bytes, rodata_bytes) = match rodata_offset {
            Some(ro) => {
                if ro == 0 || ro >= code.len() {
                    return Err(MemError::OsAlloc(format!(
                        "invalid rodata_offset {ro} for code buffer of {} bytes",
                        code.len()
                    )));
                }
                (&code[..ro], Some(&code[ro..]))
            }
            None => (code, None),
        };
        let code_alloc_size = round_up_page(text_bytes.len())?;
        let rodata_alloc_size = match rodata_bytes {
            Some(rd) => round_up_page(rd.len())?,
            None => 0,
        };
        // Layout: [leading guard (p)] [RX .text (code_alloc_size)] [optional RO .rodata (rodata_alloc_size)] [trailing guard (p)]
        let total_size = p
            .checked_add(code_alloc_size)
            .and_then(|v| v.checked_add(rodata_alloc_size))
            .and_then(|v| v.checked_add(p))
            .ok_or_else(|| MemError::OsAlloc("WxCodePage total_size overflow".into()))?;
        unsafe {
            let base = os::alloc_rw(total_size)?;
            let text_region = base.add(p);
            // Fill the entire `.text` page region with architecture-native trap instructions.
            #[cfg(target_arch = "aarch64")]
            {
                let words = code_alloc_size / 4;
                let dst32 = text_region as *mut u32;
                for i in 0..words {
                    ptr::write(dst32.add(i), 0xD420_0000u32.to_le());
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            ptr::write_bytes(text_region, 0xCC, code_alloc_size);

            let (entry_ptr, rodata_ptr) = if let Some(rd) = rodata_bytes {
                // Place `.text` right up against the page boundary so `entry_ptr + text_bytes.len()`
                // lands on `text_region + code_alloc_size`, preserving exact RIP/PC-relative offsets.
                let entry_off = code_alloc_size - text_bytes.len();
                let ep = text_region.add(entry_off);
                ptr::copy_nonoverlapping(text_bytes.as_ptr(), ep, text_bytes.len());
                let rd_region = text_region.add(code_alloc_size);
                ptr::write_bytes(rd_region, 0, rodata_alloc_size);
                ptr::copy_nonoverlapping(rd.as_ptr(), rd_region, rd.len());
                (ep, Some(rd_region as *const u8))
            } else {
                ptr::copy_nonoverlapping(text_bytes.as_ptr(), text_region, text_bytes.len());
                (text_region, None)
            };

            if let Err(e) = os::protect_noaccess(base, p) {
                os::free_mem(base, total_size);
                return Err(e);
            }
            if let Err(e) = os::protect_noaccess(base.add(total_size - p), p) {
                os::free_mem(base, total_size);
                return Err(e);
            }
            if rodata_alloc_size > 0 {
                if let Err(e) = os::protect_ro(text_region.add(code_alloc_size), rodata_alloc_size) {
                    os::free_mem(base, total_size);
                    return Err(e);
                }
            }
            if let Err(e) = os::protect_rx(text_region, code_alloc_size) {
                os::free_mem(base, total_size);
                return Err(e);
            }
            Ok(Self {
                base,
                entry_ptr,
                rodata_ptr,
                code_alloc_size,
                total_size,
                code_len: text_bytes.len(),
            })
        }
    }

    pub fn code_ptr(&self) -> *const u8 {
        self.entry_ptr as *const u8
    }

    /// Pointer to the non-executable `RO` `.rodata` page, if loaded with `rodata_offset`.
    pub fn rodata_ptr(&self) -> Option<*const u8> {
        self.rodata_ptr
    }

    pub fn code_len(&self) -> usize {
        self.code_len
    }

    pub fn mapped_code_bytes(&self) -> usize {
        self.code_alloc_size
    }
}

/// Format a Linux `perf` JIT symbol map entry (`<hex_addr> <hex_size> kproof::<safe_name>\n`).
/// Sanitizes `name` to `[A-Za-z0-9_-]` (max 128 chars) so untrusted kernel names cannot inject
/// newlines or spoof extra lines in `/tmp/perf-<pid>.map`.
pub fn format_perf_map_line(name: &str, code_ptr: *const u8, code_len: usize) -> String {
    let safe_name: String = name
        .chars()
        .take(128)
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let sym = if safe_name.is_empty() {
        "kernel"
    } else {
        safe_name.as_str()
    };
    format!("{:x} {:x} kproof::{}\n", code_ptr as usize, code_len, sym)
}

/// Best-effort Linux `perf` / flamegraph JIT symbol registration (`/tmp/perf-<pid>.map`).
///
/// Strictly opt-in via `KPROOF_PERF_MAP=1` (or `true`/`yes`) on Linux so verified W^X kernels
/// appear as `kproof::<name>` instead of `[unknown]` in `perf record` / flamegraphs.
/// Opens `/tmp/perf-<pid>.map` with `O_NOFOLLOW | O_CLOEXEC` + mode `0o600` and verifies file
/// ownership (`euid`) so `/tmp` symlinks or foreign files are safely ignored.
pub fn register_perf_map_symbol(name: &str, code_ptr: *const u8, code_len: usize) {
    #[cfg(target_os = "linux")]
    {
        let enabled = std::env::var("KPROOF_PERF_MAP")
            .ok()
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
            .unwrap_or(false);
        if !enabled || code_ptr.is_null() || code_len == 0 {
            return;
        }
        let pid = std::process::id();
        let path = format!("/tmp/perf-{pid}.map");
        let _ = append_perf_map_entry(&path, name, code_ptr, code_len);
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (name, code_ptr, code_len);
    }
}

#[cfg(target_os = "linux")]
fn append_perf_map_entry(
    path: &str,
    name: &str,
    code_ptr: *const u8,
    code_len: usize,
) -> std::io::Result<()> {
    use std::fs::OpenOptions;
    use std::io::Write;
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};

    const MAX_PERF_MAP_BYTES: u64 = 4 * 1024 * 1024;
    // O_NONBLOCK prevents hanging indefinitely if a local attacker pre-created a FIFO at
    // `/tmp/perf-<pid>.map` before `is_file()` can inspect the file descriptor.
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK)
        .open(path)?;
    let meta = file.metadata()?;
    let euid = unsafe { libc::geteuid() };
    if !meta.file_type().is_file()
        || meta.uid() != euid
        || (meta.mode() & 0o077) != 0
        || meta.len() >= MAX_PERF_MAP_BYTES
    {
        return Ok(());
    }
    let line = format_perf_map_line(name, code_ptr, code_len);
    file.write_all(line.as_bytes())
}

impl Drop for WxCodePage {
    fn drop(&mut self) {
        unsafe {
            os::free_mem(self.base, self.total_size);
        }
    }
}

/// Memory buffer bracketed on BOTH sides by `PAGE_NOACCESS` guard pages.
/// Data is tail-aligned immediately against the trailing guard page so even a 1-element
/// out-of-bounds read/write triggers a hardware page fault.
pub struct GuardedBuffer {
    base: *mut u8,
    total_size: usize,
    data_ptr: *mut u8,
    byte_len: usize,
}

impl GuardedBuffer {
    /// Allocate a guard-paged buffer initialized with `bytes`.
    /// If `read_only` is true, the payload pages are flipped to `PAGE_READONLY` so any stray
    /// write to a ReadOnly region also traps immediately at the hardware level!
    pub fn from_bytes(bytes: &[u8], align: usize, read_only: bool) -> Result<Self, MemError> {
        Self::alloc_aligned(bytes, align, read_only, true)
    }

    /// Allocate a guard-paged buffer with `bytes` placed immediately AFTER the leading
    /// `PAGE_NOACCESS` guard page (page-aligned start), catching even a 1-byte underflow!
    pub fn from_bytes_head_aligned(
        bytes: &[u8],
        align: usize,
        read_only: bool,
    ) -> Result<Self, MemError> {
        Self::alloc_aligned(bytes, align, read_only, false)
    }

    fn alloc_aligned(
        bytes: &[u8],
        align: usize,
        read_only: bool,
        tail_align: bool,
    ) -> Result<Self, MemError> {
        let p = os::page_size();
        if align == 0 || !align.is_power_of_two() || align > p {
            return Err(MemError::OsAlloc(format!(
                "GuardedBuffer alignment {align} must be a non-zero power of two <= page size ({p})"
            )));
        }
        let eff_align = align;
        let payload_pages = if bytes.is_empty() {
            0
        } else {
            round_up_page(bytes.len())?
        };
        // Layout: [leading guard page | payload pages | trailing guard page]
        let total_size = p
            .checked_add(payload_pages)
            .and_then(|v| v.checked_add(p))
            .ok_or_else(|| MemError::OsAlloc("GuardedBuffer total_size overflow".into()))?;
        unsafe {
            let base = os::alloc_rw(total_size)?;
            if let Err(e) = os::protect_noaccess(base, p) {
                os::free_mem(base, total_size);
                return Err(e);
            }
            let trailing_guard = base.add(p + payload_pages);
            if let Err(e) = os::protect_noaccess(trailing_guard, p) {
                os::free_mem(base, total_size);
                return Err(e);
            }

            let data_ptr = if bytes.is_empty() {
                // Point directly at the trailing guard page: ANY dereference of an empty slice faults!
                trailing_guard
            } else {
                let payload_start = (base as usize) + p;
                let dp = if tail_align {
                    // Tail-align right against trailing_guard, rounded down to `eff_align` (power of two).
                    let raw_start = (trailing_guard as usize) - bytes.len();
                    let aligned_start = raw_start & !(eff_align - 1);
                    if aligned_start < payload_start {
                        os::free_mem(base, total_size);
                        return Err(MemError::OsAlloc(
                            "GuardedBuffer aligned start underflowed into leading guard page".into(),
                        ));
                    }
                    aligned_start as *mut u8
                } else {
                    // Head-align directly against the leading guard page (already page-aligned >= eff_align).
                    payload_start as *mut u8
                };
                ptr::copy_nonoverlapping(bytes.as_ptr(), dp, bytes.len());
                if read_only {
                    if let Err(e) = os::protect_ro(base.add(p), payload_pages) {
                        os::free_mem(base, total_size);
                        return Err(e);
                    }
                }
                dp
            };

            Ok(Self {
                base,
                total_size,
                data_ptr,
                byte_len: bytes.len(),
            })
        }
    }

    pub fn from_u32_slice(data: &[u32], read_only: bool) -> Result<Self, MemError> {
        let byte_len = data
            .len()
            .checked_mul(4)
            .ok_or_else(|| MemError::OsAlloc("u32 slice byte length overflow".into()))?;
        let byte_slice = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, byte_len) };
        Self::from_bytes(byte_slice, 4, read_only)
    }

    pub fn from_f32_slice(data: &[f32], read_only: bool) -> Result<Self, MemError> {
        let byte_len = data
            .len()
            .checked_mul(4)
            .ok_or_else(|| MemError::OsAlloc("f32 slice byte length overflow".into()))?;
        let byte_slice = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, byte_len) };
        Self::from_bytes(byte_slice, 4, read_only)
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.data_ptr as *const u8
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.data_ptr
    }

    pub fn as_slice(&self) -> &[u8] {
        if self.byte_len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.data_ptr, self.byte_len) }
        }
    }
}

impl Drop for GuardedBuffer {
    fn drop(&mut self) {
        unsafe {
            os::free_mem(self.base, self.total_size);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guarded_buffer_rejects_invalid_alignment() {
        let p = host_page_size();
        assert!(p >= 4096 && p.is_power_of_two());
        assert_eq!(round_up_page(0).unwrap(), p);
        assert_eq!(round_up_page(1).unwrap(), p);
        assert_eq!(round_up_page(p).unwrap(), p);
        assert_eq!(round_up_page(p + 1).unwrap(), 2 * p);
        assert!(round_up_page(usize::MAX).is_err());

        assert!(GuardedBuffer::from_bytes(&[1u8; 16], 0, false).is_err());
        assert!(GuardedBuffer::from_bytes(&[1u8; 16], 3, false).is_err());
        assert!(GuardedBuffer::from_bytes(&[1u8; 16], p * 2, false).is_err());

        let empty = GuardedBuffer::from_bytes(&[], 16, true).expect("empty guarded buffer");
        assert!(empty.as_slice().is_empty());

        let full_page = vec![0xA5u8; p];
        let exact = GuardedBuffer::from_bytes(&full_page, p, false).expect("exact page-size align");
        assert_eq!((exact.as_ptr() as usize) % p, 0);
        assert_eq!(exact.as_slice(), &full_page[..]);

        let ok = GuardedBuffer::from_bytes(&[7u8; 16], 64, true).expect("valid 64B align");
        assert_eq!((ok.as_ptr() as usize) % 64, 0);
        assert_eq!(ok.as_slice(), &[7u8; 16]);
        // Payload must be tail-aligned right against the trailing guard page (within 1 alignment quantum).
        let end_off = (ok.as_ptr() as usize + 16) % p;
        assert!(end_off == 0 || (p - end_off) < 64);
    }

    #[test]
    fn wx_code_page_loads_traps_and_exposes_exact_len() {
        assert!(unsafe { WxCodePage::load(&[]) }.is_err());
        #[cfg(target_arch = "aarch64")]
        {
            // AArch64: `mov x0, #42` (0xD280_0540) + `ret` (0xD65F_03C0)
            let mut a64_code = Vec::with_capacity(8);
            a64_code.extend_from_slice(&0xD280_0540u32.to_le_bytes());
            a64_code.extend_from_slice(&0xD65F_03C0u32.to_le_bytes());
            let page = unsafe { WxCodePage::load(&a64_code) }.expect("load AArch64 W^X page");
            assert!(!page.code_ptr().is_null());
            assert_eq!(page.code_len(), 8);
            let mapped = unsafe { std::slice::from_raw_parts(page.code_ptr(), host_page_size()) };
            assert_eq!(&mapped[..8], &a64_code[..]);
            assert_eq!(&mapped[8..12], &0xD420_0000u32.to_le_bytes());
            assert_eq!(
                &mapped[host_page_size() - 4..host_page_size()],
                &0xD420_0000u32.to_le_bytes()
            );
            // Execute live W^X AArch64 code natively (or under qemu-aarch64)!
            let got = unsafe {
                let f: extern "C" fn() -> u64 = std::mem::transmute(page.code_ptr());
                f()
            };
            assert_eq!(got, 42, "live AArch64 W^X code must return 42");
            return;
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let ret_bytes = [0x31u8, 0xC0, 0xC3]; // xor eax, eax; ret
            let page = unsafe { WxCodePage::load(&ret_bytes) }.expect("load W^X page");
            assert!(!page.code_ptr().is_null());
            assert_eq!(page.code_len(), 3);
            let mapped = unsafe { std::slice::from_raw_parts(page.code_ptr(), host_page_size()) };
            assert_eq!(&mapped[..3], &ret_bytes);
            assert_eq!(mapped[3], 0xCC);
            assert_eq!(mapped[host_page_size() - 1], 0xCC);
        }
    }

    #[test]
    fn wx_code_page_multipage_guard_and_os_memory_protections() {
        let p = host_page_size();
        for len in [p - 4, p, p + 4, 2 * p, 65_536] {
            let mut code = vec![0x90u8; len];
            code[len - 1] = 0xC3;
            let page = unsafe { WxCodePage::load(&code) }.expect("load multipage W^X");
            assert_eq!(page.code_len(), len);
            let mapped_len = page.mapped_code_bytes();
            assert_eq!(mapped_len % p, 0);
            assert!(mapped_len >= len && mapped_len < len + p);
            let mapped = unsafe { std::slice::from_raw_parts(page.code_ptr(), mapped_len) };
            assert_eq!(&mapped[..len], &code[..]);
            #[cfg(target_arch = "aarch64")]
            for chunk in mapped[len..mapped_len].chunks_exact(4) {
                assert_eq!(chunk, &0xD420_0000u32.to_le_bytes(), "trailing pad must be brk #0");
            }
            #[cfg(not(target_arch = "aarch64"))]
            for &pad_b in &mapped[len..mapped_len] {
                assert_eq!(pad_b, 0xCC, "trailing pad must be int3 trap");
            }
            let guard_ptr = unsafe { page.code_ptr().add(mapped_len) };

            #[cfg(windows)]
            {
                for off in (0..mapped_len).step_by(p) {
                    let prot = os::query_page_prot(unsafe { page.code_ptr().add(off) })
                        .expect("VirtualQuery code page");
                    assert_eq!(prot, os::PROT_RX, "code page must be strictly PAGE_EXECUTE_READ");
                    assert_ne!(prot, os::PROT_RWX, "code page must NEVER be RWX");
                }
                let gprot = os::query_page_prot(guard_ptr).expect("VirtualQuery trailing guard");
                assert_eq!(gprot, os::PROT_NOACCESS, "trailing guard page must be PAGE_NOACCESS");
            }
            #[cfg(target_os = "linux")]
            {
                for off in (0..mapped_len).step_by(p) {
                    let perms = os::query_linux_maps_perms(unsafe { page.code_ptr().add(off) })
                        .expect("/proc/self/maps code page");
                    assert_eq!(perms, "r-xp", "code page must be strictly r-xp (W^X)");
                }
                let gperms = os::query_linux_maps_perms(guard_ptr)
                    .expect("/proc/self/maps trailing guard");
                assert_eq!(gperms, "---p", "trailing guard page must be ---p");
            }
        }

        // Verify head-aligned and tail-aligned GuardedBuffer page protections (NOACCESS guards, RO/RW payload).
        for (head, ro) in [(false, true), (false, false), (true, true), (true, false)] {
            let payload = [0x42u8; 37];
            let gb = if head {
                GuardedBuffer::from_bytes_head_aligned(&payload, 16, ro).unwrap()
            } else {
                GuardedBuffer::from_bytes(&payload, 16, ro).unwrap()
            };
            assert_eq!(gb.as_slice(), &payload[..]);
            if head {
                assert_eq!((gb.as_ptr() as usize) % p, 0, "head-aligned payload must sit directly after leading guard");
            }
            let lead_guard = gb.base;
            let trail_guard = unsafe { gb.base.add(gb.total_size - p) };
            #[cfg(windows)]
            {
                assert_eq!(os::query_page_prot(lead_guard), Some(os::PROT_NOACCESS));
                assert_eq!(os::query_page_prot(trail_guard), Some(os::PROT_NOACCESS));
                let expected = if ro { os::PROT_RO } else { os::PROT_RW };
                assert_eq!(os::query_page_prot(gb.as_ptr()), Some(expected));
            }
            #[cfg(target_os = "linux")]
            {
                assert_eq!(os::query_linux_maps_perms(lead_guard).as_deref(), Some("---p"));
                assert_eq!(os::query_linux_maps_perms(trail_guard).as_deref(), Some("---p"));
                let expected = if ro { "r--p" } else { "rw-p" };
                assert_eq!(os::query_linux_maps_perms(gb.as_ptr()).as_deref(), Some(expected));
            }
        }
    }

    #[test]
    fn perf_map_line_sanitizes_untrusted_kernel_names() {
        let fake_ptr = 0x7f00_1234_0000usize as *const u8;
        let line = format_perf_map_line("black_scholes\n0 100 spoofed", fake_ptr, 256);
        assert_eq!(line.matches('\n').count(), 1);
        assert!(line.starts_with("7f0012340000 100 kproof::black_scholes_0_100_spoofed\n"));
        let empty = format_perf_map_line("", fake_ptr, 16);
        assert_eq!(empty, "7f0012340000 10 kproof::kernel\n");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn perf_map_writes_regular_file_and_refuses_symlink() {
        let dir = std::env::temp_dir().join(format!("kproof_perf_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let reg_path = dir.join("perf.map");
        let ptr = 0x1000usize as *const u8;
        append_perf_map_entry(reg_path.to_str().unwrap(), "demo_avx2", ptr, 64).unwrap();
        let content = std::fs::read_to_string(&reg_path).unwrap();
        assert_eq!(content, "1000 40 kproof::demo_avx2\n");

        let link_path = dir.join("perf_link.map");
        std::os::unix::fs::symlink(&reg_path, &link_path).unwrap();
        assert!(append_perf_map_entry(link_path.to_str().unwrap(), "evil", ptr, 32).is_err());

        // B17 / Codex Low: pre-created FIFO at perf map path MUST NOT block/hang!
        let fifo_path = dir.join("perf_fifo.map");
        let c_fifo = std::ffi::CString::new(fifo_path.to_str().unwrap()).unwrap();
        let rc = unsafe { libc::mkfifo(c_fifo.as_ptr(), 0o600) };
        assert_eq!(rc, 0, "mkfifo failed");
        let t0 = std::time::Instant::now();
        let _ = append_perf_map_entry(fifo_path.to_str().unwrap(), "fifo_probe", ptr, 32);
        assert!(
            t0.elapsed().as_millis() < 500,
            "B17: perf_map hung on FIFO ({:?})",
            t0.elapsed()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    // Gun #7 push-harder: FIFO WITH a live reader — the is_file() gate must keep
    // zero bytes out of the pipe and nothing may hang (mpsc watchdogs make any
    // regression fail fast instead of hanging the suite).
    #[cfg(target_os = "linux")]
    #[test]
    fn perf_map_fifo_with_reader_gets_no_write_and_never_hangs() {
        let dir =
            std::env::temp_dir().join(format!("kproof_perf_fifo_reader_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let fifo_path = dir.join("perf_fifo_reader.map");
        let c_fifo = std::ffi::CString::new(fifo_path.to_str().unwrap()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(c_fifo.as_ptr(), 0o600) }, 0, "mkfifo failed");

        // Reader thread blocks in open() until a writer connects, then reads to EOF.
        let (rtx, rrx) = std::sync::mpsc::channel();
        let reader_path = fifo_path.to_str().unwrap().to_string();
        std::thread::spawn(move || {
            use std::io::Read;
            let mut buf = String::new();
            let ok = match std::fs::File::open(&reader_path) {
                Ok(mut f) => {
                    let _ = f.read_to_string(&mut buf);
                    true
                }
                Err(_) => false,
            };
            let _ = rtx.send((ok, buf));
        });
        std::thread::sleep(std::time::Duration::from_millis(100));

        // Watchdog: the append must complete without hanging despite the live reader.
        let (tx, rx) = std::sync::mpsc::channel();
        let w_path = fifo_path.clone();
        let ptr_addr = 0x3000usize;
        std::thread::spawn(move || {
            let _ = tx.send(append_perf_map_entry(
                w_path.to_str().unwrap(),
                "demo",
                ptr_addr as *const u8,
                64,
            ));
        });
        let res = rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("perf_map hung on FIFO-with-reader");
        assert!(
            res.is_ok(),
            "FIFO append should be Ok (skipped by is_file gate): {res:?}"
        );

        let (opened, read_back) = rrx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("reader thread stuck on FIFO open/read");
        assert!(opened, "reader open failed");
        assert_eq!(
            read_back, "",
            "is_file() gate must keep zero bytes out of the FIFO"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    // Gun #7 push-harder: loose-permission and oversized regular files at the
    // perf-map path must be SILENTLY SKIPPED (Ok, no bytes appended), while a
    // 0o600 file just under the 4 MiB cap must still receive its line.
    #[cfg(target_os = "linux")]
    #[test]
    fn perf_map_oversized_and_loose_perm_files_silently_skipped() {
        let dir = std::env::temp_dir().join(format!("kproof_perf_skips_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        use std::os::unix::fs::PermissionsExt;
        let ptr = 0x4000usize as *const u8;

        // (a) group/other bits set => skipped, not an error, no bytes appended.
        let loose = dir.join("loose.map");
        std::fs::write(&loose, b"keep").unwrap();
        std::fs::set_permissions(&loose, std::fs::Permissions::from_mode(0o620)).unwrap();
        append_perf_map_entry(loose.to_str().unwrap(), "demo", ptr, 64).unwrap();
        assert_eq!(
            std::fs::read(&loose).unwrap(),
            b"keep",
            "0o620 file must be skipped"
        );
        std::fs::set_permissions(&loose, std::fs::Permissions::from_mode(0o604)).unwrap();
        append_perf_map_entry(loose.to_str().unwrap(), "demo", ptr, 64).unwrap();
        assert_eq!(
            std::fs::read(&loose).unwrap(),
            b"keep",
            "0o604 file must be skipped"
        );

        // (b) 0o600 just under the cap => appended (sanity: the skips above are
        //     really permission/size-gated, not universal).
        let tight = dir.join("tight.map");
        std::fs::write(&tight, b"base\n").unwrap();
        std::fs::set_permissions(&tight, std::fs::Permissions::from_mode(0o600)).unwrap();
        append_perf_map_entry(tight.to_str().unwrap(), "demo", ptr, 64).unwrap();
        let content = std::fs::read_to_string(&tight).unwrap();
        assert!(
            content.starts_with("base\n4000 40 kproof::demo\n"),
            "unexpected content: {content:?}"
        );

        // (c) oversized (>= 4 MiB) at 0o600 => silently skipped.
        let big = dir.join("big.map");
        std::fs::write(&big, vec![b'z'; 4 * 1024 * 1024]).unwrap();
        std::fs::set_permissions(&big, std::fs::Permissions::from_mode(0o600)).unwrap();
        append_perf_map_entry(big.to_str().unwrap(), "demo", ptr, 64).unwrap();
        assert_eq!(
            std::fs::metadata(&big).unwrap().len(),
            4 * 1024 * 1024,
            "oversized file must be skipped"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    // Gun #7 push-harder: the FULL production path — register_perf_map_symbol
    // with KPROOF_PERF_MAP set and a FIFO planted at exactly /tmp/perf-<pid>.map.
    // Also pins the env gate values ("yes"/"1" enable, "0"/unset disable) and the
    // name sanitization through the public entry point. Other lib tests may run
    // dispatch loads in parallel while the env is set, so content assertions use
    // contains() and every phase is watchdog-bounded (no hang possible).
    #[cfg(target_os = "linux")]
    #[test]
    fn register_perf_map_symbol_env_gate_and_tmp_path_end_to_end() {
        use std::os::unix::fs::FileTypeExt;
        let pid = std::process::id();
        let path = format!("/tmp/perf-{pid}.map");
        let p = std::path::Path::new(&path);
        let ptr_addr = 0x5000usize;
        let ptr = ptr_addr as *const u8;

        // Phase 0: env unset => no-op, file not created.
        let _ = std::fs::remove_file(p);
        unsafe { std::env::remove_var("KPROOF_PERF_MAP") };
        register_perf_map_symbol("demo", ptr, 64);
        assert!(
            !p.exists(),
            "KPROOF_PERF_MAP unset must not create the perf map"
        );

        // Phase 1: env "yes" + FIFO planted at the exact production path => no hang.
        unsafe { std::env::set_var("KPROOF_PERF_MAP", "yes") };
        let c = std::ffi::CString::new(path.as_str()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(c.as_ptr(), 0o600) }, 0, "mkfifo failed");
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            register_perf_map_symbol("demo", ptr_addr as *const u8, 64);
            let _ = tx.send(());
        });
        rx.recv_timeout(std::time::Duration::from_secs(5))
            .expect("register_perf_map_symbol hung on planted FIFO");
        let md = std::fs::symlink_metadata(p).unwrap();
        assert!(md.file_type().is_fifo(), "FIFO must stay a FIFO");
        let _ = std::fs::remove_file(p);

        // Phase 2: env "1", no planted file => regular file created, name sanitized.
        unsafe { std::env::set_var("KPROOF_PERF_MAP", "1") };
        register_perf_map_symbol("demo/kernel\nspoof", ptr, 64);
        let content = std::fs::read_to_string(p).unwrap();
        assert!(
            content.contains("kproof::demo_kernel_spoof"),
            "unexpected perf map content: {content:?}"
        );

        // Phase 3: env "0" => disabled again.
        unsafe { std::env::set_var("KPROOF_PERF_MAP", "0") };
        let _ = std::fs::remove_file(p);
        register_perf_map_symbol("demo", ptr, 64);
        assert!(
            !p.exists(),
            "KPROOF_PERF_MAP=0 must not create the perf map"
        );

        unsafe { std::env::remove_var("KPROOF_PERF_MAP") };
        let _ = std::fs::remove_file(p);
    }

    #[test]
    fn b11_m4_load_split_maps_rodata_strictly_read_only_non_exec() {
        let p = os::page_size();
        // Build a tiny blob with `.text` (16 bytes) + `.rodata` (32 bytes).
        #[cfg(target_arch = "x86_64")]
        let mut blob = {
            // `mov eax, [rip + disp32]` (8B 05 disp32) + `ret` (C3) + pad to offset 16,
            // where disp32 = 16 - 6 = 10 -> loads 0x1337_CAFE from `.rodata` at +16!
            let mut v = vec![0x8B, 0x05, 10, 0, 0, 0, 0xC3];
            v.resize(16, 0x90);
            v.extend_from_slice(&0x1337_CAFEu32.to_le_bytes());
            v.extend_from_slice(&[0xCCu8; 28]);
            v
        };
        #[cfg(target_arch = "aarch64")]
        let mut blob = {
            // `ldr w0, +16` (0x18000080) + `ret` (0xD65F03C0) + 2 nops = 16 bytes, then `.rodata`!
            let mut v = Vec::new();
            v.extend_from_slice(&0x1800_0080u32.to_le_bytes());
            v.extend_from_slice(&0xD65F_03C0u32.to_le_bytes());
            v.extend_from_slice(&0xD503_201Fu32.to_le_bytes());
            v.extend_from_slice(&0xD503_201Fu32.to_le_bytes());
            v.extend_from_slice(&0x1337_CAFEu32.to_le_bytes());
            v.extend_from_slice(&[0x00u8; 28]);
            v
        };
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let mut blob = vec![0u8; 48];
        let _ = &mut blob;

        let page = unsafe { WxCodePage::load_split(&blob, Some(16)) }.expect("load_split");
        let ro_ptr = page.rodata_ptr().expect("rodata_ptr must be Some");
        assert_eq!(
            (ro_ptr as usize) % p,
            0,
            "rodata must start on an exact OS page boundary so `.text` (RX) and `.rodata` (RO/NX) occupy distinct pages"
        );
        assert_eq!(
            (ro_ptr as usize) - (page.code_ptr() as usize),
            16,
            "PC/RIP-relative delta between entry_ptr and rodata_ptr MUST be preserved exactly!"
        );

        let lead_guard = page.base;
        let trail_guard = unsafe { page.base.add(page.total_size - p) };
        #[cfg(windows)]
        {
            assert_eq!(os::query_page_prot(lead_guard), Some(os::PROT_NOACCESS));
            assert_eq!(os::query_page_prot(page.code_ptr()), Some(os::PROT_RX));
            assert_eq!(os::query_page_prot(ro_ptr), Some(os::PROT_RO));
            assert_eq!(os::query_page_prot(trail_guard), Some(os::PROT_NOACCESS));
        }
        #[cfg(target_os = "linux")]
        {
            assert_eq!(os::query_linux_maps_perms(lead_guard).as_deref(), Some("---p"));
            assert_eq!(os::query_linux_maps_perms(page.code_ptr()).as_deref(), Some("r-xp"));
            assert_eq!(os::query_linux_maps_perms(ro_ptr).as_deref(), Some("r--p"));
            assert_eq!(os::query_linux_maps_perms(trail_guard).as_deref(), Some("---p"));
        }

        // Execute live to verify RIP/PC-relative load reads exact constant from the RO/NX `.rodata` page!
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            let f: extern "C" fn() -> u32 = unsafe { std::mem::transmute(page.code_ptr()) };
            assert_eq!(f(), 0x1337_CAFE, "PC/RIP-relative .rodata load must match exact constant");
        }
    }
}
