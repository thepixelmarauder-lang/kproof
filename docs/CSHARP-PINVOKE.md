# C# / .NET / Unity / Godot P/Invoke Guide (ABI v19)

`kproof_ffi` exposes a stable, flat C ABI (`crates/kproof-ffi/include/kproof.h`, ABI v19) where **all buffer-extent, writeability, alignment, disjointness, scalar-range, and `max_work_iters` checks execute inside Rust** before any verified machine code runs.

Because Rust enforces the contract boundary on every call via `KproofBufferDesc` and `KproofExecOpts`, C# hosts do not need generated wrappers—just copy the P/Invoke declarations below and pin managed `Span<T>` / arrays with `fixed`.

## 1. Native Structs & P/Invoke Declarations

```csharp
using System;
using System.Runtime.InteropServices;

[StructLayout(LayoutKind.Sequential)]
public struct KproofBufferDesc
{
    public nuint CtxOffset;   // Byte offset of pointer field inside ContextStruct
    public ulong Ptr;         // Must match the pointer stored at ctx + CtxOffset
    public nuint ByteLen;     // Actual caller-allocated byte extent (verified >= len * elem_size)
    public uint  Writable;    // 0 = read-only, 1 = writable (must be 1 for ReadWrite regions)
    public uint  Reserved;    // Must be 0
}

[StructLayout(LayoutKind.Sequential)]
public struct KproofExecOpts
{
    public uint  StructSize;   // (uint)sizeof(KproofExecOpts) == 16
    public uint  Flags;        // 1 = FLUSH_DENORMALS, 2 = STRICT_UNTRUSTED
    public ulong MaxWorkIters; // 0 = uncapped; required > 0 when STRICT_UNTRUSTED is set
}

public static unsafe class KproofFfi
{
    private const string Lib = "kproof_ffi";
    public const uint ExpectedAbiVersion = 19;
    public const uint ExecFlagFlushDenormals  = 1u << 0;
    public const uint ExecFlagStrictUntrusted = 1u << 1;

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    public static extern uint kproof_abi_version();

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    public static extern IntPtr kproof_build_id();

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    public static extern IntPtr kproof_last_error();

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    public static extern IntPtr kproof_registry_new();

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    public static extern void kproof_registry_free(IntPtr reg);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    public static extern int kproof_register_kproof_str(
        IntPtr reg,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string key,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string source);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    public static extern int kproof_register_bundle_str(
        IntPtr reg,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string key,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string bundleJson);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    public static extern IntPtr kproof_kernel_get(
        IntPtr reg,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string key);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    public static extern void kproof_kernel_free(IntPtr handle);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    public static extern IntPtr kproof_kernel_handle_contract_json(IntPtr handle);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    public static extern int kproof_call_handle_u64(
        IntPtr handle,
        void* ctxPtr,
        nuint ctxBytes,
        KproofBufferDesc* bufs,
        nuint numBufs,
        ulong* outRet,
        KproofExecOpts* opts);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    public static extern int kproof_call_handle_f32(
        IntPtr handle,
        void* ctxPtr,
        nuint ctxBytes,
        KproofBufferDesc* bufs,
        nuint numBufs,
        float* outRet,
        KproofExecOpts* opts);

    public static KproofBufferDesc Buf(nuint offset, void* ptr, nuint byteLen, bool writable) => new()
    {
        CtxOffset = offset,
        Ptr       = (ulong)ptr,
        ByteLen   = byteLen,
        Writable  = writable ? 1u : 0u,
        Reserved  = 0u,
    };

    public static string LastError() => Marshal.PtrToStringUTF8(kproof_last_error()) ?? "unknown kproof error";
}
```

## 2. Calling a Verified `.kp` Kernel Safely with `Span<T>`

```csharp
[StructLayout(LayoutKind.Sequential)]
public unsafe struct SaxpyCtx
{
    public float* X;     // +0  (ReadOnly,  f32[n])
    public float* Y;     // +8  (ReadWrite, mut f32[n])
    public ulong  N;     // +16 (Scalar64,  len)
    public float  Alpha; // +24 (F32)
    public float  _Pad;  // +28
}

public static unsafe void RunSaxpy(ReadOnlySpan<float> x, Span<float> y, float alpha)
{
    if (KproofFfi.kproof_abi_version() != KproofFfi.ExpectedAbiVersion)
        throw new InvalidOperationException($"kproof_ffi ABI mismatch (expected {KproofFfi.ExpectedAbiVersion})");

    IntPtr reg = KproofFfi.kproof_registry_new();
    if (reg == IntPtr.Zero) throw new InvalidOperationException("kproof_registry_new failed");
    IntPtr handle = IntPtr.Zero;
    try
    {
        const string src = "kernel saxpy(x: f32[n], y: mut f32[n], n: len, a: f32) { for i in 0..n { y[i] = a * x[i] + y[i]; } }";
        if (KproofFfi.kproof_register_kproof_str(reg, "saxpy", src) != 0)
            throw new InvalidOperationException(KproofFfi.LastError());

        handle = KproofFfi.kproof_kernel_get(reg, "saxpy");
        if (handle == IntPtr.Zero)
            throw new InvalidOperationException(KproofFfi.LastError());

        fixed (float* px = x, py = y)
        {
            var ctx = new SaxpyCtx { X = px, Y = py, N = (ulong)x.Length, Alpha = alpha };
            KproofBufferDesc* bufs = stackalloc KproofBufferDesc[2]
            {
                KproofFfi.Buf(0, px, (nuint)x.Length * sizeof(float), writable: false),
                KproofFfi.Buf(8, py, (nuint)y.Length * sizeof(float), writable: true),
            };
            var opts = new KproofExecOpts
            {
                StructSize   = (uint)sizeof(KproofExecOpts),
                Flags        = KproofFfi.ExecFlagStrictUntrusted,
                MaxWorkIters = 10_000_000,
            };
            int rc = KproofFfi.kproof_call_handle_u64(
                handle, &ctx, (nuint)sizeof(SaxpyCtx), bufs, 2, null, &opts);
            if (rc != 0)
                throw new ArgumentException($"kproof call rejected (rc={rc}): {KproofFfi.LastError()}");
        }
    }
    finally
    {
        if (handle != IntPtr.Zero) KproofFfi.kproof_kernel_free(handle);
        KproofFfi.kproof_registry_free(reg);
    }
}
```

## 3. Production Rules for C# Hosts

1. **Always check `kproof_abi_version() == 19`** at startup and pin `kproof_ffi.dll` / `libkproof_ffi.so` alongside your binary.
2. **Cache `KproofKernelHandle`** inside a `SafeHandle` (`DangerousAddRef` / `DangerousRelease`)—handles are thread-safe (`Send + Sync`) and independently reference-counted (`kproof_registry_free` may be called after acquiring the handle).
3. **Always derive `ByteLen` from the managed span's actual length** (`(nuint)span.Length * (nuint)sizeof(T)`), never from an untrusted length argument. If a caller passes `N > y.Length`, Rust's `validate_with_buffers` rejects the call with `-4` before entering machine code.
4. **Enforce `MaxWorkIters`** for untrusted/user-supplied `.kp` or `.kbin` kernels using `ExecFlagStrictUntrusted`.
5. For a complete working benchmark project, see [examples/csharp_bench/Program.cs](../examples/csharp_bench/Program.cs).
