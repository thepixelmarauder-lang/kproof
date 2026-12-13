#![forbid(unsafe_code)]

pub mod encode;
pub mod ir;
pub mod portable;
pub mod text;

pub use encode::{encode_artifact, encode_kasm, encode_kasm_with_offsets, EncodeError};
pub use ir::{KasmBlock, KasmCond, KasmInsn, KasmMem, KasmModule, KasmVecWidth};
pub use portable::{encode_portable_kasm, lower_portable_kasm, resolve_alias};
pub use text::{
    encode_kasm_text, encode_kasm_text_with_map, format_kasm, parse_kasm_text,
    parse_kasm_text_with_lines, SourceLoc, SourceMap,
};
