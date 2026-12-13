#![forbid(unsafe_code)]

pub mod facts;
pub mod state;

pub use facts::{pow2_align, FactStore, SymAtom, SymExpr, SymScalar};
pub use state::{AbsVal, AbstractState, FlagsState, SymPtr};
